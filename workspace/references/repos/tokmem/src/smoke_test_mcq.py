"""
50-sample smoke test for MCQ training + eval pipeline.

Validates:
  1. MCQTrainDataset produces correct input_ids / labels / pixel_values
  2. Label masking: only assistant body tokens have labels != -100
  3. LoRA path: forward + backward + optimizer step, loss finite
  4. TokMem path: forward + backward, loss finite, memory embeddings gradient non-zero
  5. Eval: greedy decode + parse_mcq_output on a few samples
  6. TokMem routing accuracy computation (first token == memory token?)
  7. Coverage filter for TokMem (samples whose (website, op_type) is not in procedure_map)

Runs on a single GPU (CUDA_VISIBLE_DEVICES env var decides which one).
Uses tiny sample counts so it finishes in a few minutes.
"""

import gc
import io
import json
import os
import random
import time

import torch
from PIL import Image
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from data_preprocessing import assign_memory_token, load_multimodal_mind2web
from mcq_common import (
    build_mcq_prompt,
    parse_mcq_output,
    prepare_mcq_samples,
    score_mcq_sample,
)
from mcq_train_dataset import MCQTrainDataset, mcq_collate_fn
from model import TokMemGUIModel


DATA_DIR = "/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/data/multimodal_mind2web"
MODEL_NAME = "/gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b"

N_TRAIN = 40
N_VAL = 10
N_EVAL = 5
MAX_LENGTH = 2048


def _get_image(screenshot_data, max_pixels=384 * 384):
    if screenshot_data is None:
        return None
    try:
        img_bytes = screenshot_data.get("bytes", b"") if isinstance(screenshot_data, dict) else screenshot_data
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        w, h = img.size
        if w * h > max_pixels:
            scale = (max_pixels / (w * h)) ** 0.5
            new_w = max(28, (int(w * scale) // 28) * 28)
            new_h = max(28, (int(h * scale) // 28) * 28)
            img = img.resize((new_w, new_h), Image.LANCZOS)
        return img
    except Exception:
        return None


def load_tiny_dataset():
    print("[1/7] Loading tiny dataset...")
    raw_train = load_multimodal_mind2web(DATA_DIR, split="train")
    # Take first 60 raw samples for speed
    raw_subset = raw_train[:80]
    mcq = prepare_mcq_samples(raw_subset, k=20, validate_screenshots=True, seed=42)
    print(f"    Prepared {len(mcq)} MCQ samples from {len(raw_subset)} raw")

    # Split 40 train / 10 val / rest ignored
    random.Random(42).shuffle(mcq)
    train = mcq[:N_TRAIN]
    val = mcq[N_TRAIN : N_TRAIN + N_VAL]
    print(f"    Train: {len(train)}, Val: {len(val)}")
    return train, val


def attach_memory_tokens(samples, procedure_map):
    """Add memory_token field + filter out uncovered samples."""
    out = []
    uncovered = 0
    for s in samples:
        tok = assign_memory_token(s["website"], s["gt_operation"])
        if tok not in procedure_map:
            uncovered += 1
            continue
        s2 = dict(s)
        s2["memory_token"] = tok
        out.append(s2)
    return out, uncovered


def verify_dataset_item(ds, name: str, tokenizer, expect_prefix: str = ""):
    """Sanity-check one item from a MCQTrainDataset."""
    print(f"\n[check {name}]")
    item = ds[0]
    ids = item["input_ids"]
    labels = item["labels"]
    print(f"    input_ids.shape = {tuple(ids.shape)}")
    print(f"    labels.shape    = {tuple(labels.shape)}")
    print(f"    pixel_values    = {'present' if 'pixel_values' in item else 'MISSING'}")
    print(f"    image_grid_thw  = {'present' if 'image_grid_thw' in item else 'MISSING'}")

    # Count masked / unmasked labels
    n_masked = (labels == -100).sum().item()
    n_unmasked = (labels != -100).sum().item()
    print(f"    labels masked   = {n_masked} / {ids.size(0)}  (unmasked = {n_unmasked})")
    assert n_unmasked > 0, "No unmasked labels found! Label masking broken."

    # Decode the unmasked region to verify the assistant target
    unmasked_ids = ids[labels != -100].tolist()
    decoded = tokenizer.decode(unmasked_ids, skip_special_tokens=False)
    print(f"    assistant target (first 200 chars):")
    print(f"      {decoded[:200]!r}")

    if expect_prefix:
        # The decoded string should start with the prefix (after some chat-template wrapping)
        assert expect_prefix in decoded, f"Expected prefix '{expect_prefix}' in assistant target, got: {decoded[:100]}"
        print(f"    ✓ prefix '{expect_prefix}' found in assistant target")
    else:
        assert "ELEMENT:" in decoded, f"Expected 'ELEMENT:' in assistant target, got: {decoded[:100]}"
        print(f"    ✓ 'ELEMENT:' found in assistant target")


def train_loop(model, loader, optimizer, steps: int, name: str):
    print(f"\n[train {name}] running {steps} steps...")
    model.train()
    losses = []
    for i, batch in enumerate(loader):
        if i >= steps:
            break
        batch_gpu = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                if k == "pixel_values":
                    batch_gpu[k] = v.to("cuda", dtype=torch.bfloat16)
                else:
                    batch_gpu[k] = v.to("cuda")
        t0 = time.time()
        outputs = model(**batch_gpu)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        dt = time.time() - t0
        losses.append(loss.item())
        print(f"    step {i+1}/{steps}  loss={loss.item():.4f}  dt={dt:.2f}s")
        assert torch.isfinite(loss), f"Loss is not finite: {loss.item()}"
    print(f"    ✓ loss trajectory: {losses}")


def eval_samples(generate_fn, processor, samples, name: str,
                 tokmem_model=None, memory_token_key="memory_token"):
    """Run greedy decode on N samples, parse output, compute metrics.

    If tokmem_model is provided, also compute routing_correct
    (first decoded token == GT memory token).
    """
    print(f"\n[eval {name}] on {len(samples)} samples...")
    results = []
    for i, s in enumerate(samples):
        image = _get_image(s.get("screenshot"))
        user_text = build_mcq_prompt(s["task_description"], s["letter_map"])

        content = []
        if image is not None:
            content.append({"type": "image", "image": image})
        content.append({"type": "text", "text": user_text})
        messages = [{"role": "user", "content": content}]
        text_prompt = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        proc_kwargs = {"text": [text_prompt], "padding": False, "return_tensors": "pt"}
        if image is not None:
            proc_kwargs["images"] = [image]
        inputs = processor(**proc_kwargs)

        gen_ids = generate_fn(inputs)
        input_len = inputs["input_ids"].shape[1]
        new_ids = gen_ids[0, input_len:].tolist()

        # Routing check (TokMem only)
        routing_correct = None
        mem_prefix_ids = []
        if tokmem_model is not None and new_ids:
            first_name = tokmem_model.get_memory_token_name(new_ids[0])
            routing_correct = (first_name == s[memory_token_key])
            if first_name is not None:
                mem_prefix_ids = [new_ids[0]]
                new_ids = new_ids[1:]

        raw_text = processor.tokenizer.decode(
            [t for t in new_ids if t != processor.tokenizer.eos_token_id],
            skip_special_tokens=True,
        ).strip()

        pred = parse_mcq_output(raw_text)
        scores = score_mcq_sample(pred, s)

        status = "OK" if pred["parse_ok"] else "PARSE_FAIL"
        extra = f"  routing={routing_correct}" if routing_correct is not None else ""
        print(
            f"  [{i}] {status}  ele={scores['ele_correct']}  "
            f"op_f1={scores['op_f1']:.2f}  sr={scores['step_sr']}{extra}"
        )
        print(
            f"       GT: letter={s['gt_letter']} op={s['gt_operation']} val='{s['gt_value']}'"
        )
        print(
            f"       Pred: letter={pred['letter']} op={pred['operation']} val='{pred['value']}'"
        )
        if tokmem_model is not None and mem_prefix_ids:
            print(f"       mem_prefix_decoded: {processor.tokenizer.decode(mem_prefix_ids)!r}")

        results.append({
            "ele_correct": scores["ele_correct"],
            "op_f1": scores["op_f1"],
            "step_sr": scores["step_sr"],
            "parse_failed": scores["parse_failed"],
            "routing_correct": routing_correct,
        })
    return results


def smoke_test_lora(train_mcq, val_mcq):
    print("\n" + "=" * 70)
    print("LoRA smoke test")
    print("=" * 70)

    processor = AutoProcessor.from_pretrained(MODEL_NAME, min_pixels=28 * 28, max_pixels=384 * 384)

    print("Loading base model...")
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_NAME, torch_dtype=torch.bfloat16
    ).to("cuda")

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
        bias="none",
    )
    model = get_peft_model(base, lora_config)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable (LoRA): {trainable:,}")

    train_ds = MCQTrainDataset(train_mcq, processor, max_length=MAX_LENGTH, assistant_prefix_fn=None)
    verify_dataset_item(train_ds, "LoRA train", processor.tokenizer, expect_prefix="")

    train_loader = DataLoader(
        train_ds, batch_size=2, shuffle=False,
        collate_fn=lambda b: mcq_collate_fn(b, processor.tokenizer),
    )
    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=5e-5)
    train_loop(model, train_loader, optimizer, steps=2, name="LoRA")

    # Eval
    def lora_generate(inputs):
        gen_kwargs = {
            "input_ids": inputs["input_ids"].to("cuda"),
            "attention_mask": inputs["attention_mask"].to("cuda"),
            "max_new_tokens": 64,
            "do_sample": False,
            "use_cache": True,
        }
        if "pixel_values" in inputs and inputs["pixel_values"] is not None:
            gen_kwargs["pixel_values"] = inputs["pixel_values"].to("cuda", dtype=torch.bfloat16)
        if "image_grid_thw" in inputs and inputs["image_grid_thw"] is not None:
            gen_kwargs["image_grid_thw"] = inputs["image_grid_thw"].to("cuda")
        with torch.no_grad():
            return model.generate(**gen_kwargs)

    model.eval()
    eval_samples(lora_generate, processor, val_mcq[:N_EVAL], name="LoRA")

    del model, base, optimizer, train_loader
    gc.collect()
    torch.cuda.empty_cache()
    print("[LoRA smoke ✓]")


def smoke_test_tokmem(train_mcq, val_mcq):
    print("\n" + "=" * 70)
    print("TokMem smoke test")
    print("=" * 70)

    # Build procedure_map from train_mcq (min_count=1 so everything passes)
    from collections import Counter
    counts = Counter()
    for s in train_mcq:
        tok = assign_memory_token(s["website"], s["gt_operation"])
        counts[tok] += 1
    procedure_map = dict(counts)
    procedure_tokens = sorted(procedure_map.keys())
    print(f"Procedure map: {len(procedure_tokens)} tokens from {len(train_mcq)} train samples")

    # Attach memory_token + filter uncovered
    train_covered, n_un_train = attach_memory_tokens(train_mcq, procedure_map)
    val_covered, n_un_val = attach_memory_tokens(val_mcq, procedure_map)
    print(f"Train coverage: {len(train_covered)}/{len(train_mcq)} ({n_un_train} uncovered)")
    print(f"Val coverage:   {len(val_covered)}/{len(val_mcq)} ({n_un_val} uncovered)")

    # Load TokMem model
    print("Loading TokMem model...")
    tokmem = TokMemGUIModel(
        model_name=MODEL_NAME,
        procedure_tokens=procedure_tokens,
        device="cuda",
        dtype=torch.bfloat16,
    )

    train_ds = MCQTrainDataset(
        train_covered, tokmem.processor, max_length=MAX_LENGTH,
        assistant_prefix_fn=lambda s: s["memory_token"],
    )
    # Expect the prefix to show up in the assistant target
    verify_dataset_item(train_ds, "TokMem train", tokmem.tokenizer,
                        expect_prefix=train_covered[0]["memory_token"])

    train_loader = DataLoader(
        train_ds, batch_size=2, shuffle=False,
        collate_fn=lambda b: mcq_collate_fn(b, tokmem.tokenizer),
    )
    optimizer = AdamW(tokmem.get_trainable_parameters(), lr=1e-3)

    # Record initial memory embedding norm (sanity: should change after step)
    with torch.no_grad():
        init_norm = tokmem.trainable_embeddings.detach().float().norm().item()

    train_loop(tokmem, train_loader, optimizer, steps=2, name="TokMem")

    with torch.no_grad():
        post_norm = tokmem.trainable_embeddings.detach().float().norm().item()
    delta = abs(post_norm - init_norm)
    print(f"    Memory embedding norm: {init_norm:.4f} -> {post_norm:.4f} (delta={delta:.4e})")
    assert delta > 1e-6, "Memory embeddings did not change after training step!"
    print(f"    ✓ Memory embeddings were updated")

    # Eval with routing check
    def tokmem_generate(inputs):
        gen_kwargs = {
            "input_ids": inputs["input_ids"].to("cuda"),
            "attention_mask": inputs["attention_mask"].to("cuda"),
            "max_new_tokens": 80,  # allow extra for memory token prefix
            "do_sample": False,
            "use_cache": True,
        }
        if "pixel_values" in inputs and inputs["pixel_values"] is not None:
            gen_kwargs["pixel_values"] = inputs["pixel_values"].to("cuda", dtype=torch.bfloat16)
        if "image_grid_thw" in inputs and inputs["image_grid_thw"] is not None:
            gen_kwargs["image_grid_thw"] = inputs["image_grid_thw"].to("cuda")
        with torch.no_grad():
            return tokmem.model.generate(**gen_kwargs)

    tokmem.eval()
    results = eval_samples(
        tokmem_generate, tokmem.processor, val_covered[:N_EVAL],
        name="TokMem", tokmem_model=tokmem,
    )
    routing_hits = sum(1 for r in results if r["routing_correct"])
    print(f"    Routing accuracy (on {len(results)} val samples): {routing_hits}/{len(results)}")
    print("[TokMem smoke ✓]")


def main():
    os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
    torch.manual_seed(42)
    random.seed(42)

    train_mcq, val_mcq = load_tiny_dataset()

    smoke_test_lora(train_mcq, val_mcq)
    smoke_test_tokmem(train_mcq, val_mcq)

    print("\n" + "=" * 70)
    print("ALL SMOKE TESTS PASSED ✓")
    print("=" * 70)


if __name__ == "__main__":
    main()
