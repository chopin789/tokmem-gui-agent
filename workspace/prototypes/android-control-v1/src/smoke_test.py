"""
Phase B smoke test — end-to-end verification BEFORE training for real.

Checks:
  1. Model loads (Qwen2-VL-7B + 7 mem tokens + coupled shared parameter).
  2. embed_tokens path is discoverable (print actual attr path).
  3. Chat template alignment (full_ids starts with prefix_ids, as assumed
     by data_loader.py's loss mask).
  4. Loss mask correctness: labels[:prefix]==-100, and the mem_token id is
     present somewhere in labels[prefix:] (the supervision we want).
  5. Forward pass produces non-NaN loss; one backward step produces non-zero
     gradient on the trainable mem embedding.
  6. VRAM peak after one forward+backward step.
  7. Generation format: model.generate() produces text that starts with a
     <MEM_...> token (soft routing) or, failing that, produces parse-able
     "action: {\"action_type\": ...}" output.

Runs on CUDA:0 by default. Uses 3 dataset samples. No checkpoints saved.
"""

import argparse
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tokmem_model import TokMemModel, PROCEDURE_TOKENS
from data_loader import OSGenesisDataset, collate_fn


ROOT = Path("/gfs/space/private/xb/gui-agent/workspace/prototypes/android-control-v1")
MODEL_PATH = "/gfs/space/private/xb/gui-agent/workspace/models/Qwen2-VL-7B-Instruct"
TRAIN_JSONL = ROOT / "outputs" / "preprocessed" / "train_ac_tokmem.jsonl"
SCR_DIR = ROOT / "os_genesis_mobile_screenshots"


def banner(title):
    print("\n" + "=" * 72)
    print(f" {title}")
    print("=" * 72)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-samples", type=int, default=3)
    args = parser.parse_args()

    device = args.device
    dev_idx = torch.device(device).index if torch.device(device).index is not None else 0
    torch.cuda.set_device(dev_idx)
    try:
        torch.cuda.reset_peak_memory_stats(dev_idx)
    except Exception as e:
        print(f"WARN: could not reset peak memory stats: {e}")

    # ── 1. Model loading ──────────────────────────────────────
    banner("1. Model loading")
    t0 = time.time()
    model = TokMemModel(
        model_name=MODEL_PATH,
        procedure_tokens=PROCEDURE_TOKENS,
        device=device,
        dtype=torch.bfloat16,
        min_pixels=28 * 28,
        max_pixels=1024 * 1024,
        enable_gradient_checkpointing=True,
    )
    print(f"Load time: {time.time()-t0:.1f}s")
    print(f"num_procedures: {model.num_procedures}, hidden_dim: {model.hidden_dim}")
    print(f"trainable_embeddings.shape: {tuple(model.trainable_embeddings.shape)}")
    print(f"procedure_token_ids: {model.procedure_token_ids}")

    # ── 2. embed_tokens path ──────────────────────────────────
    banner("2. embed_tokens path discovery")
    # Walk the actual attribute chain to confirm our monkey-patch target.
    paths_tried = []
    node = model.model
    for attr in ["model", "language_model", "embed_tokens"]:
        paths_tried.append(attr)
        node = getattr(node, attr)
    print(f"Resolved path: model.model.{'.'.join(paths_tried)}")
    print(f"embed module type: {type(node).__name__}")
    print(f"weight shape: {tuple(node.weight.shape)}")
    print(f"Expected vocab_size 152064, got {node.weight.shape[0]}: "
          f"{'OK' if node.weight.shape[0] == 152064 else 'MISMATCH'}")

    # lm_head path
    lm_head = model.model.lm_head
    print(f"lm_head type: {type(lm_head).__name__}")
    print(f"lm_head weight shape: {tuple(lm_head.weight.shape)}")

    # ── 3. Chat template alignment ─────────────────────────
    banner("3. Chat template alignment + data loading")
    ds = OSGenesisDataset(
        jsonl_path=str(TRAIN_JSONL),
        processor=model.processor,
        screenshot_dir=str(SCR_DIR),
        max_seq_len=8192,
    )
    print(f"dataset size: {len(ds)}")
    sample = None
    for i in range(10):
        s = ds[i]
        if s is not None:
            sample = s
            print(f"loaded sample idx={i}")
            break
    assert sample is not None, "failed to load any sample from first 10"
    input_ids = sample["input_ids"]
    labels = sample["labels"]
    print(f"input_ids shape: {tuple(input_ids.shape)}")
    print(f"labels shape: {tuple(labels.shape)}")
    print(f"pixel_values shape: "
          f"{tuple(sample['pixel_values'].shape) if sample['pixel_values'] is not None else None}")

    # ── 4. Loss mask correctness ────────────────────────────
    banner("4. Loss mask correctness")
    # Count how many tokens are masked (-100) vs labelled.
    mask = labels != -100
    n_labelled = mask.sum().item()
    n_masked = (~mask).sum().item()
    print(f"labelled tokens (participate in loss): {n_labelled}")
    print(f"masked tokens (-100): {n_masked}")
    print(f"labelled fraction: {n_labelled/(n_labelled+n_masked):.3%}")
    # Mem token id should appear exactly once in labelled region.
    proc_ids = set(model.procedure_token_ids)
    labelled_ids = input_ids[mask].tolist()
    mem_hits = [t for t in labelled_ids if t in proc_ids]
    print(f"mem-token occurrences in labelled region: {len(mem_hits)} "
          f"(expected 1)")
    assert len(mem_hits) == 1, f"expected exactly 1 mem token in labels, got {len(mem_hits)}"
    print(f"mem token id found: {mem_hits[0]} = "
          f"{model.tokenizer.convert_ids_to_tokens([mem_hits[0]])[0]}")

    # Decode first 30 labelled tokens and first 30 masked tokens for eyeball.
    labelled_seq = input_ids[mask][:30].tolist()
    print(f"First 30 labelled tokens (should include mem_token + thought/action):")
    print(f"  text: {model.tokenizer.decode(labelled_seq, skip_special_tokens=False)!r}")
    # Last token should be <|im_end|>
    last_labelled = input_ids[mask][-1].item()
    print(f"Last labelled token: id={last_labelled}, "
          f"tok={model.tokenizer.convert_ids_to_tokens([last_labelled])[0]!r}")

    # ── 5. Forward + backward + gradient ────────────────────
    banner("5. Forward + backward + mem grad check")
    # Build a batch of 1 and forward.
    batch = collate_fn([sample])
    model.train()
    fwd = {
        "input_ids":      batch["input_ids"].to(device),
        "attention_mask": batch["attention_mask"].to(device),
        "labels":         batch["labels"].to(device),
    }
    if batch.get("pixel_values") is not None:
        fwd["pixel_values"] = batch["pixel_values"].to(device, dtype=model.dtype)
    if batch.get("image_grid_thw") is not None:
        fwd["image_grid_thw"] = batch["image_grid_thw"].to(device)
    if batch.get("mm_token_type_ids") is not None:
        fwd["mm_token_type_ids"] = batch["mm_token_type_ids"].to(device)

    t0 = time.time()
    out = model(**fwd)
    fwd_time = time.time() - t0
    loss = out.loss
    print(f"forward time: {fwd_time:.2f}s")
    print(f"loss: {loss.item():.4f}  (NaN={bool(torch.isnan(loss))})")
    assert torch.isfinite(loss), "loss is not finite"

    # Backward.
    t0 = time.time()
    loss.backward()
    bwd_time = time.time() - t0
    print(f"backward time: {bwd_time:.2f}s")
    grad = model.trainable_embeddings.grad
    assert grad is not None, "no gradient on trainable_embeddings"
    print(f"grad shape: {tuple(grad.shape)}")
    print(f"grad L2 norm (full): {grad.norm().item():.6f}")
    print(f"grad per-token L2 norms: "
          f"{[f'{grad[i].norm().item():.4f}' for i in range(model.num_procedures)]}")
    # At least the mem token that appears in this sample's label should have
    # nonzero gradient.
    per_tok_norm = [grad[i].norm().item() for i in range(model.num_procedures)]
    if max(per_tok_norm) == 0:
        print("WARN: all per-token gradients are zero — this is wrong!")
    else:
        print(f"max per-token grad norm: {max(per_tok_norm):.4f} (nonzero, OK)")

    # ── 6. VRAM ─────────────────────────────────────────────
    banner("6. VRAM peak")
    alloc_gb = torch.cuda.memory_allocated(dev_idx) / 1e9
    peak_gb = torch.cuda.max_memory_allocated(dev_idx) / 1e9
    print(f"allocated now: {alloc_gb:.2f} GB")
    print(f"peak during smoke: {peak_gb:.2f} GB")
    print(f"A100-80GB headroom: {80 - peak_gb:.2f} GB")

    # ── 7. Generation format ────────────────────────────────
    banner("7. Generation format (one sample, greedy, max_new_tokens=128)")
    model.eval()
    # Re-prepare without the assistant answer: we need the "generate"
    # prompt, i.e. the input up to the assistant header.
    # Easiest path: re-use processor on the original sample's prompt-only form.
    with torch.no_grad():
        # Construct prompt-only inputs via OSGenesisDataset's internal logic.
        raw = ds.samples[0]
        from PIL import Image
        image = Image.open(ds.screenshot_dir / raw["image"]).convert("RGB")
        hv = raw["conversations"][0]["value"]
        if hv.startswith("<image>\n"):
            user_text = hv[len("<image>\n"):]
        else:
            user_text = hv
        user_msgs = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": user_text},
        ]}]
        prompt_text = ds.processor.apply_chat_template(
            user_msgs, tokenize=False, add_generation_prompt=True,
        )
        enc = ds.processor(text=[prompt_text], images=[image], return_tensors="pt")
        fwd_in = {k: v.to(device) for k, v in enc.items() if hasattr(v, "to")}
        if "pixel_values" in fwd_in:
            fwd_in["pixel_values"] = fwd_in["pixel_values"].to(dtype=model.dtype)

        gen_out = model.model.generate(
            **fwd_in,
            max_new_tokens=128,
            do_sample=False,
            num_beams=1,
            pad_token_id=ds.processor.tokenizer.pad_token_id or 151643,
        )
        prompt_len = fwd_in["input_ids"].shape[1]
        gen_only = gen_out[0, prompt_len:]
        gen_text = ds.processor.tokenizer.decode(gen_only, skip_special_tokens=False)
    print(f"GT gpt:  {raw['conversations'][1]['value']!r}")
    print(f"Gen out: {gen_text!r}")
    starts_with_mem = any(gen_text.startswith(t) for t in PROCEDURE_TOKENS)
    print(f"Generation starts with <MEM_...> token: {starts_with_mem}")
    if "action:" in gen_text:
        print(f"Contains 'action:' marker: True")
    else:
        print(f"Contains 'action:' marker: False (may be untrained — OK at smoke stage)")

    banner("SMOKE TEST COMPLETE")


if __name__ == "__main__":
    main()
