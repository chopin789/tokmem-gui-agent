"""
LoRA MCQ training + evaluation on Multimodal-Mind2Web.

Protocol aligned with Base MCQ (SeeAct/MindAct Textual Choice):
  - Top-20 candidates labeled A-T, GT guaranteed in pool (seed=42 shuffle)
  - Assistant target: 'ELEMENT: <letter>\\nACTION: <op>\\nVALUE: <value>'
  - Same prompt (build_mcq_prompt) at train AND eval time
  - Metrics: Element Accuracy, Op F1 (Mind2Web token-level),
             Step SR = Ele correct AND Op F1 == 1.0
  - Parse failures -> fully wrong
"""

import argparse
import io
import json
import os
import random
import time

import torch
from PIL import Image
from peft import LoraConfig, TaskType, get_peft_model
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
    get_linear_schedule_with_warmup,
)

from data_preprocessing import load_multimodal_mind2web
from mcq_common import (
    aggregate_macro,
    aggregate_micro,
    build_mcq_prompt,
    parse_mcq_output,
    prepare_mcq_samples,
    score_mcq_sample,
)
from mcq_train_dataset import MCQTrainDataset, mcq_collate_fn


DATA_DIR = "/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/data/multimodal_mind2web"
MODEL_NAME = "/gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b"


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


def move_batch_to_cuda(batch):
    gpu = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            if k == "pixel_values":
                gpu[k] = v.to("cuda", dtype=torch.bfloat16)
            else:
                gpu[k] = v.to("cuda")
    return gpu


def run_eval(model, processor, test_samples, output_dir):
    """Greedy decode on test_samples, compute metrics, save to disk."""
    print(f"\n[eval] on {len(test_samples)} samples...")
    results = []
    parse_failures = []
    pred_path = os.path.join(output_dir, "predictions_full.jsonl")
    pred_file = open(pred_path, "w", encoding="utf-8")

    t0 = time.time()
    n_total = len(test_samples)
    model.eval()

    for i, s in enumerate(test_samples):
        if i % 50 == 0:
            elapsed = time.time() - t0
            rate = i / elapsed if elapsed > 0 else 0
            eta = (n_total - i) / rate if rate > 0 else 0
            print(f"  [{i}/{n_total}] elapsed={elapsed/60:.1f}m rate={rate:.2f}/s eta={eta/60:.1f}m", flush=True)

        image = _get_image(s.get("screenshot"))
        user_text = build_mcq_prompt(s["task_description"], s["letter_map"])

        content = []
        if image is not None:
            content.append({"type": "image", "image": image})
        content.append({"type": "text", "text": user_text})
        messages = [{"role": "user", "content": content}]
        text_prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        proc_kwargs = {"text": [text_prompt], "padding": False, "return_tensors": "pt"}
        if image is not None:
            proc_kwargs["images"] = [image]

        raw_text = ""
        try:
            inputs = processor(**proc_kwargs)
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
                generated = model.generate(**gen_kwargs)
            input_len = inputs["input_ids"].shape[1]
            gen_ids = generated[0, input_len:].tolist()
            raw_text = processor.tokenizer.decode(
                [t for t in gen_ids if t != processor.tokenizer.eos_token_id],
                skip_special_tokens=True,
            ).strip()
        except Exception as e:
            raw_text = f"[ERROR: {type(e).__name__}: {str(e)[:100]}]"

        pred = parse_mcq_output(raw_text)
        scores = score_mcq_sample(pred, s)

        record = {
            "annotation_id": s["annotation_id"],
            "action_uid": s["action_uid"],
            "website": s["website"],
            "gt_letter": s["gt_letter"],
            "gt_bni": s["gt_bni"],
            "gt_operation": s["gt_operation"],
            "gt_value": s["gt_value"],
            "pred_letter": pred["letter"],
            "pred_operation": pred["operation"],
            "pred_value": pred["value"],
            "pred_bni": scores["pred_bni"],
            "ele_correct": scores["ele_correct"],
            "op_f1": scores["op_f1"],
            "step_sr": scores["step_sr"],
            "parse_failed": scores["parse_failed"],
            "raw_text": raw_text,
        }
        pred_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        pred_file.flush()
        results.append(record)

        if scores["parse_failed"] and len(parse_failures) < 100:
            parse_failures.append({"idx": i, "raw_text": raw_text})

    pred_file.close()
    eval_time = time.time() - t0

    micro = aggregate_micro(results)
    macro = aggregate_macro(results)
    parse_fail_count = sum(1 for r in results if r["parse_failed"])
    micro["parse_fail_count"] = parse_fail_count
    micro["parse_fail_rate"] = parse_fail_count / len(results) if results else 0.0
    micro["eval_time_sec"] = eval_time

    from collections import defaultdict
    by_op = defaultdict(list)
    for r in results:
        by_op[r["gt_operation"]].append(r)
    by_op_stats = {}
    for op, rs in by_op.items():
        by_op_stats[op] = {
            "n": len(rs),
            "ele_acc": sum(1 for r in rs if r["ele_correct"]) / len(rs),
            "op_f1": sum(r["op_f1"] for r in rs) / len(rs),
            "step_sr": sum(1 for r in rs if r["step_sr"]) / len(rs),
        }

    print(f"\n{'='*60}")
    print(f"LoRA MCQ Eval on test_task ({len(results)} samples, {eval_time/60:.1f} min)")
    print(f"{'='*60}")
    print(f"[Micro]")
    print(f"  Element Accuracy: {micro['ele_acc']:.4f}")
    print(f"  Op F1:            {micro['op_f1']:.4f}")
    print(f"  Step SR:          {micro['step_sr']:.4f}")
    print(f"  Parse fail rate:  {micro['parse_fail_rate']:.4f}")
    print(f"[Macro] ({macro['n_tasks']} tasks)")
    print(f"  Element Accuracy: {macro['ele_acc']:.4f}")
    print(f"  Op F1:            {macro['op_f1']:.4f}")
    print(f"  Step SR:          {macro['step_sr']:.4f}")
    print(f"[By op_type]")
    for op in ("CLICK", "TYPE", "SELECT"):
        if op in by_op_stats:
            s_ = by_op_stats[op]
            print(f"  {op:<7}  n={s_['n']:<5}  Ele={s_['ele_acc']:.4f}  Op F1={s_['op_f1']:.4f}  SR={s_['step_sr']:.4f}")
    print(f"{'='*60}")

    with open(os.path.join(output_dir, "results_micro.json"), "w") as f:
        json.dump(micro, f, indent=2)
    with open(os.path.join(output_dir, "results_macro.json"), "w") as f:
        json.dump(macro, f, indent=2)
    with open(os.path.join(output_dir, "by_op_type.json"), "w") as f:
        json.dump(by_op_stats, f, indent=2)
    with open(os.path.join(output_dir, "parse_failures.json"), "w") as f:
        json.dump(parse_failures, f, indent=2, ensure_ascii=False)

    per_task = defaultdict(list)
    for r in results:
        per_task[r["annotation_id"]].append(r)
    per_task_metrics = {}
    for aid, steps in per_task.items():
        m = len(steps)
        per_task_metrics[aid] = {
            "n_steps": m,
            "ele_acc": sum(1 for st in steps if st["ele_correct"]) / m,
            "op_f1": sum(st["op_f1"] for st in steps) / m,
            "step_sr": sum(1 for st in steps if st["step_sr"]) / m,
        }
    with open(os.path.join(output_dir, "per_task_metrics.json"), "w") as f:
        json.dump(per_task_metrics, f, indent=2)

    print(f"\nResults saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--output_dir", type=str,
                        default="/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/outputs/baseline_lora_mcq_1ep")
    parser.add_argument("--rank", type=int, default=8)
    args = parser.parse_args()

    torch.manual_seed(42)
    random.seed(42)
    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Load and prepare data
    print("[1/5] Loading data...")
    raw_train = load_multimodal_mind2web(DATA_DIR, split="train")
    raw_test = load_multimodal_mind2web(DATA_DIR, split="test_task")

    train_samples_all = prepare_mcq_samples(raw_train, k=20, validate_screenshots=True, seed=42)
    test_samples = prepare_mcq_samples(raw_test, k=20, validate_screenshots=True, seed=42)
    print(f"Train: {len(train_samples_all)} prepared, Test: {len(test_samples)} prepared")

    # 90/10 train/val split
    rng = random.Random(42)
    indices = list(range(len(train_samples_all)))
    rng.shuffle(indices)
    val_size = min(500, len(train_samples_all) // 10)
    val_samples = [train_samples_all[i] for i in indices[:val_size]]
    train_samples = [train_samples_all[i] for i in indices[val_size:]]
    print(f"Train/Val split: {len(train_samples)}/{len(val_samples)}")

    # 2. Save config
    config = {
        "method": "LoRA",
        "protocol": "MCQ-textual-choice",
        "lora_rank": args.rank,
        "lora_alpha": args.rank * 2,
        "lora_dropout": 0.05,
        "target_modules": ["q_proj", "v_proj"],
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "weight_decay": 1e-2,
        "warmup_ratio": 0.10,
        "max_length": 2048,
        "k_candidates": 20,
        "seed": 42,
        "n_train": len(train_samples),
        "n_val": len(val_samples),
        "n_test": len(test_samples),
    }
    with open(os.path.join(args.output_dir, "train_config.json"), "w") as f:
        json.dump(config, f, indent=2)

    # 3. Load base model + wrap with LoRA
    print("\n[2/5] Loading base model...")
    processor = AutoProcessor.from_pretrained(MODEL_NAME, min_pixels=28 * 28, max_pixels=384 * 384)
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_NAME, torch_dtype=torch.bfloat16
    ).to("cuda")
    base.gradient_checkpointing_enable()

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.rank,
        lora_alpha=args.rank * 2,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
        bias="none",
    )
    model = get_peft_model(base, lora_config)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"LoRA trainable parameters: {trainable:,}")

    # 4. Datasets and loaders
    train_ds = MCQTrainDataset(train_samples, processor, max_length=2048, assistant_prefix_fn=None)
    val_ds = MCQTrainDataset(val_samples, processor, max_length=2048, assistant_prefix_fn=None)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        collate_fn=lambda b: mcq_collate_fn(b, processor.tokenizer), num_workers=0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        collate_fn=lambda b: mcq_collate_fn(b, processor.tokenizer), num_workers=0,
    )

    # 5. Training
    print("\n[3/5] Training...")
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=1e-2,
    )
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.10 * total_steps),
        num_training_steps=total_steps,
    )

    train_log = []
    best_val_loss = float("inf")
    t_start = time.time()
    step_global = 0

    for epoch in range(args.epochs):
        model.train()
        for step, batch in enumerate(train_loader):
            batch_gpu = move_batch_to_cuda(batch)
            outputs = model(**batch_gpu)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step_global += 1

            if step % 20 == 0:
                lr_now = scheduler.get_last_lr()[0]
                elapsed = (time.time() - t_start) / 60
                print(f"  ep={epoch+1} step={step+1}/{len(train_loader)} "
                      f"loss={loss.item():.4f} lr={lr_now:.2e} elapsed={elapsed:.1f}m",
                      flush=True)
                train_log.append({"epoch": epoch + 1, "step": step + 1,
                                   "loss": loss.item(), "lr": lr_now})

        # Validation
        model.eval()
        val_loss = 0.0
        n_val_batches = 0
        with torch.no_grad():
            for batch in val_loader:
                batch_gpu = move_batch_to_cuda(batch)
                val_loss += model(**batch_gpu).loss.item()
                n_val_batches += 1
        val_loss /= max(1, n_val_batches)
        print(f"  ep={epoch+1} val_loss={val_loss:.4f}")
        train_log.append({"epoch": epoch + 1, "val_loss": val_loss})

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save_pretrained(os.path.join(args.output_dir, "best_adapter"))
            print(f"  ✓ saved best adapter (val_loss={val_loss:.4f})")

    train_time = time.time() - t_start
    print(f"\nTraining done in {train_time/60:.1f} min")
    with open(os.path.join(args.output_dir, "train_log.json"), "w") as f:
        json.dump({"train_time_sec": train_time, "log": train_log,
                    "best_val_loss": best_val_loss}, f, indent=2)

    # Ensure we use best adapter for eval
    print(f"\n[4/5] Reloading best adapter for evaluation...")
    from peft import PeftModel
    del model
    import gc; gc.collect(); torch.cuda.empty_cache()
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_NAME, torch_dtype=torch.bfloat16
    ).to("cuda")
    model = PeftModel.from_pretrained(base, os.path.join(args.output_dir, "best_adapter"))
    model.eval()

    # 6. Eval
    print("\n[5/5] Evaluation on test_task...")
    run_eval(model, processor, test_samples, args.output_dir)


if __name__ == "__main__":
    main()
