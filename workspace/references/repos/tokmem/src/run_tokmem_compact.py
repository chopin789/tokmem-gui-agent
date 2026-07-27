"""
TokMem with compact assistant format (original paper faithful port).

Assistant target is `<MEM_{website}_{op}>{letter} [value]` — no ELEMENT /
ACTION / VALUE scaffolding. This raises the memory token's share of the
training CE loss from ~4% (MCQ scaffolded) to ~20-30%, matching the
regime the original TokMem paper operates in (atomic Natural Instructions).

Prompt is still mcq_common.build_mcq_prompt (identical to Base/LoRA MCQ),
so the Base/LoRA/TokMem-compact comparison shares the same prompt
distribution — only the output format differs.

Metrics: Routing Acc, Element Acc, Op F1 (Mind2Web token F1), Step SR,
plus Conditional Ele.Acc on routing-correct subset. Coverage and
parse-failure rates are reported alongside.
"""

import argparse
import io
import json
import os
import random
import time
from collections import Counter, defaultdict

import torch
from PIL import Image
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from compact_common import (
    build_compact_assistant_body,
    parse_compact_output,
    score_compact_sample,
)
from data_preprocessing import assign_memory_token, load_multimodal_mind2web
from mcq_common import (
    aggregate_macro,
    aggregate_micro,
    build_mcq_prompt,
    prepare_mcq_samples,
)
from mcq_train_dataset import MCQTrainDataset, mcq_collate_fn
from model import TokMemGUIModel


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


def build_procedure_map(train_samples, min_count=5):
    counts = Counter()
    for s in train_samples:
        tok = assign_memory_token(s["website"], s["gt_operation"])
        counts[tok] += 1
    valid = {k: v for k, v in counts.items() if v >= min_count}
    return valid, counts


def attach_and_filter(samples, procedure_map):
    out, uncovered = [], 0
    for s in samples:
        tok = assign_memory_token(s["website"], s["gt_operation"])
        if tok not in procedure_map:
            uncovered += 1
            continue
        s2 = dict(s)
        s2["memory_token"] = tok
        out.append(s2)
    return out, uncovered


def move_batch_to_cuda(batch):
    gpu = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            if k == "pixel_values":
                gpu[k] = v.to("cuda", dtype=torch.bfloat16)
            else:
                gpu[k] = v.to("cuda")
    return gpu


def run_eval(tokmem, test_covered, output_dir, raw_test_count):
    """Greedy decode with compact parser and routing check."""
    processor = tokmem.processor
    tokenizer = tokmem.tokenizer
    print(f"\n[eval] on {len(test_covered)} covered samples (raw test: {raw_test_count})")
    results = []
    parse_failures = []
    pred_path = os.path.join(output_dir, "predictions_full.jsonl")
    pred_file = open(pred_path, "w", encoding="utf-8")

    t0 = time.time()
    n_total = len(test_covered)
    tokmem.eval()

    for i, s in enumerate(test_covered):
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
        text_prompt = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        proc_kwargs = {"text": [text_prompt], "padding": False, "return_tensors": "pt"}
        if image is not None:
            proc_kwargs["images"] = [image]

        pred = {
            "memory_token": None, "letter": None, "operation": None,
            "value": "", "parse_ok": False,
        }
        raw_text = ""
        try:
            inputs = processor(**proc_kwargs)
            gen_kwargs = {
                "input_ids": inputs["input_ids"].to("cuda"),
                "attention_mask": inputs["attention_mask"].to("cuda"),
                "max_new_tokens": 32,  # compact: 1 mem + 1 letter + ~8 value tokens
                "do_sample": False,
                "use_cache": True,
            }
            if "pixel_values" in inputs and inputs["pixel_values"] is not None:
                gen_kwargs["pixel_values"] = inputs["pixel_values"].to("cuda", dtype=torch.bfloat16)
            if "image_grid_thw" in inputs and inputs["image_grid_thw"] is not None:
                gen_kwargs["image_grid_thw"] = inputs["image_grid_thw"].to("cuda")
            with torch.no_grad():
                generated = tokmem.model.generate(**gen_kwargs)
            input_len = inputs["input_ids"].shape[1]
            gen_ids = generated[0, input_len:].tolist()

            pred = parse_compact_output(gen_ids, tokenizer, tokmem)
            raw_text = tokenizer.decode(
                [t for t in gen_ids if t != tokenizer.eos_token_id],
                skip_special_tokens=False,
            ).strip()
        except Exception as e:
            raw_text = f"[ERROR: {type(e).__name__}: {str(e)[:100]}]"

        scores = score_compact_sample(pred, s)

        record = {
            "annotation_id": s["annotation_id"],
            "action_uid": s["action_uid"],
            "website": s["website"],
            "gt_letter": s["gt_letter"],
            "gt_bni": s["gt_bni"],
            "gt_operation": s["gt_operation"],
            "gt_value": s["gt_value"],
            "gt_memory_token": s["memory_token"],
            "pred_memory_token": pred["memory_token"],
            "pred_letter": pred["letter"],
            "pred_operation": pred["operation"],
            "pred_value": pred["value"],
            "pred_bni": scores["pred_bni"],
            "routing_correct": scores["routing_correct"],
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

    # Aggregate
    micro = aggregate_micro(results)
    macro = aggregate_macro(results)
    parse_fail_count = sum(1 for r in results if r["parse_failed"])
    routing_hits = sum(1 for r in results if r["routing_correct"])
    n_total_results = len(results)

    # Conditional metrics on routing-correct subset
    routed = [r for r in results if r["routing_correct"]]
    if routed:
        cond_ele = sum(1 for r in routed if r["ele_correct"]) / len(routed)
        cond_op_f1 = sum(r["op_f1"] for r in routed) / len(routed)
        cond_sr = sum(1 for r in routed if r["step_sr"]) / len(routed)
    else:
        cond_ele = cond_op_f1 = cond_sr = 0.0

    micro["routing_accuracy"] = routing_hits / n_total_results if n_total_results else 0.0
    micro["conditional_ele_acc"] = cond_ele
    micro["conditional_op_f1"] = cond_op_f1
    micro["conditional_step_sr"] = cond_sr
    micro["parse_fail_count"] = parse_fail_count
    micro["parse_fail_rate"] = parse_fail_count / n_total_results if n_total_results else 0.0
    micro["eval_time_sec"] = eval_time
    micro["coverage_rate"] = n_total_results / raw_test_count if raw_test_count else 0.0
    micro["n_covered"] = n_total_results
    micro["n_raw_test"] = raw_test_count

    # By op_type
    by_op = defaultdict(list)
    for r in results:
        by_op[r["gt_operation"]].append(r)
    by_op_stats = {}
    for op, rs in by_op.items():
        n_op = len(rs)
        by_op_stats[op] = {
            "n": n_op,
            "ele_acc": sum(1 for r in rs if r["ele_correct"]) / n_op,
            "op_f1": sum(r["op_f1"] for r in rs) / n_op,
            "step_sr": sum(1 for r in rs if r["step_sr"]) / n_op,
            "routing_acc": sum(1 for r in rs if r["routing_correct"]) / n_op,
        }

    print(f"\n{'='*60}")
    print(f"TokMem Compact Eval on test_task ({n_total_results} samples, {eval_time/60:.1f} min)")
    print(f"Coverage: {n_total_results}/{raw_test_count} = {micro['coverage_rate']*100:.1f}%")
    print(f"{'='*60}")
    print(f"[Routing] accuracy = {micro['routing_accuracy']:.4f}")
    print(f"[Micro]")
    print(f"  Element Accuracy: {micro['ele_acc']:.4f}")
    print(f"  Op F1:            {micro['op_f1']:.4f}")
    print(f"  Step SR:          {micro['step_sr']:.4f}")
    print(f"[Conditional on routing-correct (n={len(routed)})]")
    print(f"  Ele.Acc:          {cond_ele:.4f}")
    print(f"  Op F1:            {cond_op_f1:.4f}")
    print(f"  Step SR:          {cond_sr:.4f}")
    print(f"[Macro] ({macro['n_tasks']} tasks)")
    print(f"  Element Accuracy: {macro['ele_acc']:.4f}")
    print(f"  Op F1:            {macro['op_f1']:.4f}")
    print(f"  Step SR:          {macro['step_sr']:.4f}")
    print(f"[By op_type]")
    for op in ("CLICK", "TYPE", "SELECT"):
        if op in by_op_stats:
            s_ = by_op_stats[op]
            print(f"  {op:<7}  n={s_['n']:<5}  Ele={s_['ele_acc']:.4f}  "
                  f"Op F1={s_['op_f1']:.4f}  SR={s_['step_sr']:.4f}  "
                  f"Route={s_['routing_acc']:.4f}")
    print(f"Parse fail rate: {micro['parse_fail_rate']:.4f}")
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
            "routing_acc": sum(1 for st in steps if st["routing_correct"]) / m,
        }
    with open(os.path.join(output_dir, "per_task_metrics.json"), "w") as f:
        json.dump(per_task_metrics, f, indent=2)

    print(f"\nResults saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Default 1e-3 (matches original TokMem paper for "
                             "compact-format training)")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--min_count", type=int, default=5)
    parser.add_argument("--output_dir", type=str,
                        default="/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/outputs/tokmem_compact_1ep")
    args = parser.parse_args()

    torch.manual_seed(42)
    random.seed(42)
    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Load and prepare MCQ samples
    print("[1/5] Loading data...")
    raw_train = load_multimodal_mind2web(DATA_DIR, split="train")
    raw_test = load_multimodal_mind2web(DATA_DIR, split="test_task")

    train_all = prepare_mcq_samples(raw_train, k=20, validate_screenshots=True, seed=42)
    test_all = prepare_mcq_samples(raw_test, k=20, validate_screenshots=True, seed=42)
    print(f"Train: {len(train_all)} prepared, Test: {len(test_all)} prepared")

    # 90/10 train/val split
    rng = random.Random(42)
    indices = list(range(len(train_all)))
    rng.shuffle(indices)
    val_size = min(500, len(train_all) // 10)
    val_all = [train_all[i] for i in indices[:val_size]]
    train_all = [train_all[i] for i in indices[val_size:]]

    # 2. Build procedure map from train
    procedure_map, raw_counts = build_procedure_map(train_all, min_count=args.min_count)
    procedure_tokens = sorted(procedure_map.keys())
    print(f"Procedure map: {len(procedure_tokens)} tokens (min_count={args.min_count})")
    print(f"  Total unique (website,op): {len(raw_counts)}")

    # 3. Attach memory tokens + filter uncovered
    train_cov, n_un_train = attach_and_filter(train_all, procedure_map)
    val_cov, n_un_val = attach_and_filter(val_all, procedure_map)
    test_cov, n_un_test = attach_and_filter(test_all, procedure_map)
    print(f"Train coverage: {len(train_cov)}/{len(train_all)} (uncovered: {n_un_train})")
    print(f"Val coverage:   {len(val_cov)}/{len(val_all)} (uncovered: {n_un_val})")
    print(f"Test coverage:  {len(test_cov)}/{len(test_all)} (uncovered: {n_un_test})")

    # Save config + procedure map
    config = {
        "method": "TokMem-compact",
        "protocol": "compact-assistant-body (original paper faithful port)",
        "assistant_format": "<MEM_{site}_{op}>{letter} [value]",
        "prompt_source": "mcq_common.build_mcq_prompt (identical to Base/LoRA MCQ)",
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "weight_decay": 1e-2,
        "warmup_ratio": 0.10,
        "max_length": 2048,
        "max_new_tokens_eval": 32,
        "k_candidates": 20,
        "seed": 42,
        "min_count": args.min_count,
        "n_procedures": len(procedure_tokens),
        "n_train_raw": len(train_all),
        "n_train_covered": len(train_cov),
        "n_val_raw": len(val_all),
        "n_val_covered": len(val_cov),
        "n_test_raw": len(test_all),
        "n_test_covered": len(test_cov),
    }
    with open(os.path.join(args.output_dir, "train_config.json"), "w") as f:
        json.dump(config, f, indent=2)
    with open(os.path.join(args.output_dir, "procedure_map.json"), "w") as f:
        json.dump(procedure_map, f, indent=2)

    # 4. Load TokMem model
    print("\n[2/5] Loading TokMem model...")
    tokmem = TokMemGUIModel(
        model_name=MODEL_NAME,
        procedure_tokens=procedure_tokens,
        device="cuda",
        dtype=torch.bfloat16,
    )

    # 5. Datasets with COMPACT body format
    train_ds = MCQTrainDataset(
        train_cov, tokmem.processor, max_length=2048,
        assistant_prefix_fn=lambda s: s["memory_token"],
        assistant_body_fn=build_compact_assistant_body,  # <-- the key line
    )
    val_ds = MCQTrainDataset(
        val_cov, tokmem.processor, max_length=2048,
        assistant_prefix_fn=lambda s: s["memory_token"],
        assistant_body_fn=build_compact_assistant_body,
    )
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        collate_fn=lambda b: mcq_collate_fn(b, tokmem.tokenizer), num_workers=0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        collate_fn=lambda b: mcq_collate_fn(b, tokmem.tokenizer), num_workers=0,
    )

    # 6. Training
    print("\n[3/5] Training (compact format)...")
    optimizer = AdamW(tokmem.get_trainable_parameters(), lr=args.lr, weight_decay=1e-2)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.10 * total_steps),
        num_training_steps=total_steps,
    )

    train_log = []
    best_val_loss = float("inf")
    t_start = time.time()

    for epoch in range(args.epochs):
        tokmem.train()
        for step, batch in enumerate(train_loader):
            batch_gpu = move_batch_to_cuda(batch)
            outputs = tokmem(**batch_gpu)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            if step % 20 == 0:
                lr_now = scheduler.get_last_lr()[0]
                elapsed = (time.time() - t_start) / 60
                print(f"  ep={epoch+1} step={step+1}/{len(train_loader)} "
                      f"loss={loss.item():.4f} lr={lr_now:.2e} elapsed={elapsed:.1f}m",
                      flush=True)
                train_log.append({"epoch": epoch + 1, "step": step + 1,
                                   "loss": loss.item(), "lr": lr_now})

        tokmem.eval()
        val_loss = 0.0
        n_val = 0
        with torch.no_grad():
            for batch in val_loader:
                batch_gpu = move_batch_to_cuda(batch)
                val_loss += tokmem(**batch_gpu).loss.item()
                n_val += 1
        val_loss /= max(1, n_val)
        print(f"  ep={epoch+1} val_loss={val_loss:.4f}")
        train_log.append({"epoch": epoch + 1, "val_loss": val_loss})

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            tokmem.save_memory_bank(os.path.join(args.output_dir, "best_memory_bank.pt"))
            print(f"  ✓ saved best memory bank (val_loss={val_loss:.4f})")

    train_time = time.time() - t_start
    print(f"\nTraining done in {train_time/60:.1f} min")
    with open(os.path.join(args.output_dir, "train_log.json"), "w") as f:
        json.dump({"train_time_sec": train_time, "log": train_log,
                    "best_val_loss": best_val_loss}, f, indent=2)

    print(f"\n[4/5] Reloading best memory bank for evaluation...")
    tokmem.load_memory_bank(os.path.join(args.output_dir, "best_memory_bank.pt"))

    print("\n[5/5] Evaluation on test_task (compact format)...")
    run_eval(tokmem, test_cov, args.output_dir, len(test_all))


if __name__ == "__main__":
    main()
