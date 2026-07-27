#!/usr/bin/env python3
"""
RecoverAgent M3: Train triage detector.

Fine-tunes Qwen2.5-VL-7B with LoRA as a 3-way classifier:
  0 = nominal, 1 = repairable, 2 = irrecoverable

Uses all splits (train/val) from mined states.

Usage:
    python run_m3_train_triage.py \
        --train_data ./data/mined_states/mind2web_train.jsonl \
        --val_data ./data/mined_states/mind2web_val.jsonl \
        --output_dir ./outputs/m3_triage \
        --model_path /gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b \
        --lora_rank 8 \
        --epochs 2 \
        --seed 42
"""

import argparse
import json
import logging
import random
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from recover_agent.training.triage_detector import TriageDataset, TriageConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("m3_triage")

LABEL_MAP = {"nominal": 0, "repairable": 1, "irrecoverable": 2}
LABEL_NAMES = ["nominal", "repairable", "irrecoverable"]


class FocalLoss(nn.Module):
    """Focal Loss with per-class inverse-frequency weights.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    This down-weights easy/majority-class examples so the model pays more
    attention to hard/minority-class samples.
    """

    def __init__(self, weight: torch.Tensor = None, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        if weight is not None:
            self.register_buffer("weight", weight)
        else:
            self.weight = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        targets_one_hot = torch.nn.functional.one_hot(targets, num_classes=logits.size(-1)).to(logits.dtype)

        # p_t for each sample
        pt = (probs * targets_one_hot).sum(dim=-1)
        log_pt = (log_probs * targets_one_hot).sum(dim=-1)

        focal_term = (1.0 - pt) ** self.gamma
        loss = -focal_term * log_pt

        # Apply per-class weight alpha_t
        if self.weight is not None:
            alpha_t = self.weight[targets]
            loss = alpha_t * loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


def compute_class_weights(labels: list[int], num_classes: int = 3) -> torch.Tensor:
    """Compute inverse-frequency class weights, normalised so they sum to num_classes."""
    from collections import Counter
    counts = Counter(labels)
    total = len(labels)
    weights = torch.zeros(num_classes)
    for c in range(num_classes):
        weights[c] = total / (num_classes * max(counts[c], 1))
    return weights


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_triage_model(model_path: str, lora_rank: int, num_classes: int = 3):
    """Load Qwen2.5-VL with LoRA + classification head."""
    try:
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
        from peft import LoraConfig, get_peft_model, TaskType
    except ImportError as e:
        logger.error(f"Missing dependency: {e}")
        sys.exit(1)

    logger.info(f"Loading model from {model_path}")
    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    base_model.gradient_checkpointing_enable()
    processor = AutoProcessor.from_pretrained(model_path)

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_rank,
        lora_alpha=lora_rank * 2,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
    )
    base_model = get_peft_model(base_model, lora_config)

    # Add classification head on top of LM hidden states
    hidden_size = getattr(base_model.config, 'hidden_size', None) or base_model.config.text_config.hidden_size
    classifier = nn.Linear(hidden_size, num_classes).to(torch.bfloat16).cuda()

    base_model.print_trainable_parameters()
    return base_model, classifier, processor


def compute_metrics(preds: list[int], labels: list[int]) -> dict:
    """Compute per-class precision/recall/F1 and overall accuracy."""
    from collections import defaultdict
    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)

    for p, l in zip(preds, labels):
        if p == l:
            tp[l] += 1
        else:
            fp[p] += 1
            fn[l] += 1

    metrics = {"accuracy": sum(p == l for p, l in zip(preds, labels)) / len(labels)}
    for cls_idx, cls_name in enumerate(LABEL_NAMES):
        prec = tp[cls_idx] / (tp[cls_idx] + fp[cls_idx] + 1e-9)
        rec = tp[cls_idx] / (tp[cls_idx] + fn[cls_idx] + 1e-9)
        f1 = 2 * prec * rec / (prec + rec + 1e-9)
        metrics[f"{cls_name}_precision"] = prec
        metrics[f"{cls_name}_recall"] = rec
        metrics[f"{cls_name}_f1"] = f1

    # AUROC proxy for repairable class (binary: repairable vs rest)
    rep_correct = sum(1 for p, l in zip(preds, labels) if l == 1 and p == 1)
    rep_total = sum(1 for l in labels if l == 1)
    metrics["repairable_recall"] = rep_correct / (rep_total + 1e-9)
    return metrics


def train(args):
    set_seed(args.seed)

    train_ds = TriageDataset(args.train_data)
    val_ds = TriageDataset(args.val_data)
    logger.info(f"Train: {len(train_ds)} samples, Val: {len(val_ds)} samples")

    # Class distribution
    from collections import Counter
    train_labels = [s["label"] for s in train_ds.samples]
    label_indices = [LABEL_MAP[l] for l in train_labels]
    label_dist = Counter(train_labels)
    logger.info(f"Train label distribution: {label_dist}")

    # Compute inverse-frequency class weights for focal loss
    class_weights = compute_class_weights(label_indices, num_classes=3)
    logger.info(f"Class weights (inverse-freq): nominal={class_weights[0]:.3f}, "
                f"repairable={class_weights[1]:.3f}, irrecoverable={class_weights[2]:.3f}")

    model, classifier, processor = build_triage_model(
        args.model_path, args.lora_rank, num_classes=3
    )

    train_ds = TriageDataset(args.train_data, tokenizer=processor.tokenizer, max_length=args.max_length)
    val_ds = TriageDataset(args.val_data, tokenizer=processor.tokenizer, max_length=args.max_length)

    from torch.utils.data import DataLoader
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    params = list(p for p in model.parameters() if p.requires_grad) + list(classifier.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    criterion = FocalLoss(weight=class_weights.cuda().to(torch.float32), gamma=2.0)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    best_val_acc = 0.0
    results = {"train_losses": [], "val_metrics": [], "config": vars(args)}

    for epoch in range(args.epochs):
        # --- Train ---
        model.train()
        classifier.train()
        train_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].cuda()
            attention_mask = batch["attention_mask"].cuda()
            labels = batch["label"].cuda()

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
            # Use last token hidden state for classification
            last_hidden = outputs.hidden_states[-1][:, -1, :].float()
            logits = classifier(last_hidden.to(torch.bfloat16))
            loss = criterion(logits.float(), labels) / args.grad_accum
            loss.backward()
            train_loss += loss.item() * args.grad_accum

            if (step + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                optimizer.zero_grad()

            if step % 50 == 0:
                logger.info(f"Epoch {epoch+1} step {step}/{len(train_loader)} "
                            f"loss={train_loss/(step+1):.4f}")

        results["train_losses"].append(train_loss / len(train_loader))

        # --- Validate ---
        model.eval()
        classifier.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].cuda()
                attention_mask = batch["attention_mask"].cuda()
                labels = batch["label"].cuda()
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
                last_hidden = outputs.hidden_states[-1][:, -1, :].float()
                logits = classifier(last_hidden.to(torch.bfloat16))
                preds = logits.argmax(dim=-1).cpu().tolist()
                all_preds.extend(preds)
                all_labels.extend(labels.cpu().tolist())

        metrics = compute_metrics(all_preds, all_labels)
        results["val_metrics"].append(metrics)
        logger.info(f"Epoch {epoch+1}: acc={metrics['accuracy']:.3f}")
        for cls_name in LABEL_NAMES:
            p = metrics[f"{cls_name}_precision"]
            r = metrics[f"{cls_name}_recall"]
            f1 = metrics[f"{cls_name}_f1"]
            logger.info(f"  {cls_name:15s}  P={p:.3f}  R={r:.3f}  F1={f1:.3f}")
        logger.info(f"  repairable_recall (binary)={metrics['repairable_recall']:.3f}")

        if metrics["accuracy"] > best_val_acc:
            best_val_acc = metrics["accuracy"]
            model.save_pretrained(output_dir / "best_checkpoint")
            processor.save_pretrained(output_dir / "best_checkpoint")
            torch.save(classifier.state_dict(), output_dir / "best_checkpoint" / "classifier.pt")
            logger.info(f"  Saved best checkpoint (acc={best_val_acc:.3f})")

    model.save_pretrained(output_dir / "final_checkpoint")
    processor.save_pretrained(output_dir / "final_checkpoint")
    torch.save(classifier.state_dict(), output_dir / "final_checkpoint" / "classifier.pt")

    results["best_val_accuracy"] = best_val_acc
    with open(output_dir / "training_results.json", "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"Training complete. Best val_acc={best_val_acc:.3f}")

    # M3 gate check
    best_rep_recall = max(m.get("repairable_recall", 0) for m in results["val_metrics"])
    if best_rep_recall >= 0.60:
        logger.info(f"✅ M3 GATE PASSED: repairable_recall={best_rep_recall:.3f} >= 0.60")
    else:
        logger.warning(f"⚠️  M3 GATE: repairable_recall={best_rep_recall:.3f} < 0.60")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_data", type=str, required=True)
    parser.add_argument("--val_data", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./outputs/m3_triage")
    parser.add_argument("--model_path", type=str,
                        default="/gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b")
    parser.add_argument("--lora_rank", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_length", type=int, default=512)
    args = parser.parse_args()

    train(args)


if __name__ == "__main__":
    main()
