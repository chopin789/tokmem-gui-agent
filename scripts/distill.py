#!/usr/bin/env python3
"""Online Policy Distillation from TokMem teachers into no-mem Qwen3-VL students."""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from scripts.auto_label import consecutive_scroll_lengths, next_context, route_label_for_record
from scripts.data_utils import (
    AC_ACTION_TYPES,
    BACKBONE_PATH,
    BASE_TRAIN_JSONL,
    EXPERIMENTS_DIR,
    build_generation_messages,
    extract_action_json,
    parse_record,
)
from scripts.model_utils import (
    apply_lora_to_language_qv,
    freeze_vision_encoder,
    load_base_model,
    load_lora_checkpoint,
    load_processor,
    load_tokmem_checkpoint,
    mark_only_lora_trainable,
    save_lora_checkpoint,
    trainable_parameter_report,
)


@dataclass(frozen=True)
class DistillSample:
    item_id: Any
    image: str
    image_path: Path
    prompt: str
    student_target: str
    teacher_prefix: str
    action_type: str
    raw: Dict[str, Any]

    @property
    def teacher_target(self) -> str:
        return self.teacher_prefix + self.student_target


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", choices=["7token", "bank12"], required=True)
    parser.add_argument("--student", choices=["lora", "full"], required=True)
    parser.add_argument("--model_path", type=Path, default=BACKBONE_PATH)
    parser.add_argument("--teacher_checkpoint", type=Path, default=None)
    parser.add_argument("--train_jsonl", type=Path, default=BASE_TRAIN_JSONL)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum_steps", type=int, default=8)
    parser.add_argument("--dev_ratio", type=float, default=0.02)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--alpha", type=float, default=0.5, help="KL weight; CE weight is 1-alpha.")
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--max_pixels", type=int, default=1024 * 1024)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max_train_steps", type=int, default=None)
    parser.add_argument("--max_eval_batches", type=int, default=None)
    parser.add_argument("--log_every_steps", type=int, default=20)
    parser.add_argument("--save_every_epoch", action="store_true")
    parser.add_argument("--student_device", type=str, default=None)
    parser.add_argument("--teacher_device", type=str, default=None)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--quiet", action="store_true", help="Disable tqdm progress bars; JSON logs are still printed.")
    return parser.parse_args()


def configure_args(args: argparse.Namespace) -> argparse.Namespace:
    fallback = PROJECT_ROOT.parent / "model" / "Qwen3-VL-4B-Instruct"
    if not args.model_path.exists() and fallback.exists():
        args.model_path = fallback
    if args.teacher_checkpoint is None:
        ckpt_name = "tokmem" if args.teacher == "7token" else "bank12"
        args.teacher_checkpoint = EXPERIMENTS_DIR / ckpt_name / "checkpoint"
    if args.output_dir is None:
        name = f"{args.student}_{'7token' if args.teacher == '7token' else 'bank12'}"
        args.output_dir = EXPERIMENTS_DIR / "distill" / name / "checkpoint"
    if args.epochs is None:
        args.epochs = 3 if args.student == "lora" else 2
    if args.lr is None:
        args.lr = 2e-4 if args.student == "lora" else 2e-5
    if args.debug:
        args.limit = 8 if args.limit is None else min(args.limit, 8)
        args.epochs = min(args.epochs, 1)
        args.max_train_steps = 1 if args.max_train_steps is None else min(args.max_train_steps, 1)
        args.max_eval_batches = 1 if args.max_eval_batches is None else min(args.max_eval_batches, 1)
    if args.student_device is None:
        args.student_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if args.teacher_device is None:
        args.teacher_device = args.student_device
    if not 0.0 <= args.alpha <= 1.0:
        raise ValueError("--alpha must be in [0, 1]")
    return args


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def set_gradient_checkpointing(model: torch.nn.Module) -> None:
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    for config in [getattr(model, "config", None), getattr(getattr(model, "config", None), "text_config", None)]:
        if config is not None and hasattr(config, "use_cache"):
            config.use_cache = False


def split_train_dev(samples: Sequence[DistillSample], dev_ratio: float, seed: int) -> Tuple[List[DistillSample], List[DistillSample]]:
    samples = list(samples)
    if len(samples) <= 1:
        return samples, []
    rng = random.Random(seed)
    rng.shuffle(samples)
    dev_size = max(1, int(round(len(samples) * dev_ratio)))
    dev_size = min(dev_size, len(samples) - 1)
    return samples[dev_size:], samples[:dev_size]


def action_type_for_record(record: Dict[str, Any]) -> Optional[str]:
    conversations = record.get("conversations") or []
    if len(conversations) < 2:
        return None
    action, _ = extract_action_json(conversations[1].get("value", ""))
    if not action:
        return None
    action_type = action.get("action_type")
    return str(action_type) if action_type in AC_ACTION_TYPES else None


def teacher_prefix_for_record(
    teacher: str,
    record: Dict[str, Any],
    index: int,
    records: Sequence[Dict[str, Any]],
    scroll_lengths: Dict[int, int],
) -> Optional[str]:
    action_type = action_type_for_record(record)
    if action_type is None:
        return None
    if teacher == "7token":
        return f"<MEM_{action_type}>"
    next_action_type, same_instruction = next_context(records, index)
    label = route_label_for_record(
        record,
        next_action_type=next_action_type,
        next_same_instruction=same_instruction,
        consecutive_scroll_count=scroll_lengths.get(index, 1),
    )
    if label is None:
        return f"<ACT_{action_type}>"
    return "".join(label.bank_tokens)


def load_distill_samples(args: argparse.Namespace) -> List[DistillSample]:
    raw_records = []
    for record in load_raw_jsonl(args.train_jsonl):
        if action_type_for_record(record) in AC_ACTION_TYPES:
            raw_records.append(record)
        if args.limit is not None and len(raw_records) >= args.limit:
            break
    scroll_lengths = consecutive_scroll_lengths(raw_records)
    samples: List[DistillSample] = []
    for index, record in enumerate(raw_records):
        parsed = parse_record(record, image_root="train")
        if not parsed.image_path.exists():
            raise FileNotFoundError(f"missing image for {parsed.item_id}: {parsed.image_path}")
        prefix = teacher_prefix_for_record(args.teacher, record, index, raw_records, scroll_lengths)
        if prefix is None or parsed.target is None:
            continue
        action_type = action_type_for_record(record)
        if action_type is None:
            continue
        samples.append(
            DistillSample(
                item_id=parsed.item_id,
                image=parsed.image,
                image_path=parsed.image_path,
                prompt=parsed.prompt,
                student_target=parsed.target,
                teacher_prefix=prefix,
                action_type=action_type,
                raw=record,
            )
        )
    return samples


def load_raw_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def build_messages(prompt: str, image_path: Path, target: Optional[str] = None) -> List[Dict[str, Any]]:
    messages = build_generation_messages(prompt, image_path)
    if target is not None:
        messages.append({"role": "assistant", "content": [{"type": "text", "text": target}]})
    return messages


class DistillCollator:
    def __init__(self, student_processor: Any, teacher_processor: Any):
        self.student_processor = student_processor
        self.teacher_processor = teacher_processor
        for processor in [self.student_processor, self.teacher_processor]:
            tokenizer = getattr(processor, "tokenizer", processor)
            if hasattr(tokenizer, "padding_side"):
                tokenizer.padding_side = "left"

    def _vision_inputs(self, messages: List[Dict[str, Any]]) -> Tuple[List[Any], List[Any]]:
        from qwen_vl_utils import process_vision_info

        image_inputs, video_inputs = process_vision_info(messages)
        return image_inputs or [], video_inputs or []

    def _build_batch(
        self,
        processor: Any,
        samples: Sequence[DistillSample],
        use_teacher_target: bool,
    ) -> Dict[str, Any]:
        full_texts: List[str] = []
        all_images: List[Any] = []
        all_videos: List[Any] = []
        mask_lens: List[int] = []

        for sample in samples:
            target = sample.teacher_target if use_teacher_target else sample.student_target
            prompt_messages = build_messages(sample.prompt, sample.image_path, target=None)
            full_messages = build_messages(sample.prompt, sample.image_path, target=target)
            prompt_text = processor.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
            mask_text = prompt_text + sample.teacher_prefix if use_teacher_target else prompt_text
            full_text = processor.apply_chat_template(full_messages, tokenize=False, add_generation_prompt=False)
            images, videos = self._vision_inputs(prompt_messages)
            mask_inputs = processor(
                text=[mask_text],
                images=images or None,
                videos=videos or None,
                padding=False,
                return_tensors="pt",
            )
            mask_lens.append(int(mask_inputs["input_ids"].shape[-1]))
            full_texts.append(full_text)
            all_images.extend(images)
            all_videos.extend(videos)

        batch = processor(
            text=full_texts,
            images=all_images or None,
            videos=all_videos or None,
            padding=True,
            return_tensors="pt",
        )
        labels = batch["input_ids"].clone()
        labels[batch["attention_mask"] == 0] = -100
        tokenizer = getattr(processor, "tokenizer", processor)
        padding_side = getattr(tokenizer, "padding_side", "right")
        seq_width = int(labels.shape[-1])
        for row, mask_len in enumerate(mask_lens):
            actual_len = int(batch["attention_mask"][row].sum().item())
            start = seq_width - actual_len if padding_side == "left" else 0
            end = min(start + mask_len, seq_width)
            labels[row, start:end] = -100
        batch["labels"] = labels
        return batch

    def __call__(self, samples: Sequence[DistillSample]) -> Dict[str, Any]:
        student = self._build_batch(self.student_processor, samples, use_teacher_target=False)
        teacher = self._build_batch(self.teacher_processor, samples, use_teacher_target=True)
        return {
            "student": student,
            "teacher": teacher,
            "metadata": [
                {
                    "id": sample.item_id,
                    "image": sample.image,
                    "action_type": sample.action_type,
                    "teacher_prefix": sample.teacher_prefix,
                }
                for sample in samples
            ],
        }


def move_batch(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


def model_inputs(batch: Dict[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in batch.items() if key != "labels"}


def response_logits_and_labels(logits: torch.Tensor, labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    mask = shift_labels != -100
    return shift_logits[mask], shift_labels[mask]


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    student_labels: torch.Tensor,
    teacher_labels: torch.Tensor,
    temperature: float,
    alpha: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    s_logits, gold = response_logits_and_labels(student_logits, student_labels)
    t_logits, _ = response_logits_and_labels(teacher_logits, teacher_labels)
    if s_logits.shape[0] == 0:
        raise RuntimeError("empty response mask; cannot compute distillation loss")
    if s_logits.shape[0] != t_logits.shape[0]:
        raise RuntimeError(f"student/teacher response token count mismatch: {s_logits.shape[0]} vs {t_logits.shape[0]}")
    vocab = min(s_logits.shape[-1], t_logits.shape[-1])
    s_logits = s_logits[:, :vocab].float()
    t_logits = t_logits[:, :vocab].float().to(s_logits.device)
    gold = gold.to(s_logits.device)

    ce_loss = F.cross_entropy(s_logits, gold)
    student_log_probs = F.log_softmax(s_logits / temperature, dim=-1)
    teacher_probs = F.softmax(t_logits / temperature, dim=-1)
    teacher_probs = teacher_probs / teacher_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    kl_loss = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean") * (temperature**2)
    loss = alpha * kl_loss + (1.0 - alpha) * ce_loss
    return loss, {
        "loss": float(loss.detach().cpu()),
        "kl_loss": float(kl_loss.detach().cpu()),
        "ce_loss": float(ce_loss.detach().cpu()),
        "tokens": int(s_logits.shape[0]),
    }


def build_teacher(args: argparse.Namespace, device: torch.device) -> Tuple[Any, torch.nn.Module]:
    processor_path = args.teacher_checkpoint / "processor" if (args.teacher_checkpoint / "processor").exists() else args.model_path
    processor = load_processor(processor_path, max_pixels=args.max_pixels)
    model = load_base_model(args.model_path, dtype=torch.bfloat16)
    load_tokmem_checkpoint(model, processor, args.teacher_checkpoint)
    for param in model.parameters():
        param.requires_grad = False
    model.to(device)
    model.eval()
    return processor, model


def build_student(args: argparse.Namespace, device: torch.device) -> Tuple[Any, torch.nn.Module, Dict[str, Any]]:
    processor = load_processor(args.model_path, max_pixels=args.max_pixels)
    model = load_base_model(args.model_path, dtype=torch.bfloat16)
    config: Dict[str, Any] = {
        "distill_student": args.student,
        "distill_teacher": args.teacher,
        "model_path": str(args.model_path),
        "alpha": args.alpha,
        "temperature": args.temperature,
    }
    if args.student == "lora":
        replaced = apply_lora_to_language_qv(model, rank=8, alpha=16)
        freeze_vision_encoder(model)
        mark_only_lora_trainable(model)
        config.update(
            {
                "rank": 8,
                "alpha_lora": 16,
                "target_suffixes": ["q_proj", "v_proj"],
                "replaced_modules": replaced,
            }
        )
    else:
        for param in model.parameters():
            param.requires_grad = True
    set_gradient_checkpointing(model)
    model.to(device)
    model.train()
    return processor, model, config


def save_checkpoint(
    args: argparse.Namespace,
    student_model: torch.nn.Module,
    student_processor: Any,
    adapter_config: Dict[str, Any],
    metrics: Dict[str, Any],
) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.student == "lora":
        save_lora_checkpoint(student_model, args.output_dir, adapter_config)
        student_processor.save_pretrained(args.output_dir / "processor")
    else:
        student_model.save_pretrained(args.output_dir, safe_serialization=False)
        student_processor.save_pretrained(args.output_dir)
    (args.output_dir / "distill_config.json").write_text(
        json.dumps(adapter_config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.output_dir / "training_args.json").write_text(
        json.dumps(vars(args), ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    (args.output_dir / "best_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def save_loss_curve(output_dir: Path, loss_curve: List[Dict[str, Any]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "loss_curve.json").write_text(
        json.dumps(loss_curve, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def append_step_metric(output_dir: Path, metric: Dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "step_metrics.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(metric, ensure_ascii=False) + "\n")


@torch.no_grad()
def evaluate_distill_loss(
    teacher_model: torch.nn.Module,
    student_model: torch.nn.Module,
    dataloader: DataLoader,
    student_device: torch.device,
    teacher_device: torch.device,
    args: argparse.Namespace,
) -> Dict[str, float]:
    if len(dataloader) == 0:
        return {"loss": float("inf"), "kl_loss": float("inf"), "ce_loss": float("inf")}
    student_model.eval()
    totals = {"loss": 0.0, "kl_loss": 0.0, "ce_loss": 0.0, "batches": 0.0, "tokens": 0.0}
    for step, batch in enumerate(dataloader):
        if args.max_eval_batches is not None and step >= args.max_eval_batches:
            break
        student_batch = move_batch(batch["student"], student_device)
        teacher_batch = move_batch(batch["teacher"], teacher_device)
        with torch.autocast(device_type=teacher_device.type, dtype=torch.bfloat16, enabled=teacher_device.type == "cuda"):
            teacher_out = teacher_model(**model_inputs(teacher_batch))
        with torch.autocast(device_type=student_device.type, dtype=torch.bfloat16, enabled=student_device.type == "cuda"):
            student_out = student_model(**model_inputs(student_batch))
        _, metrics = distillation_loss(
            student_out.logits,
            teacher_out.logits,
            student_batch["labels"],
            teacher_batch["labels"],
            args.temperature,
            args.alpha,
        )
        for key in ["loss", "kl_loss", "ce_loss", "tokens"]:
            totals[key] += float(metrics[key])
        totals["batches"] += 1.0
    student_model.train()
    den = max(1.0, totals["batches"])
    return {
        "loss": totals["loss"] / den,
        "kl_loss": totals["kl_loss"] / den,
        "ce_loss": totals["ce_loss"] / den,
        "tokens": totals["tokens"] / den,
    }


def main() -> None:
    args = configure_args(parse_args())
    seed_everything(args.seed)
    student_device = torch.device(args.student_device)
    teacher_device = torch.device(args.teacher_device)
    if student_device.type == "cuda":
        torch.cuda.set_device(student_device)

    samples = load_distill_samples(args)
    if not samples:
        raise RuntimeError("no distillation samples were loaded")
    train_samples, dev_samples = split_train_dev(samples, args.dev_ratio, args.seed)
    teacher_prefix_counts: Dict[str, int] = {}
    for sample in samples:
        teacher_prefix_counts[sample.teacher_prefix] = teacher_prefix_counts.get(sample.teacher_prefix, 0) + 1

    teacher_processor, teacher_model = build_teacher(args, teacher_device)
    student_processor, student_model, adapter_config = build_student(args, student_device)
    collator = DistillCollator(student_processor, teacher_processor)
    train_loader = DataLoader(
        train_samples,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collator,
    )
    dev_loader = DataLoader(
        dev_samples,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collator,
    )

    trainable_params = [param for param in student_model.parameters() if param.requires_grad]
    if not trainable_params:
        raise RuntimeError("student has no trainable parameters")
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    report = trainable_parameter_report(student_model)
    print(
        json.dumps(
            {
                "event": "distill_start",
                "teacher": args.teacher,
                "student": args.student,
                "train_samples": len(train_samples),
                "dev_samples": len(dev_samples),
                "student_device": str(student_device),
                "teacher_device": str(teacher_device),
                "teacher_prefix_counts": teacher_prefix_counts,
                **report,
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    best_dev_loss = float("inf")
    global_step = 0
    loss_curve: List[Dict[str, Any]] = []
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(args.epochs):
        running = {"loss": 0.0, "kl_loss": 0.0, "ce_loss": 0.0, "tokens": 0.0, "micro_steps": 0.0}
        progress = tqdm(train_loader, desc=f"distill:{args.student}:{args.teacher}:epoch{epoch + 1}", disable=args.quiet)
        for micro_step, batch in enumerate(progress):
            student_batch = move_batch(batch["student"], student_device)
            teacher_batch = move_batch(batch["teacher"], teacher_device)
            with torch.no_grad():
                with torch.autocast(device_type=teacher_device.type, dtype=torch.bfloat16, enabled=teacher_device.type == "cuda"):
                    teacher_out = teacher_model(**model_inputs(teacher_batch))
            with torch.autocast(device_type=student_device.type, dtype=torch.bfloat16, enabled=student_device.type == "cuda"):
                student_out = student_model(**model_inputs(student_batch))
                loss, metrics = distillation_loss(
                    student_out.logits,
                    teacher_out.logits,
                    student_batch["labels"],
                    teacher_batch["labels"],
                    args.temperature,
                    args.alpha,
                )
                scaled_loss = loss / args.grad_accum_steps
            scaled_loss.backward()

            for key in ["loss", "kl_loss", "ce_loss", "tokens"]:
                running[key] += float(metrics[key])
            running["micro_steps"] += 1.0

            should_step = (micro_step + 1) % args.grad_accum_steps == 0 or (micro_step + 1) == len(train_loader)
            if should_step:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if args.log_every_steps > 0 and global_step % args.log_every_steps == 0:
                    den = max(1.0, running["micro_steps"])
                    log_payload = {
                        "event": "train_progress",
                        "epoch": epoch + 1,
                        "global_step": global_step,
                        "train_loss_so_far": running["loss"] / den,
                        "train_kl_so_far": running["kl_loss"] / den,
                        "train_ce_so_far": running["ce_loss"] / den,
                        "avg_response_tokens": running["tokens"] / den,
                    }
                    append_step_metric(args.output_dir, log_payload)
                    print(json.dumps(log_payload, ensure_ascii=False))
                    progress.set_postfix(loss=f"{log_payload['train_loss_so_far']:.4f}")
                if args.max_train_steps is not None and global_step >= args.max_train_steps:
                    break

        den = max(1.0, running["micro_steps"])
        train_metrics = {
            "epoch": epoch + 1,
            "global_step": global_step,
            "train_loss": running["loss"] / den,
            "train_kl_loss": running["kl_loss"] / den,
            "train_ce_loss": running["ce_loss"] / den,
            "train_avg_response_tokens": running["tokens"] / den,
        }
        dev_metrics = evaluate_distill_loss(teacher_model, student_model, dev_loader, student_device, teacher_device, args)
        metrics = {
            **train_metrics,
            "dev_loss": dev_metrics["loss"],
            "dev_kl_loss": dev_metrics["kl_loss"],
            "dev_ce_loss": dev_metrics["ce_loss"],
            "dev_avg_response_tokens": dev_metrics["tokens"],
        }
        loss_curve.append(metrics)
        save_loss_curve(args.output_dir, loss_curve)
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
        if metrics["dev_loss"] < best_dev_loss:
            best_dev_loss = metrics["dev_loss"]
            save_checkpoint(args, student_model, student_processor, adapter_config, metrics)
        elif args.save_every_epoch:
            save_checkpoint(args, student_model, student_processor, adapter_config, metrics)
        if args.max_train_steps is not None and global_step >= args.max_train_steps:
            break

    if not (args.output_dir / "best_metrics.json").exists():
        save_checkpoint(
            args,
            student_model,
            student_processor,
            adapter_config,
            loss_curve[-1] if loss_curve else {"epoch": 0, "global_step": global_step},
        )


if __name__ == "__main__":
    main()
