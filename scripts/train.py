#!/usr/bin/env python3
"""Train AC LoRA or TokMem adapters for Qwen3-VL."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from scripts.data_utils import (
    BACKBONE_PATH,
    BASE_TRAIN_JSONL,
    EXPERIMENTS_DIR,
    TOKMEM_TRAIN_JSONL,
    QwenACDataset,
    QwenVLDataCollator,
    load_ac_samples,
    tokmem_tokens_for_mode,
)
from scripts.model_utils import (
    add_tokmem_tokens,
    apply_lora_to_language_qv,
    freeze_all_but_token_embeddings,
    freeze_vision_encoder,
    load_base_model,
    load_processor,
    mark_only_lora_trainable,
    save_lora_checkpoint,
    save_tokmem_checkpoint,
    trainable_parameter_report,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["lora", "tokmem", "flat12", "bank12", "bank12_lora"], required=True)
    parser.add_argument("--lora_lr", type=float, default=2e-4, help="LoRA lr for bank12_lora (tokens use --lr)")
    parser.add_argument("--model_path", type=Path, default=BACKBONE_PATH)
    parser.add_argument("--train_jsonl", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum_steps", type=int, default=8)
    parser.add_argument("--dev_ratio", type=float, default=0.02)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--max_pixels", type=int, default=1024 * 1024)
    parser.add_argument("--max_train_steps", type=int, default=None)
    parser.add_argument("--max_eval_batches", type=int, default=None)
    parser.add_argument("--log_every_steps", type=int, default=100)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def distributed_context() -> Dict[str, Any]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    enabled = world_size > 1
    if enabled and not dist.is_initialized():
        if not torch.cuda.is_available():
            raise RuntimeError("distributed training requires CUDA")
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
    return {
        "enabled": enabled,
        "world_size": world_size,
        "rank": rank,
        "local_rank": local_rank,
        "is_main": rank == 0,
    }


def cleanup_distributed(ctx: Dict[str, Any]) -> None:
    if ctx["enabled"] and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def rank0_print(ctx: Dict[str, Any], payload: Any) -> None:
    if ctx["is_main"]:
        print(payload)


def configure_args(args: argparse.Namespace) -> argparse.Namespace:
    fallback = PROJECT_ROOT.parent / "model" / "Qwen3-VL-4B-Instruct"
    if not args.model_path.exists() and fallback.exists():
        args.model_path = fallback
    if args.train_jsonl is None:
        if args.mode == "tokmem":
            args.train_jsonl = TOKMEM_TRAIN_JSONL
        elif args.mode == "flat12":
            args.train_jsonl = PROJECT_ROOT / "OS-Genesis-mobile-data/train_ac_flat12.jsonl"
        elif args.mode == "bank12":
            args.train_jsonl = PROJECT_ROOT / "OS-Genesis-mobile-data/train_ac_bank12.jsonl"
        else:
            args.train_jsonl = BASE_TRAIN_JSONL
    if args.output_dir is None:
        args.output_dir = EXPERIMENTS_DIR / args.mode / "checkpoint"
    token_mode = args.mode in {"tokmem", "flat12", "bank12", "bank12_lora"}
    if args.lr is None:
        args.lr = 1e-3 if token_mode else 2e-4
    if token_mode and args.weight_decay != 0.0:
        print("Token embedding updates are row-masked; forcing weight_decay=0.0.")
        args.weight_decay = 0.0
    if args.debug:
        args.limit = 5 if args.limit is None else min(args.limit, 5)
        args.epochs = min(args.epochs, 1)
        args.max_train_steps = 1 if args.max_train_steps is None else min(args.max_train_steps, 1)
        args.max_eval_batches = 1 if args.max_eval_batches is None else min(args.max_eval_batches, 1)
    return args


def split_train_dev(samples: Sequence[Any], dev_ratio: float, seed: int) -> Tuple[List[Any], List[Any]]:
    samples = list(samples)
    if len(samples) <= 1:
        return samples, []
    rng = random.Random(seed)
    rng.shuffle(samples)
    dev_size = max(1, int(round(len(samples) * dev_ratio)))
    dev_size = min(dev_size, len(samples) - 1)
    return samples[dev_size:], samples[:dev_size]


def move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    moved: Dict[str, Any] = {}
    for key, value in batch.items():
        moved[key] = value.to(device) if torch.is_tensor(value) else value
    return moved


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if hasattr(model, "module") else model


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


def build_model_and_processor(args: argparse.Namespace) -> Tuple[Any, torch.nn.Module, Dict[str, Any]]:
    processor = load_processor(args.model_path, max_pixels=args.max_pixels)
    model = load_base_model(args.model_path, dtype=torch.bfloat16)
    adapter_config: Dict[str, Any] = {"mode": args.mode, "model_path": str(args.model_path)}

    if args.mode == "lora":
        replaced = apply_lora_to_language_qv(model, rank=8, alpha=16)
        freeze_vision_encoder(model)
        mark_only_lora_trainable(model)
        adapter_config.update(
            {
                "rank": 8,
                "alpha": 16,
                "target_suffixes": ["q_proj", "v_proj"],
                "replaced_modules": replaced,
            }
        )
    elif args.mode == "bank12_lora":
        # D: bank-12 procedural tokens (row-masked embedding) + LoRA q/v, both trainable.
        tokens = tokmem_tokens_for_mode("bank12")
        token_ids = add_tokmem_tokens(processor, model, tokens=tokens)
        replaced = apply_lora_to_language_qv(model, rank=8, alpha=16)
        freeze_vision_encoder(model)
        freeze_all_but_token_embeddings(model, token_ids)   # all frozen except 13 embedding rows
        for name, param in model.named_parameters():         # additionally unfreeze LoRA
            if "lora_A" in name or "lora_B" in name:
                param.requires_grad = True
        adapter_config.update({"tokmem_token_ids": token_ids, "tokens": list(tokens),
                               "rank": 8, "alpha": 16,
                               "target_suffixes": ["q_proj", "v_proj"], "replaced_modules": replaced})
    else:
        tokens = tokmem_tokens_for_mode(args.mode)
        token_ids = add_tokmem_tokens(processor, model, tokens=tokens)
        freeze_all_but_token_embeddings(model, token_ids)
        adapter_config.update({"tokmem_token_ids": token_ids, "tokens": list(tokens)})

    set_gradient_checkpointing(model)
    return processor, model, adapter_config


@torch.no_grad()
def evaluate_loss(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    max_batches: int | None,
    distributed: bool = False,
) -> float:
    if len(dataloader) == 0:
        return float("inf")
    model.eval()
    loss_sum = 0.0
    loss_count = 0
    for step, batch in enumerate(dataloader):
        if max_batches is not None and step >= max_batches:
            break
        batch = move_batch_to_device(batch, device)
        outputs = model(**batch)
        loss_sum += float(outputs.loss.detach().cpu())
        loss_count += 1
    model.train()
    if distributed:
        stats = torch.tensor([loss_sum, loss_count], dtype=torch.float64, device=device)
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        loss_sum = float(stats[0].item())
        loss_count = int(stats[1].item())
    return loss_sum / max(1, loss_count)


def save_checkpoint(
    args: argparse.Namespace,
    model: torch.nn.Module,
    processor: Any,
    adapter_config: Dict[str, Any],
    metrics: Dict[str, Any],
) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "lora":
        save_lora_checkpoint(model, args.output_dir, adapter_config)
        processor.save_pretrained(args.output_dir / "processor")
    elif args.mode == "bank12_lora":
        save_lora_checkpoint(model, args.output_dir, adapter_config)         # lora_adapter.pt + lora_config.json
        save_tokmem_checkpoint(model, processor, args.output_dir, tokens=adapter_config["tokens"])
        (args.output_dir / "tokmem_config.json").write_text(
            json.dumps(adapter_config, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        save_tokmem_checkpoint(model, processor, args.output_dir, tokens=adapter_config["tokens"])
        (args.output_dir / "tokmem_config.json").write_text(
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


def tokmem_grad_report(model: torch.nn.Module, token_ids: Sequence[int], tokens: Sequence[str]) -> Dict[str, float]:
    grad = model.get_input_embeddings().weight.grad
    if grad is None:
        return {}
    report: Dict[str, float] = {}
    for token, token_id in zip(tokens, token_ids):
        report[token] = float(grad[token_id].detach().float().norm().cpu())
    return report


def main() -> None:
    args = configure_args(parse_args())
    ctx = distributed_context()
    seed_everything(args.seed)

    samples = load_ac_samples(
        args.train_jsonl,
        image_root="train",
        limit=args.limit,
        drop_non_ac_actions=True,
        require_images=True,
    )
    train_samples, dev_samples = split_train_dev(samples, args.dev_ratio, args.seed)
    if not train_samples:
        raise RuntimeError("no training samples were loaded")

    processor, model, adapter_config = build_model_and_processor(args)
    device = torch.device(
        f"cuda:{ctx['local_rank']}" if ctx["enabled"] else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model.to(device)

    collator = QwenVLDataCollator(processor)
    train_dataset = QwenACDataset(train_samples)
    dev_dataset = QwenACDataset(dev_samples)
    train_sampler = (
        DistributedSampler(
            train_dataset,
            num_replicas=ctx["world_size"],
            rank=ctx["rank"],
            shuffle=True,
            seed=args.seed,
        )
        if ctx["enabled"]
        else None
    )
    dev_sampler = (
        DistributedSampler(
            dev_dataset,
            num_replicas=ctx["world_size"],
            rank=ctx["rank"],
            shuffle=False,
        )
        if ctx["enabled"] and len(dev_dataset) > 0
        else None
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=args.num_workers,
        collate_fn=collator,
    )
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        sampler=dev_sampler,
        num_workers=args.num_workers,
        collate_fn=collator,
    )

    trainable_params = [param for param in model.parameters() if param.requires_grad]
    if not trainable_params:
        raise RuntimeError("no trainable parameters found")
    if args.mode == "bank12_lora":
        lora_p = [p for n, p in model.named_parameters()
                  if p.requires_grad and ("lora_A" in n or "lora_B" in n)]
        tok_p = [p for n, p in model.named_parameters()
                 if p.requires_grad and not ("lora_A" in n or "lora_B" in n)]
        optimizer = torch.optim.AdamW(
            [{"params": tok_p, "lr": args.lr, "weight_decay": 0.0},
             {"params": lora_p, "lr": args.lora_lr, "weight_decay": args.weight_decay}])
        print(f"bank12_lora optimizer: {len(tok_p)} token-group @ lr={args.lr}, "
              f"{len(lora_p)} lora params @ lr={args.lora_lr}")
    else:
        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    if ctx["enabled"]:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[ctx["local_rank"]],
            output_device=ctx["local_rank"],
            find_unused_parameters=False,
        )

    report = trainable_parameter_report(unwrap_model(model))
    if args.mode in {"tokmem", "flat12", "bank12", "bank12_lora"}:
        report["row_masked_trainable_token_ids"] = adapter_config["tokmem_token_ids"]
        report["effective_trainable_embedding_rows"] = len(adapter_config["tokmem_token_ids"])
        report["tokens"] = adapter_config["tokens"]
        report["trainable_parameter_names"] = [
            name for name, param in unwrap_model(model).named_parameters() if param.requires_grad
        ]
    rank0_print(ctx, json.dumps({"train_samples": len(train_samples), "dev_samples": len(dev_samples), **report}, indent=2))

    best_dev_loss = float("inf")
    last_metrics: Dict[str, Any] | None = None
    loss_curve: List[Dict[str, Any]] = []
    global_step = 0
    optimizer.zero_grad(set_to_none=True)
    model.train()

    for epoch in range(args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        running_loss = 0.0
        optimizer_steps = 0
        for micro_step, batch in enumerate(train_loader):
            batch = move_batch_to_device(batch, device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                outputs = model(**batch)
                loss = outputs.loss / args.grad_accum_steps
            loss.backward()
            running_loss += float(loss.detach().cpu()) * args.grad_accum_steps

            should_step = (micro_step + 1) % args.grad_accum_steps == 0 or (micro_step + 1) == len(train_loader)
            if should_step:
                if args.mode in {"tokmem", "flat12", "bank12", "bank12_lora"} and (
                    global_step == 0
                    or (args.log_every_steps > 0 and (global_step + 1) % args.log_every_steps == 0)
                ):
                    grad_norms = tokmem_grad_report(
                        unwrap_model(model), adapter_config["tokmem_token_ids"], adapter_config["tokens"]
                    )
                    rank0_print(
                        ctx,
                        json.dumps(
                            {
                                "event": "tokmem_grad_norms",
                                "epoch": epoch + 1,
                                "next_global_step": global_step + 1,
                                "grad_norms": grad_norms,
                            },
                            ensure_ascii=False,
                        ),
                    )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                optimizer_steps += 1
                if args.log_every_steps > 0 and global_step % args.log_every_steps == 0:
                    log_stats = torch.tensor([running_loss, micro_step + 1], dtype=torch.float64, device=device)
                    if ctx["enabled"]:
                        dist.all_reduce(log_stats, op=dist.ReduceOp.SUM)
                    if ctx["is_main"]:
                        print(
                            json.dumps(
                                {
                                    "event": "train_progress",
                                    "epoch": epoch + 1,
                                    "global_step": global_step,
                                    "micro_step": micro_step + 1,
                                    "train_loss_so_far": float(log_stats[0].item())
                                    / max(1, int(log_stats[1].item())),
                                },
                                ensure_ascii=False,
                            )
                        )
                if args.max_train_steps is not None and global_step >= args.max_train_steps:
                    break

        train_stats = torch.tensor([running_loss, micro_step + 1], dtype=torch.float64, device=device)
        if ctx["enabled"]:
            dist.all_reduce(train_stats, op=dist.ReduceOp.SUM)
        train_loss = float(train_stats[0].item()) / max(1, int(train_stats[1].item()))
        dev_loss = evaluate_loss(model, dev_loader, device, args.max_eval_batches, distributed=ctx["enabled"])
        metrics = {
            "epoch": epoch + 1,
            "global_step": global_step,
            "optimizer_steps_this_epoch": optimizer_steps,
            "train_loss": train_loss,
            "dev_loss": dev_loss,
        }
        last_metrics = metrics
        if ctx["is_main"]:
            loss_curve.append(metrics)
            save_loss_curve(args.output_dir, loss_curve)
            print(json.dumps(metrics, ensure_ascii=False, indent=2))
        if dev_loss < best_dev_loss:
            best_dev_loss = dev_loss
            if ctx["is_main"]:
                save_checkpoint(args, unwrap_model(model), processor, adapter_config, metrics)
        if ctx["enabled"]:
            dist.barrier()
        if args.max_train_steps is not None and global_step >= args.max_train_steps:
            break

    if ctx["is_main"] and best_dev_loss == float("inf"):
        save_checkpoint(
            args,
            unwrap_model(model),
            processor,
            adapter_config,
            last_metrics or {"epoch": 0, "global_step": global_step, "train_loss": None, "dev_loss": None},
        )
    cleanup_distributed(ctx)


if __name__ == "__main__":
    main()
