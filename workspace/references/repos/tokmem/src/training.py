"""
TokMem-GUI Training Pipeline
"""

import os
import json
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from datetime import datetime
from typing import Optional, List, Dict


def train_tokmem(
    model,
    train_loader,
    val_loader=None,
    num_epochs: int = 1,
    lr: float = 5e-3,
    weight_decay: float = 0.0,
    gradient_accumulation_steps: int = 1,
    device: str = "cuda",
    save_dir: str = "checkpoints",
    log_interval: int = 50,
    val_interval: int = 500,
):
    """Train TokMem memory embeddings while keeping backbone frozen.

    Args:
        model: TokMemGUIModel instance
        train_loader: Training DataLoader
        val_loader: Optional validation DataLoader
        num_epochs: Number of training epochs
        lr: Learning rate (default 5e-3 per TokMem paper)
        weight_decay: Weight decay (default 0 per TokMem paper)
        gradient_accumulation_steps: Gradient accumulation steps
        device: Device to train on
        save_dir: Directory to save checkpoints
        log_interval: Print loss every N steps
        val_interval: Run validation every N steps
    """
    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    model.train()

    # Only optimize memory embeddings
    trainable_params = model.get_trainable_parameters()
    optimizer = AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    total_steps = len(train_loader) * num_epochs // gradient_accumulation_steps
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=total_steps // 10,
        num_training_steps=total_steps,
    )

    param_count = sum(p.numel() for p in trainable_params)
    print(f"Training config:")
    print(f"  Epochs: {num_epochs}")
    print(f"  Trainable params: {param_count:,}")
    print(f"  LR: {lr}, Weight decay: {weight_decay}")
    print(f"  Batch size (effective): {train_loader.batch_size * gradient_accumulation_steps}")
    print(f"  Total steps: {total_steps}")
    print()

    best_val_loss = float("inf")
    global_step = 0
    running_loss = 0.0
    running_mem_loss = 0.0
    running_count = 0

    for epoch in range(num_epochs):
        for batch_idx, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            # Build forward kwargs
            forward_kwargs = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
            }

            # Add vision inputs if present
            if "pixel_values" in batch and batch["pixel_values"] is not None:
                forward_kwargs["pixel_values"] = batch["pixel_values"].to(device, dtype=model.dtype)
            if "image_grid_thw" in batch and batch["image_grid_thw"] is not None:
                forward_kwargs["image_grid_thw"] = batch["image_grid_thw"].to(device)

            outputs = model(**forward_kwargs)
            loss = outputs.loss

            if loss is None:
                # Manual loss computation if model doesn't return it
                logits = outputs.logits
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                )

            # Compute memory token routing loss separately for monitoring
            with torch.no_grad():
                logits = outputs.logits
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                mem_mask = torch.isin(shift_labels, model.procedure_token_tensor)
                if mem_mask.any():
                    mem_loss = F.cross_entropy(
                        shift_logits.view(-1, shift_logits.size(-1))[mem_mask.view(-1)],
                        shift_labels.view(-1)[mem_mask.view(-1)],
                    )
                    running_mem_loss += mem_loss.item()

            loss = loss / gradient_accumulation_steps
            loss.backward()

            running_loss += loss.item() * gradient_accumulation_steps
            running_count += 1

            if (batch_idx + 1) % gradient_accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
                scheduler.step()
                global_step += 1

                if global_step % log_interval == 0:
                    avg_loss = running_loss / running_count
                    avg_mem_loss = running_mem_loss / max(running_count, 1)
                    current_lr = scheduler.get_last_lr()[0]
                    print(
                        f"Epoch {epoch+1}/{num_epochs} "
                        f"Step {global_step}/{total_steps} "
                        f"Loss: {avg_loss:.4f} "
                        f"MemLoss: {avg_mem_loss:.4f} "
                        f"LR: {current_lr:.6f}"
                    )
                    running_loss = 0.0
                    running_mem_loss = 0.0
                    running_count = 0

                # Validation
                if val_loader and val_interval > 0 and global_step % val_interval == 0:
                    val_loss = run_validation(model, val_loader, device)
                    print(f"  Validation Loss: {val_loss:.4f}")
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        ckpt_path = os.path.join(save_dir, f"memory_bank_best_{timestamp}.pt")
                        model.save_memory_bank(ckpt_path)
                        print(f"  New best! Saved to {ckpt_path}")
                    model.train()

        # Flush trailing accumulated gradients
        if (batch_idx + 1) % gradient_accumulation_steps != 0:
            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()
            global_step += 1

        # End of epoch: save checkpoint
        ckpt_path = os.path.join(save_dir, f"memory_bank_epoch{epoch+1}_{timestamp}.pt")
        model.save_memory_bank(ckpt_path)
        print(f"Epoch {epoch+1} checkpoint saved to {ckpt_path}")

        if val_loader:
            val_loss = run_validation(model, val_loader, device)
            print(f"Epoch {epoch+1} Validation Loss: {val_loss:.4f}")
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                ckpt_path = os.path.join(save_dir, f"memory_bank_best_{timestamp}.pt")
                model.save_memory_bank(ckpt_path)
            model.train()

    print(f"\nTraining complete. Best validation loss: {best_val_loss:.4f}")
    return {"best_val_loss": best_val_loss, "total_steps": global_step}


def run_validation(model, val_loader, device="cuda"):
    """Run validation and return average loss."""
    model.eval()
    total_loss = 0.0
    count = 0

    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            forward_kwargs = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
            }
            if "pixel_values" in batch and batch["pixel_values"] is not None:
                forward_kwargs["pixel_values"] = batch["pixel_values"].to(device, dtype=model.dtype)
            if "image_grid_thw" in batch and batch["image_grid_thw"] is not None:
                forward_kwargs["image_grid_thw"] = batch["image_grid_thw"].to(device)

            outputs = model(**forward_kwargs)
            loss = outputs.loss
            if loss is not None and not torch.isnan(loss):
                total_loss += loss.item()
                count += 1

    return total_loss / max(count, 1)


def train_continual(
    model,
    train_loader_fn,
    website_batches: List[List[str]],
    procedure_map: Dict[str, int],
    val_loader=None,
    num_epochs: int = 1,
    lr: float = 5e-3,
    device: str = "cuda",
    save_dir: str = "checkpoints",
):
    """Continual learning: introduce websites in batches, renormalize after each batch.

    Args:
        model: TokMemGUIModel
        train_loader_fn: Function(websites) -> DataLoader for the given website subset
        website_batches: List of website name lists, introduced sequentially
        procedure_map: Full procedure map
        val_loader: Validation DataLoader
        num_epochs: Epochs per batch
        lr: Learning rate
        device: Device
        save_dir: Checkpoint directory
    """
    os.makedirs(save_dir, exist_ok=True)

    all_seen_indices = []  # Indices of memory tokens from previously seen websites
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    for batch_idx, websites in enumerate(website_batches):
        print(f"\n{'='*60}")
        print(f"Batch {batch_idx+1}/{len(website_batches)}: Introducing {len(websites)} websites")
        print(f"Websites: {websites}")
        print(f"{'='*60}")

        # Identify new memory token indices for these websites
        new_indices = []
        for token_name, _ in procedure_map.items():
            # token_name format: <MEM_website_op>
            parts = token_name.strip("<>").split("_")
            if len(parts) >= 3:
                website = parts[1]  # Extract website from <MEM_website_op>
                if website in websites:
                    token_id = model.get_memory_token_id(token_name)
                    if token_id is not None:
                        idx = model.procedure_token_ids.index(token_id)
                        new_indices.append(idx)

        print(f"New memory tokens: {len(new_indices)}")

        # Create dataloader for this batch of websites
        train_loader = train_loader_fn(websites)

        # Train on this batch
        train_tokmem(
            model, train_loader, val_loader,
            num_epochs=num_epochs, lr=lr, device=device,
            save_dir=save_dir,
        )

        # Renormalize new embeddings
        if all_seen_indices:
            model.renormalize(new_indices, all_seen_indices)

        all_seen_indices.extend(new_indices)

        # Save checkpoint
        ckpt_path = os.path.join(
            save_dir,
            f"memory_bank_batch{batch_idx+1}_{timestamp}.pt",
        )
        model.save_memory_bank(ckpt_path)
        print(f"Checkpoint saved: {ckpt_path}")
