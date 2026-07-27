"""
5-fold cross-validation on ScreenSpot itself.

Splits screenshots 80/20 (stratified by data_source × data_type) and runs
all three methods (Base / LoRA / TokMem) per fold using the SAME train/test
split.  Each fold builds a fresh model — no carry-over.

LoRA  : r=4, lr=1e-4, target=q_proj+v_proj, 3 epochs
TokMem: 4 tokens (web/mobile × text/icon), lr=2e-4, 3 epochs
Both  : native bbox_2d JSON format, max_pixels=1280×28×28

Usage:
  # Run all folds for one method on one device
  python screenspot_kfold.py --method base   --device cuda:0
  python screenspot_kfold.py --method lora   --device cuda:0
  python screenspot_kfold.py --method tokmem --device cuda:1

  # Single fold (e.g., for sanity check)
  python screenspot_kfold.py --method lora --device cuda:0 --folds 0

Output:
  outputs/kfold/<method>_fold<i>.json — per-fold metrics dict
"""

import argparse
import gc
import json
import os
import sys

import torch

# Allow importing tokmem/src
TOKMEM_SRC = os.path.join(os.path.dirname(__file__), "..", "..", "tokmem", "src")
sys.path.insert(0, os.path.abspath(TOKMEM_SRC))

from screenspot_data import PROCEDURE_TOKENS, MAX_PIXELS_NATIVE
from screenspot_eval import load_screenspot, evaluate
from screenspot_split import make_kfold_splits, summarize_split
from screenspot_train import train_lora_grounding, train_tokmem_grounding


MODEL_NAME     = "/gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b"
SCREENSPOT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "screenspot")
OUTPUT_DIR     = os.path.join(os.path.dirname(__file__), "..", "outputs", "kfold")
MIN_PIXELS     = 28 * 28
MAX_PIXELS     = MAX_PIXELS_NATIVE

LORA_R         = 4
LORA_ALPHA     = 8
LORA_LR        = 1e-4
LORA_TARGETS   = ("q_proj", "v_proj")
TOKMEM_LR      = 2e-4
NUM_EPOCHS     = 3
N_FOLDS        = 5
SEED           = 42


# ── Per-method runners ─────────────────────────────────────────────────────

def run_base(device, train_samples, test_samples, fold_idx, save_dir):
    """Base: no training, just evaluate the test split."""
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

    print(f"\n[Fold {fold_idx}] Base eval on {len(test_samples)} test samples")
    processor = AutoProcessor.from_pretrained(
        MODEL_NAME, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS
    )
    backbone = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_NAME, torch_dtype=torch.bfloat16
    ).to(device)

    class BaseShim:
        def __init__(self, m): self.model = m
        def eval(self): self.model.eval()

    shim = BaseShim(backbone)
    metrics = evaluate(
        shim, processor, test_samples,
        device=device,
        method_name=f"Base.fold{fold_idx}",
        use_mem_token=False,
        use_native_format=True,
    )
    del backbone, shim
    gc.collect(); torch.cuda.empty_cache()
    return metrics


def run_lora(device, train_samples, test_samples, fold_idx, save_dir):
    """LoRA: train fresh on train_samples, eval on test_samples."""
    fold_save = os.path.join(save_dir, f"lora_fold{fold_idx}")
    os.makedirs(fold_save, exist_ok=True)

    model, processor = train_lora_grounding(
        device=device,
        save_dir=fold_save,
        samples=train_samples,
        lr=LORA_LR,
        num_epochs=NUM_EPOCHS,
        lora_r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=LORA_TARGETS,
        log_interval=50,
    )
    model.eval()  # disable dropout for inference

    # Disable gradient checkpointing for inference (use_cache must be True)
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    if hasattr(model, "config"):
        model.config.use_cache = True

    class LoRAShim:
        def __init__(self, m): self.model = m
        def eval(self): self.model.eval()

    shim = LoRAShim(model)
    metrics = evaluate(
        shim, processor, test_samples,
        device=device,
        method_name=f"LoRA.fold{fold_idx}",
        use_mem_token=False,
        use_native_format=True,
    )
    del model, processor, shim
    gc.collect(); torch.cuda.empty_cache()
    return metrics


def run_tokmem(device, train_samples, test_samples, fold_idx, save_dir):
    """TokMem: train fresh memory bank, eval on test_samples."""
    fold_save = os.path.join(save_dir, f"tokmem_fold{fold_idx}")
    os.makedirs(fold_save, exist_ok=True)

    model = train_tokmem_grounding(
        device=device,
        save_dir=fold_save,
        samples=train_samples,
        lr=TOKMEM_LR,
        num_epochs=NUM_EPOCHS,
        procedure_tokens=PROCEDURE_TOKENS,
        log_interval=50,
    )

    class TokMemShim:
        def __init__(self, m): self.model = m.model
        def eval(self): self.model.eval()

    shim = TokMemShim(model)
    metrics = evaluate(
        shim, model.processor, test_samples,
        device=device,
        method_name=f"TokMem.fold{fold_idx}",
        use_mem_token=True,
        use_native_format=True,
    )
    del model, shim
    gc.collect(); torch.cuda.empty_cache()
    return metrics


METHOD_RUNNERS = {
    "base":   run_base,
    "lora":   run_lora,
    "tokmem": run_tokmem,
}


# ── Main ───────────────────────────────────────────────────────────────────

def _serializable(metrics_dict):
    """Strip numpy scalars / tensors from metrics so json.dump works."""
    out = {}
    for k, v in metrics_dict.items():
        if isinstance(v, dict):
            out[k] = _serializable(v)
        elif hasattr(v, "item"):
            out[k] = v.item()
        else:
            out[k] = v
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["base", "lora", "tokmem"], required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--folds",  type=int, nargs="+", default=None,
                        help="Specific fold indices to run (default: all 5)")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Build splits ONCE (deterministic by seed)
    print(f"Loading ScreenSpot from {SCREENSPOT_DIR}...")
    samples = load_screenspot(SCREENSPOT_DIR)
    folds, desktop_samples = make_kfold_splits(samples, n_splits=N_FOLDS, seed=SEED)
    summarize_split(folds, desktop_samples)

    fold_indices = args.folds if args.folds else list(range(N_FOLDS))
    runner = METHOD_RUNNERS[args.method]

    for fi in fold_indices:
        train_samples, test_samples = folds[fi]
        print(f"\n{'#'*72}\n# Fold {fi}: {args.method}  "
              f"train={len(train_samples)} test={len(test_samples)}\n{'#'*72}")

        metrics = runner(args.device, train_samples, test_samples, fi, OUTPUT_DIR)

        out_path = os.path.join(OUTPUT_DIR, f"{args.method}_fold{fi}.json")
        with open(out_path, "w") as f:
            json.dump(_serializable(metrics), f, indent=2)
        print(f"\n[Fold {fi}] {args.method} metrics written to {out_path}")


if __name__ == "__main__":
    main()
