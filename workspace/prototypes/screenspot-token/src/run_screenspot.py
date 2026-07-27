"""
Main entry: train (optional) + evaluate on ScreenSpot.

Usage:
  # Full run (train + eval all three methods)
  python run_screenspot.py

  # Eval only (no training, load existing checkpoints)
  python run_screenspot.py --eval-only

  # Single method
  python run_screenspot.py --method base   --device cuda:0
  python run_screenspot.py --method tokmem --device cuda:0
  python run_screenspot.py --method lora   --device cuda:0
"""

import argparse
import os
import sys

import torch

# Allow importing from tokmem/src
TOKMEM_SRC = os.path.join(os.path.dirname(__file__), "..", "..", "tokmem", "src")
sys.path.insert(0, os.path.abspath(TOKMEM_SRC))

from screenspot_data import PROCEDURE_TOKENS, MAX_PIXELS_NATIVE
from screenspot_eval import load_screenspot, evaluate, print_results_table

DATA_DIR       = os.path.join(os.path.dirname(__file__), "..", "data")
SEECLICK_DIR   = os.path.join(DATA_DIR, "seeclick")
SCREENSPOT_DIR = os.path.join(DATA_DIR, "screenspot")
OUTPUT_DIR     = os.path.join(os.path.dirname(__file__), "..", "outputs")

MODEL_NAME = "/gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b"
MIN_PIXELS = 28 * 28
MAX_PIXELS = MAX_PIXELS_NATIVE  # 1280×28×28, shared by all three methods


# ── Base (zero-shot) ───────────────────────────────────────────────────────

def eval_base(samples, device):
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

    print(f"\n{'='*60}\nEvaluating Base (zero-shot)\n{'='*60}")

    processor = AutoProcessor.from_pretrained(
        MODEL_NAME, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS
    )
    backbone = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_NAME, torch_dtype=torch.bfloat16
    ).to(device)

    # Wrap in a thin shim that has .model attribute (eval expects model.model.generate)
    class BaseShim:
        def __init__(self, m):
            self.model = m
        def eval(self):
            self.model.eval()

    shim = BaseShim(backbone)

    metrics = evaluate(
        shim, processor, samples,
        device=device,
        method_name="Base",
        use_mem_token=False,
        use_native_format=True,   # Qwen native grounding: bbox_2d JSON, pixel coords
    )
    return metrics


# ── TokMem ────────────────────────────────────────────────────────────────

def train_and_eval_tokmem(samples, device, eval_only=False, ckpt_path=None):
    from model import TokMemGUIModel
    from screenspot_train import train_tokmem_grounding

    print(f"\n{'='*60}\nTokMem (4 tokens)\n{'='*60}")

    save_dir = os.path.join(OUTPUT_DIR, "tokmem")
    os.makedirs(save_dir, exist_ok=True)

    if eval_only:
        model = TokMemGUIModel(
            model_name=MODEL_NAME,
            procedure_tokens=PROCEDURE_TOKENS,
            device=device,
            dtype=torch.bfloat16,
            min_pixels=MIN_PIXELS,
            max_pixels=MAX_PIXELS,
        )
        path = ckpt_path or os.path.join(save_dir, "tokmem_final.pt")
        model.load_memory_bank(path)
        print(f"Loaded checkpoint: {path}")
    else:
        # train_tokmem_grounding creates model internally, trains, saves, and returns it
        model = train_tokmem_grounding(device=device, save_dir=save_dir)

    # Wrap: eval expects model.model.generate
    class TokMemShim:
        def __init__(self, m):
            self.model = m.model
        def eval(self):
            self.model.eval()

    shim = TokMemShim(model)

    metrics = evaluate(
        shim, model.processor, samples,
        device=device,
        method_name="TokMem",
        use_mem_token=True,
        use_native_format=True,   # native bbox_2d JSON; strip mem_token before parsing
    )
    return metrics


# ── LoRA ──────────────────────────────────────────────────────────────────

def train_and_eval_lora(samples, device, eval_only=False, ckpt_path=None):
    from screenspot_train import train_lora_grounding
    from transformers import AutoProcessor

    print(f"\n{'='*60}\nLoRA baseline\n{'='*60}")

    save_dir = os.path.join(OUTPUT_DIR, "lora")
    os.makedirs(save_dir, exist_ok=True)

    if eval_only:
        from peft import PeftModel
        from transformers import Qwen2_5_VLForConditionalGeneration
        adapter_dir = ckpt_path or os.path.join(save_dir, "lora_adapter")
        processor   = AutoProcessor.from_pretrained(adapter_dir, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
        backbone    = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL_NAME, torch_dtype=torch.bfloat16
        ).to(device)
        model = PeftModel.from_pretrained(backbone, adapter_dir)
    else:
        model, processor = train_lora_grounding(device=device, save_dir=save_dir)

    class LoRAShim:
        def __init__(self, m):
            self.model = m
        def eval(self):
            self.model.eval()

    shim = LoRAShim(model)

    metrics = evaluate(
        shim, processor, samples,
        device=device,
        method_name="LoRA",
        use_mem_token=False,
        use_native_format=True,   # trained and evaluated with native bbox_2d JSON
    )
    return metrics


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["all", "base", "tokmem", "lora"], default="all")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--tokmem-ckpt", default=None)
    parser.add_argument("--lora-ckpt",   default=None)
    args = parser.parse_args()

    print(f"Loading ScreenSpot samples from {SCREENSPOT_DIR}...")
    samples = load_screenspot(SCREENSPOT_DIR)

    all_metrics = {}

    if args.method in ("all", "base"):
        all_metrics["Base"] = eval_base(samples, args.device)

    if args.method in ("all", "tokmem"):
        all_metrics["TokMem"] = train_and_eval_tokmem(
            samples, args.device,
            eval_only=args.eval_only,
            ckpt_path=args.tokmem_ckpt,
        )

    if args.method in ("all", "lora"):
        all_metrics["LoRA"] = train_and_eval_lora(
            samples, args.device,
            eval_only=args.eval_only,
            ckpt_path=args.lora_ckpt,
        )

    print_results_table(all_metrics)


if __name__ == "__main__":
    main()
