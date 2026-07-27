"""Evaluate all 5 folds' LoRA/TokMem checkpoints on desktop split (334 samples).

Desktop was excluded from training — this measures zero-shot generalization
(and potential negative transfer from web+mobile fine-tuning).

Usage:
  python eval_desktop_all.py --method lora   --device cuda:0
  python eval_desktop_all.py --method tokmem --device cuda:1
"""
import argparse, gc, json, os, sys
import torch

TOKMEM_SRC = os.path.join(os.path.dirname(__file__), "..", "..", "tokmem", "src")
sys.path.insert(0, os.path.abspath(TOKMEM_SRC))

from screenspot_data import PROCEDURE_TOKENS, MAX_PIXELS_NATIVE
from screenspot_eval import load_screenspot, evaluate
from screenspot_split import make_kfold_splits

MODEL_NAME = "/gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b"
KFOLD_DIR  = os.path.join(os.path.dirname(__file__), "..", "outputs", "kfold")
MIN_PIXELS = 28 * 28
MAX_PIXELS = MAX_PIXELS_NATIVE


def _ser(v):
    if isinstance(v, dict): return {k: _ser(x) for k, x in v.items()}
    if hasattr(v, "item"): return v.item()
    return v


def eval_lora_fold(device, fi, desktop_samples):
    from peft import PeftModel
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    adapter_dir = os.path.join(KFOLD_DIR, f"lora_fold{fi}", "lora_adapter")
    processor = AutoProcessor.from_pretrained(
        adapter_dir, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS
    )
    backbone = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_NAME, torch_dtype=torch.bfloat16
    ).to(device)
    model = PeftModel.from_pretrained(backbone, adapter_dir)
    model.eval()
    if hasattr(model, "config"): model.config.use_cache = True

    class Shim:
        def __init__(self, m): self.model = m
        def eval(self): self.model.eval()
    shim = Shim(model)
    metrics = evaluate(
        shim, processor, desktop_samples,
        device=device, method_name=f"LoRA.fold{fi}.desktop",
        use_mem_token=False, use_native_format=True,
    )
    del model, backbone, processor, shim
    gc.collect(); torch.cuda.empty_cache()
    return metrics


def eval_tokmem_fold(device, fi, desktop_samples):
    from model import TokMemGUIModel
    tokmem = TokMemGUIModel(
        model_name=MODEL_NAME, procedure_tokens=PROCEDURE_TOKENS,
        device=device, dtype=torch.bfloat16,
        min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS,
    )
    mem_ckpt = os.path.join(KFOLD_DIR, f"tokmem_fold{fi}", "tokmem_final.pt")
    tokmem.load_memory_bank(mem_ckpt)

    class Shim:
        def __init__(self, m): self.model = m.model
        def eval(self): self.model.eval()
    shim = Shim(tokmem)
    metrics = evaluate(
        shim, tokmem.processor, desktop_samples,
        device=device, method_name=f"TokMem.fold{fi}.desktop",
        use_mem_token=True, use_native_format=True,
    )
    del tokmem, shim
    gc.collect(); torch.cuda.empty_cache()
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["lora", "tokmem"], required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    samples = load_screenspot("../data/screenspot")
    _, desktop_samples = make_kfold_splits(samples, n_splits=5, seed=42)
    print(f"Desktop samples: {len(desktop_samples)}")

    runner = eval_lora_fold if args.method == "lora" else eval_tokmem_fold
    for fi in args.folds:
        print(f"\n{'='*60}\n{args.method.upper()} fold {fi} on desktop\n{'='*60}")
        metrics = runner(args.device, fi, desktop_samples)
        out = os.path.join(KFOLD_DIR, f"{args.method}_fold{fi}_desktop.json")
        with open(out, "w") as f:
            json.dump(_ser(metrics), f, indent=2)
        for sk in ["desktop_text", "desktop_icon"]:
            m = metrics.get(sk, {})
            print(f"  {sk}: n={m.get('n')}  acc={m.get('grounding_acc', 0)*100:.1f}%")


if __name__ == "__main__":
    main()
