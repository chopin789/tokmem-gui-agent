"""Quick Base eval on desktop_text + desktop_icon subsets (reference only)."""
import os, sys, json, gc
import torch
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "tokmem", "src")))
from screenspot_data import MAX_PIXELS_NATIVE
from screenspot_eval import load_screenspot, evaluate
from screenspot_split import make_kfold_splits

MODEL_NAME = "/gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b"

def main():
    samples = load_screenspot("../data/screenspot")
    _, desktop_samples = make_kfold_splits(samples, n_splits=5, seed=42)
    print(f"Desktop samples: {len(desktop_samples)}")

    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    processor = AutoProcessor.from_pretrained(
        MODEL_NAME, min_pixels=28*28, max_pixels=MAX_PIXELS_NATIVE
    )
    backbone = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_NAME, torch_dtype=torch.bfloat16
    ).to("cuda:0")

    class Shim:
        def __init__(self, m): self.model = m
        def eval(self): self.model.eval()
    shim = Shim(backbone)

    metrics = evaluate(
        shim, processor, desktop_samples,
        device="cuda:0",
        method_name="Base.desktop",
        use_mem_token=False,
        use_native_format=True,
    )
    out_path = "/gfs/space/private/xb/gui-agent/workspace/prototypes/screenspot-token/outputs/kfold/base_desktop_full.json"
    def _ser(v):
        if isinstance(v, dict): return {k: _ser(x) for k, x in v.items()}
        if hasattr(v, "item"): return v.item()
        return v
    with open(out_path, "w") as f:
        json.dump(_ser(metrics), f, indent=2)
    for sk in ["desktop_text", "desktop_icon"]:
        m = metrics.get(sk, {})
        print(f"  {sk}: n={m.get('n')}  acc={m.get('grounding_acc', 0)*100:.1f}%  parse={m.get('parse_rate', 0)*100:.1f}%")

if __name__ == "__main__":
    main()
