"""
Bad-case analysis on fold 0.

Re-runs inference on the fold-0 test set using the trained checkpoints
(Base = frozen Qwen2.5-VL, LoRA = outputs/kfold/lora_fold0/lora_adapter,
TokMem = outputs/kfold/tokmem_fold0/tokmem_final.pt) and saves per-sample
raw outputs to JSONL.

Produces four views the user asked for:
  (1) 10 random TokMem-wrong samples — full raw output
  (2) 5 samples TokMem-wrong but Base-right — side-by-side outputs
  (3) TokMem route-correct-but-grounding-wrong samples
  (4) Contrast mobile_text-hit vs web_text-miss for TokMem

Usage:  python bad_case_analysis.py --device cuda:0
"""

import argparse
import gc
import json
import os
import random
import sys

import torch

TOKMEM_SRC = os.path.join(os.path.dirname(__file__), "..", "..", "tokmem", "src")
sys.path.insert(0, os.path.abspath(TOKMEM_SRC))

from screenspot_data import PROCEDURE_TOKENS, MAX_PIXELS_NATIVE
from screenspot_eval import load_screenspot, run_inference
from screenspot_split import make_kfold_splits


MODEL_NAME     = "/gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b"
SCREENSPOT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "screenspot")
KFOLD_DIR      = os.path.join(os.path.dirname(__file__), "..", "outputs", "kfold")
MIN_PIXELS     = 28 * 28
MAX_PIXELS     = MAX_PIXELS_NATIVE

OUT_PATH = os.path.join(KFOLD_DIR, "badcase_fold0.jsonl")


def _run_base(device, samples):
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    print("[Base] loading model...")
    processor = AutoProcessor.from_pretrained(
        MODEL_NAME, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS
    )
    backbone = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_NAME, torch_dtype=torch.bfloat16
    ).to(device)
    class Shim:
        def __init__(self, m): self.model = m
        def eval(self): self.model.eval()
    shim = Shim(backbone)
    shim.eval()
    results = []
    for i, s in enumerate(samples):
        if i % 50 == 0:
            print(f"  [Base] {i}/{len(samples)}")
        try:
            r = run_inference(shim, processor, s, device=device,
                              use_mem_token=False, use_native_format=True)
        except Exception as e:
            r = {"output_str": f"<ERROR: {e}>", "grounding_correct": False,
                 "routing_correct": None, "parse_ok": False}
        results.append(r)
    del backbone, shim
    gc.collect(); torch.cuda.empty_cache()
    return results


def _run_lora(device, samples):
    from peft import PeftModel
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    print("[LoRA] loading adapter...")
    adapter_dir = os.path.join(KFOLD_DIR, "lora_fold0", "lora_adapter")
    processor = AutoProcessor.from_pretrained(
        adapter_dir, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS
    )
    backbone = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_NAME, torch_dtype=torch.bfloat16
    ).to(device)
    model = PeftModel.from_pretrained(backbone, adapter_dir)
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = True
    class Shim:
        def __init__(self, m): self.model = m
        def eval(self): self.model.eval()
    shim = Shim(model)
    results = []
    for i, s in enumerate(samples):
        if i % 50 == 0:
            print(f"  [LoRA] {i}/{len(samples)}")
        try:
            r = run_inference(shim, processor, s, device=device,
                              use_mem_token=False, use_native_format=True)
        except Exception as e:
            r = {"output_str": f"<ERROR: {e}>", "grounding_correct": False,
                 "routing_correct": None, "parse_ok": False}
        results.append(r)
    del model, backbone, shim
    gc.collect(); torch.cuda.empty_cache()
    return results


def _run_tokmem(device, samples):
    from model import TokMemGUIModel
    print("[TokMem] loading memory bank...")
    mem_ckpt = os.path.join(KFOLD_DIR, "tokmem_fold0", "tokmem_final.pt")
    tokmem = TokMemGUIModel(
        model_name=MODEL_NAME,
        procedure_tokens=PROCEDURE_TOKENS,
        device=device,
        dtype=torch.bfloat16,
        min_pixels=MIN_PIXELS,
        max_pixels=MAX_PIXELS,
    )
    tokmem.load_memory_bank(mem_ckpt)
    class Shim:
        def __init__(self, m): self.model = m.model
        def eval(self): self.model.eval()
    shim = Shim(tokmem)
    shim.eval()
    results = []
    for i, s in enumerate(samples):
        if i % 50 == 0:
            print(f"  [TokMem] {i}/{len(samples)}")
        try:
            r = run_inference(shim, tokmem.processor, s, device=device,
                              use_mem_token=True, use_native_format=True)
        except Exception as e:
            r = {"output_str": f"<ERROR: {e}>", "grounding_correct": False,
                 "routing_correct": None, "parse_ok": False}
        results.append(r)
    del tokmem, shim
    gc.collect(); torch.cuda.empty_cache()
    return results


# ── Pretty printing ───────────────────────────────────────────────────────

def _short(s, n=200):
    if s is None: return ""
    s = s.replace("\n", "\\n").replace("\t", "\\t")
    return s if len(s) <= n else s[:n] + f"...[{len(s)-n} more]"


def _describe(sample, results_by_method):
    """Produce a human-readable string for a sample across methods."""
    lines = []
    lines.append(f"  subset: {sample['subset_key']}")
    lines.append(f"  instr : {sample['instruction']}")
    lines.append(f"  gt_bbox (0-1): {[round(b,3) for b in sample['bbox']]}")
    for name, r in results_by_method.items():
        hit = "✓" if r["grounding_correct"] else "✗"
        rt  = r.get("routing_correct")
        rt_str = ("r=" + ("✓" if rt else "✗")) if rt is not None else "     "
        lines.append(f"  [{name:<6}] {hit} {rt_str} out: {_short(r['output_str'])}")
    return "\n".join(lines)


def _print_section(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rerun", action="store_true",
                        help="Force re-inference even if JSONL exists")
    args = parser.parse_args()

    # Build fold 0 (same seed as kfold run)
    samples = load_screenspot(SCREENSPOT_DIR)
    folds, _ = make_kfold_splits(samples, n_splits=5, seed=42)
    _, test_samples = folds[0]
    print(f"Fold 0 test set: {len(test_samples)} samples")

    if not args.rerun and os.path.exists(OUT_PATH):
        print(f"Loading cached results from {OUT_PATH}")
        with open(OUT_PATH) as f:
            cached = [json.loads(l) for l in f]
    else:
        # Run three methods sequentially (one at a time to fit in GPU)
        base_rs   = _run_base(args.device, test_samples)
        lora_rs   = _run_lora(args.device, test_samples)
        tokmem_rs = _run_tokmem(args.device, test_samples)

        def _pybool(v):
            if v is None: return None
            return bool(v)

        cached = []
        for i, s in enumerate(test_samples):
            rec = {
                "idx":         i,
                "subset_key":  s["subset_key"],
                "instruction": s["instruction"],
                "bbox":        [float(x) for x in s["bbox"]],
                "gt_token":    s.get("gt_token"),
                "base":        {"output": base_rs[i]["output_str"],
                                "grounding_ok": _pybool(base_rs[i]["grounding_correct"]),
                                "parse_ok":     _pybool(base_rs[i]["parse_ok"])},
                "lora":        {"output": lora_rs[i]["output_str"],
                                "grounding_ok": _pybool(lora_rs[i]["grounding_correct"]),
                                "parse_ok":     _pybool(lora_rs[i]["parse_ok"])},
                "tokmem":      {"output": tokmem_rs[i]["output_str"],
                                "grounding_ok": _pybool(tokmem_rs[i]["grounding_correct"]),
                                "routing_ok":   _pybool(tokmem_rs[i]["routing_correct"]),
                                "first_token":  tokmem_rs[i].get("first_token"),
                                "parse_ok":     _pybool(tokmem_rs[i]["parse_ok"])},
            }
            cached.append(rec)
        with open(OUT_PATH, "w") as f:
            for r in cached:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Wrote {len(cached)} records to {OUT_PATH}")

    # ── Reconstruct sample dicts for display ──
    idx_to_sample = {i: s for i, s in enumerate(test_samples)}

    def _pack_results(rec):
        return {
            "Base":   {"output_str": rec["base"]["output"],
                       "grounding_correct": rec["base"]["grounding_ok"],
                       "parse_ok": rec["base"]["parse_ok"],
                       "routing_correct": None},
            "LoRA":   {"output_str": rec["lora"]["output"],
                       "grounding_correct": rec["lora"]["grounding_ok"],
                       "parse_ok": rec["lora"]["parse_ok"],
                       "routing_correct": None},
            "TokMem": {"output_str": rec["tokmem"]["output"],
                       "grounding_correct": rec["tokmem"]["grounding_ok"],
                       "parse_ok": rec["tokmem"]["parse_ok"],
                       "routing_correct": rec["tokmem"]["routing_ok"]},
        }

    # ── View 1: 10 random TokMem-wrong samples ──
    _print_section("(1) 10 random samples where TokMem is WRONG")
    tokmem_wrong = [r for r in cached if not r["tokmem"]["grounding_ok"]]
    rng = random.Random(42)
    picks = rng.sample(tokmem_wrong, min(10, len(tokmem_wrong)))
    for rec in picks:
        s = idx_to_sample[rec["idx"]]
        print(_describe(s, _pack_results(rec))); print()

    # ── View 2: 5 samples TokMem wrong BUT Base correct ──
    _print_section("(2) 5 samples TokMem wrong but Base correct (side-by-side)")
    cand = [r for r in cached
            if not r["tokmem"]["grounding_ok"] and r["base"]["grounding_ok"]]
    picks = rng.sample(cand, min(5, len(cand)))
    for rec in picks:
        s = idx_to_sample[rec["idx"]]
        print(_describe(s, _pack_results(rec))); print()

    # ── View 3: TokMem route-correct BUT grounding-wrong ──
    _print_section("(3) TokMem route-correct but grounding-wrong")
    cand = [r for r in cached
            if r["tokmem"]["routing_ok"] and not r["tokmem"]["grounding_ok"]]
    print(f"  total: {len(cand)} samples")
    picks = rng.sample(cand, min(8, len(cand)))
    for rec in picks:
        s = idx_to_sample[rec["idx"]]
        print(_describe(s, _pack_results(rec))); print()

    # ── View 4: mobile_text hits vs web_text misses for TokMem ──
    _print_section("(4) Contrast: mobile_text HIT vs web_text MISS for TokMem")
    mt_hit = [r for r in cached
              if r["subset_key"] == "mobile_text" and r["tokmem"]["grounding_ok"]]
    wt_miss = [r for r in cached
               if r["subset_key"] == "web_text" and not r["tokmem"]["grounding_ok"]]
    print(f"  mobile_text hits: {len(mt_hit)} | web_text misses: {len(wt_miss)}")
    print("\n--- mobile_text HIT ---")
    for rec in rng.sample(mt_hit, min(3, len(mt_hit))):
        s = idx_to_sample[rec["idx"]]
        print(_describe(s, _pack_results(rec))); print()
    print("--- web_text MISS ---")
    for rec in rng.sample(wt_miss, min(3, len(wt_miss))):
        s = idx_to_sample[rec["idx"]]
        print(_describe(s, _pack_results(rec))); print()

    # ── Summary stats ──
    _print_section("Summary")
    n = len(cached)
    for m in ["base", "lora", "tokmem"]:
        g = sum(1 for r in cached if r[m]["grounding_ok"])
        p = sum(1 for r in cached if r[m]["parse_ok"])
        print(f"  {m:<7} grounding={g}/{n}={g/n*100:.1f}%   parse_ok={p}/{n}={p/n*100:.1f}%")

    tm = [r for r in cached]
    parse_fail_tm = sum(1 for r in tm if not r["tokmem"]["parse_ok"])
    nl_fail_tm    = sum(1 for r in tm
                        if not r["tokmem"]["parse_ok"]
                        and "bbox_2d" not in r["tokmem"]["output"])
    print(f"\n  TokMem parse failures: {parse_fail_tm}")
    print(f"  TokMem outputs without 'bbox_2d' substring: {nl_fail_tm}")


if __name__ == "__main__":
    main()
