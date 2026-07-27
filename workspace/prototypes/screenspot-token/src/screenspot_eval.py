"""
ScreenSpot evaluation for TokMem grounding experiment.

Metrics:
  1. Grounding Accuracy  — predicted point falls inside ground-truth bbox
  2. Routing Accuracy    — first generated token is the correct MEM token
                           (TokMem only; meaningless for Base/LoRA)

Reports results per subset (web_text/icon, mobile_text/icon, desktop_text/icon)
plus overall.
"""

import re
import sys
import os
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import torch
import pandas as pd
from PIL import Image

from screenspot_data import (SCREENSPOT_PLATFORM_MAP, PROCEDURE_TOKENS,
                             SYSTEM_PROMPT, USER_TEMPLATE, NATIVE_GROUNDING_TEMPLATE)

# ── ScreenSpot loading ─────────────────────────────────────────────────────

def load_screenspot(parquet_dir: str) -> List[Dict]:
    """Load ScreenSpot test samples from parquet files."""
    import glob
    files = sorted(glob.glob(os.path.join(parquet_dir, "*.parquet")))
    if not files:
        raise FileNotFoundError(f"No parquet files found in {parquet_dir}")

    dfs = [pd.read_parquet(f) for f in files]
    df  = pd.concat(dfs, ignore_index=True)
    print(f"Loaded {len(df)} ScreenSpot samples from {len(files)} files")

    samples = []
    for _, row in df.iterrows():
        src = row["data_source"]
        platform = SCREENSPOT_PLATFORM_MAP.get(src)
        if platform is None:
            print(f"  Warning: unknown data_source '{src}', skipping")
            continue

        element_type = row["data_type"]  # "text" or "icon"
        gt_token     = f"<MEM_{platform}_{element_type}>"
        subset_key   = f"{platform}_{element_type}"

        # bbox is stored as list [left, top, right, bottom] in 0-1
        bbox = row["bbox"]

        samples.append({
            "image":        row["image"],          # PIL Image or bytes
            "instruction":  row["instruction"],
            "bbox":         bbox,
            "data_source":  src,
            "platform":     platform,
            "element_type": element_type,
            "gt_token":     gt_token,
            "subset_key":   subset_key,
        })

    return samples


# ── Coordinate parsing ─────────────────────────────────────────────────────

_BBOX4_RE  = re.compile(r"(\d+\.?\d*)\s*,\s*(\d+\.?\d*)\s*,\s*(\d+\.?\d*)\s*,\s*(\d+\.?\d*)")
_COORD_RE  = re.compile(r"\(?\s*(\d+\.?\d*)\s*,\s*(\d+\.?\d*)\s*\)?")


def parse_point(text: str) -> Optional[Tuple[float, float]]:
    """Extract a center (x, y) from TokMem/LoRA output (0-1000 scale).

    Handles:
      - 4-number bbox format x1,y1,x2,y2 → takes center
      - 2-number point format (x, y)
      - Both 0-1 range and 0-1000 range output.
    """
    # Try 4-number bbox first
    m4 = _BBOX4_RE.search(text)
    if m4:
        x1, y1, x2, y2 = (float(m4.group(i)) for i in range(1, 5))
        x, y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    else:
        m = _COORD_RE.search(text)
        if not m:
            return None
        x, y = float(m.group(1)), float(m.group(2))

    # Normalise to 0-1 if in 0-1000 range
    if x > 1.0 or y > 1.0:
        x /= 1000.0
        y /= 1000.0
    return x, y


def parse_native_point(text: str, proc_w: int, proc_h: int) -> Optional[Tuple[float, float]]:
    """Extract a center (x, y) from Qwen2.5-VL native grounding output.

    The model outputs pixel coordinates in the processed image space.
    We normalise by (proc_w, proc_h) to get 0-1 coordinates.

    Handles:
      - JSON format: [{"bbox_2d": [x1,y1,x2,y2], ...}]
      - Plain bbox:  x1,y1,x2,y2
      - Plain point: x,y
    """
    import json

    # Try JSON {"bbox_2d": [...]} format
    try:
        # strip markdown code fences if present
        clean = re.sub(r"```[a-z]*\n?", "", text).strip()
        data = json.loads(clean)
        if isinstance(data, list):
            data = data[0]
        bbox = data.get("bbox_2d") or data.get("bbox")
        if bbox and len(bbox) == 4:
            cx = (bbox[0] + bbox[2]) / 2.0 / proc_w
            cy = (bbox[1] + bbox[3]) / 2.0 / proc_h
            return cx, cy
    except Exception:
        pass

    # Try plain 4-number bbox
    m4 = _BBOX4_RE.search(text)
    if m4:
        x1, y1, x2, y2 = (float(m4.group(i)) for i in range(1, 5))
        return (x1 + x2) / 2.0 / proc_w, (y1 + y2) / 2.0 / proc_h

    # Try plain point
    m = _COORD_RE.search(text)
    if m:
        return float(m.group(1)) / proc_w, float(m.group(2)) / proc_h

    return None



def point_in_bbox(x: float, y: float, bbox: List[float]) -> bool:
    left, top, right, bottom = bbox
    return left <= x <= right and top <= y <= bottom


# ── Model inference ────────────────────────────────────────────────────────

def run_inference(
    model,
    processor,
    sample: Dict,
    device: str = "cuda",
    max_new_tokens: int = 64,
    use_mem_token: bool = True,
    use_native_format: bool = False,
) -> Dict:
    """Run model inference on one ScreenSpot sample.

    Args:
        use_mem_token:      If True (TokMem), expect MEM token prefix in output.
        use_native_format:  If True (Base), use Qwen's native grounding prompt
                            (triggers bbox_2d JSON output in pixel space, normalised
                            by processed image dims from image_grid_thw).
                            If False (LoRA/TokMem), use custom 0-1000 prompt.
    """
    import io
    tokenizer = processor.tokenizer

    # Decode image
    raw = sample["image"]
    if isinstance(raw, dict):
        image = Image.open(io.BytesIO(raw["bytes"])).convert("RGB")
    elif isinstance(raw, bytes):
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    elif hasattr(raw, "convert"):
        image = raw.convert("RGB")
    else:
        image = raw

    # Build prompt
    if use_native_format:
        # Qwen2.5-VL native grounding: no system prompt, no format forcing
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text",  "text": NATIVE_GROUNDING_TEMPLATE.format(
                        instruction=sample["instruction"])},
                ],
            },
        ]
    else:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text",  "text": USER_TEMPLATE.format(
                        instruction=sample["instruction"])},
                ],
            },
        ]

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    inputs = processor(
        text=[text],
        images=[image],
        return_tensors="pt",
        padding=True,
    )
    inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v
              for k, v in inputs.items()}

    with torch.no_grad():
        output_ids = model.model.generate(
            **{k: v for k, v in inputs.items() if k != "labels"},
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
        )

    input_len  = inputs["input_ids"].shape[1]
    new_ids    = output_ids[0][input_len:]
    output_str = tokenizer.decode(new_ids, skip_special_tokens=False)

    # Routing: check if first new token is a MEM token (TokMem only)
    first_token_id  = new_ids[0].item() if len(new_ids) > 0 else None
    first_token_str = (tokenizer.decode([first_token_id], skip_special_tokens=False)
                       if first_token_id is not None else "")
    routing_correct = (first_token_str.strip() == sample["gt_token"])

    # Grounding: parse coordinate
    if use_native_format:
        # Normalise by processed image dimensions from image_grid_thw
        thw = inputs.get("image_grid_thw")
        if thw is not None:
            # image_grid_thw is in ViT patch units (14×14 pixels each, before 2×2 merge).
            # The model outputs coordinates in this pixel space.
            proc_h = int(thw[0, 1].item()) * 14
            proc_w = int(thw[0, 2].item()) * 14
        else:
            proc_h = proc_w = 1000  # fallback
        # Strip any mem_token prefix before JSON parsing (TokMem outputs mem_token first)
        coord_text = output_str
        for tok in PROCEDURE_TOKENS:
            coord_text = coord_text.replace(tok, "")
        point = parse_native_point(coord_text, proc_w, proc_h)
    else:
        coord_text = output_str
        for tok in PROCEDURE_TOKENS:
            coord_text = coord_text.replace(tok, "")
        point = parse_point(coord_text)

    if point is not None:
        x, y = point
        grounding_correct = point_in_bbox(x, y, sample["bbox"])
    else:
        grounding_correct = False

    return {
        "output_str":        output_str,
        "routing_correct":   routing_correct if use_mem_token else None,
        "grounding_correct": grounding_correct,
        "parse_ok":          point is not None,
        "subset_key":        sample["subset_key"],
        "gt_token":          sample["gt_token"],
        "first_token":       first_token_str,
    }


# ── Evaluation loop ────────────────────────────────────────────────────────

def evaluate(
    model,
    processor,
    samples: List[Dict],
    device: str = "cuda",
    method_name: str = "TokMem",
    use_mem_token: bool = True,
    use_native_format: bool = False,
    verbose: bool = False,
) -> Dict:
    """Evaluate model on all ScreenSpot samples, return per-subset metrics."""
    model.eval()

    results_by_subset = defaultdict(list)

    for i, sample in enumerate(samples):
        if i % 100 == 0:
            print(f"  [{method_name}] {i}/{len(samples)}", end="\r")

        try:
            res = run_inference(
                model, processor, sample,
                device=device,
                use_mem_token=use_mem_token,
                use_native_format=use_native_format,
            )
        except Exception as e:
            res = {
                "output_str": "",
                "routing_correct": None if not use_mem_token else False,
                "grounding_correct": False,
                "parse_ok": False,
                "subset_key": sample["subset_key"],
                "gt_token": sample["gt_token"],
                "first_token": "",
            }
            if verbose:
                print(f"\n  Error on sample {i}: {e}")

        results_by_subset[sample["subset_key"]].append(res)

    print(f"  [{method_name}] {len(samples)}/{len(samples)} done     ")

    # Aggregate
    SUBSETS  = ["web_text", "web_icon", "mobile_text", "mobile_icon", "desktop_text", "desktop_icon"]
    TRAINED  = {"web_text", "web_icon", "mobile_text", "mobile_icon"}
    metrics = {}
    all_grounding, all_routing = [], []
    # Conditional analysis: only accumulated for trained subsets (no desktop contamination)
    cond_route_ok_g,   cond_route_ok_n   = [], 0
    cond_route_bad_g,  cond_route_bad_n  = [], 0

    for subset in SUBSETS:
        rs = results_by_subset.get(subset, [])
        n  = len(rs)
        if n == 0:
            metrics[subset] = {"n": 0, "grounding_acc": None, "routing_acc": None,
                               "grounding_if_route_ok": None, "grounding_if_route_bad": None}
            continue

        g_correct = sum(r["grounding_correct"] for r in rs)
        r_correct = [r for r in rs if r["routing_correct"] is not None and r["routing_correct"]]
        r_wrong   = [r for r in rs if r["routing_correct"] is not None and not r["routing_correct"]]
        p_ok      = sum(r["parse_ok"] for r in rs)

        # Conditional grounding accuracy
        g_if_route_ok  = (sum(r["grounding_correct"] for r in r_correct) / len(r_correct)
                          if r_correct else None)
        g_if_route_bad = (sum(r["grounding_correct"] for r in r_wrong) / len(r_wrong)
                          if r_wrong else None)

        metrics[subset] = {
            "n":                     n,
            "grounding_acc":         g_correct / n,
            "routing_acc":           len(r_correct) / n if use_mem_token else None,
            "parse_rate":            p_ok / n,
            "grounding_if_route_ok": g_if_route_ok,
            "grounding_if_route_bad":g_if_route_bad,
            "n_route_ok":            len(r_correct),
            "n_route_bad":           len(r_wrong),
        }
        all_grounding.extend([r["grounding_correct"] for r in rs])
        all_routing.extend(
            [r["routing_correct"] for r in rs if r["routing_correct"] is not None]
        )
        if subset in TRAINED:  # exclude desktop from conditional analysis
            cond_route_ok_g.extend([r["grounding_correct"] for r in r_correct])
            cond_route_ok_n += len(r_correct)
            cond_route_bad_g.extend([r["grounding_correct"] for r in r_wrong])
            cond_route_bad_n += len(r_wrong)

    # overall = trained subsets only (web + mobile).
    # Desktop samples are excluded from overall so they don't
    # artificially deflate TokMem routing_acc / conditional metrics.
    TRAINED = ["web_text", "web_icon", "mobile_text", "mobile_icon"]
    trained_grounding = [r["grounding_correct"]
                         for s in TRAINED
                         for r in results_by_subset.get(s, [])]
    trained_routing   = [r["routing_correct"]
                         for s in TRAINED
                         for r in results_by_subset.get(s, [])
                         if r["routing_correct"] is not None]

    n_trained = len(trained_grounding)
    metrics["overall"] = {
        "n":                     n_trained,
        "grounding_acc":         sum(trained_grounding) / n_trained if n_trained else 0.0,
        "routing_acc":           sum(trained_routing) / len(trained_routing) if trained_routing else None,
        "grounding_if_route_ok": sum(cond_route_ok_g)  / cond_route_ok_n  if cond_route_ok_n  else None,
        "grounding_if_route_bad":sum(cond_route_bad_g) / cond_route_bad_n if cond_route_bad_n else None,
        "n_route_ok":            cond_route_ok_n,
        "n_route_bad":           cond_route_bad_n,
    }
    # Also expose desktop-only overall for completeness (Base/LoRA comparison)
    desktop_grounding = [r["grounding_correct"]
                         for s in ["desktop_text", "desktop_icon"]
                         for r in results_by_subset.get(s, [])]
    n_desktop = len(desktop_grounding)
    metrics["overall_desktop"] = {
        "n":            n_desktop,
        "grounding_acc": sum(desktop_grounding) / n_desktop if n_desktop else None,
        "routing_acc":  None,
    }

    return metrics


# ── Result printing ────────────────────────────────────────────────────────

def print_results_table(all_metrics: Dict[str, Dict], desktop_no_train: bool = True):
    """Print comparison table + TokMem conditional grounding analysis."""
    methods = list(all_metrics.keys())
    TRAINED_SUBSETS = ["web_text", "web_icon", "mobile_text", "mobile_icon"]
    ALL_SUBSETS     = TRAINED_SUBSETS + ["desktop_text", "desktop_icon"]

    # ── Main grounding accuracy table ────────────────────────────────────
    print("\n" + "=" * 72)
    print("ScreenSpot Grounding Accuracy")
    print("=" * 72)
    header = f"{'Subset':<22}"
    for m in methods:
        header += f"  {m:>14}"
    print(header)
    print("-" * 72)

    for subset in ALL_SUBSETS + ["overall"]:
        if subset == "overall":
            print("-" * 72)
        suffix = ""
        if desktop_no_train and "desktop" in subset:
            suffix = " *"
        row = f"{subset + suffix:<22}"
        for m in methods:
            info = all_metrics[m].get(subset, {})
            acc  = info.get("grounding_acc")
            n    = info.get("n", 0)
            if acc is None or n == 0:
                row += f"  {'excluded':>14}" if "desktop" in subset else f"  {'N/A':>14}"
            else:
                row += f"  {acc*100:>11.1f}% "
        print(row)

    print("=" * 72)

    # ── Routing accuracy (TokMem) ────────────────────────────────────────
    for m in methods:
        r = all_metrics[m].get("overall", {}).get("routing_acc")
        if r is not None:
            n_ok  = all_metrics[m]["overall"].get("n_route_ok", 0)
            n_bad = all_metrics[m]["overall"].get("n_route_bad", 0)
            n_trained = sum(
                all_metrics[m].get(s, {}).get("n", 0) for s in TRAINED_SUBSETS
            )
            print(f"\n{m} Routing Accuracy: {r*100:.1f}%  "
                  f"(random baseline: {100/len(PROCEDURE_TOKENS):.1f}%,  "
                  f"correct={n_ok}, wrong={n_bad}, total={n_trained})")

    # ── TokMem conditional grounding analysis ────────────────────────────
    tokmem_metrics = all_metrics.get("TokMem")
    if tokmem_metrics:
        print("\n" + "─" * 72)
        print("TokMem Conditional Grounding  (routing correct vs wrong)")
        print("─" * 72)
        header2 = f"{'Subset':<22}  {'Route OK':>14}  {'Route Wrong':>14}  {'Δ (gain)':>10}"
        print(header2)
        print("─" * 72)

        for subset in TRAINED_SUBSETS + ["overall"]:
            if subset == "overall":
                print("─" * 72)
            info = tokmem_metrics.get(subset, {})
            g_ok  = info.get("grounding_if_route_ok")
            g_bad = info.get("grounding_if_route_bad")
            n_ok  = info.get("n_route_ok", 0)
            n_bad = info.get("n_route_bad", 0)

            ok_str  = f"{g_ok*100:.1f}% (n={n_ok})"   if g_ok  is not None else "N/A"
            bad_str = f"{g_bad*100:.1f}% (n={n_bad})"  if g_bad is not None else "N/A"
            if g_ok is not None and g_bad is not None:
                delta = (g_ok - g_bad) * 100
                delta_str = f"{delta:+.1f} pp"
                # Interpretation hint
                if delta >= 15:
                    hint = "✓ token encodes procedure"
                elif delta >= 5:
                    hint = "~ marginal gain"
                else:
                    hint = "✗ routing not helping"
            else:
                delta_str = "N/A"
                hint = ""

            print(f"{subset:<22}  {ok_str:>14}  {bad_str:>14}  {delta_str:>10}  {hint}")

        print("─" * 72)
        print("Δ ≥ +15pp → token encodes useful visual procedure")
        print("Δ  < +5pp → token is a label only; increase capacity or training data")

    if desktop_no_train:
        print("\n* desktop subsets excluded: no SeeClick training data")
    print()
