"""Step 1: build Set-of-Marks (textual SoM) data for the bank-12 element-selection experiment.

Converts the existing coordinate-based bank-12 train data and the AC eval `*_processing`
files into a SoM variant where:
  * the human prompt's raw accessibility-tree dict  ->  an enumerated candidate list
        Candidate elements:
        [0] Home (540,1232)
        [1] More options (1027,209)
        ...
  * the gpt action's coordinates                    ->  an element_id index
        {"action_type":"click","x":1027,"y":209}    ->  {"action_type":"click","element_id":1}

bank-12 procedural tokens (<ACT_x><ROLE_y>) and the Low-level thought are kept verbatim.
Only click / long_press carry an element_id; scroll / open_app / type(input_text) / wait /
navigate_back are unchanged (the ACT token already selects the family, no target element).

gold element resolution:
  1. train: tokmem_label.target_text exact/normalized match against a candidate name;
     fallback to nearest-center of the gold (x,y).
  2. eval:  nearest-center of the gold (x,y)  (AC gold click coord == an element center, <=1px).

Truncation: candidates kept in tree (reading) order, capped at --cap (default 100). If the gold
element would be dropped by the cap, it is force-kept (swapped into the last kept slot) so the
recall ceiling is preserved; ids are assigned AFTER truncation.

Usage:
  python build_som_data.py --src train  --sanity        # print 10 examples + stats, no write
  python build_som_data.py --src train  --out experiments/som/train_ac_som.jsonl
  python build_som_data.py --src ac_low  --out experiments/som/ac_low_som.jsonl
  python build_som_data.py --src ac_high --out experiments/som/ac_high_som.jsonl
"""
from __future__ import annotations
import argparse, json, re, statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "train":   ROOT / "bank12_checkpoint/train_ac_bank12.jsonl",
    "ac_low":  ROOT / "OS-Genesis/evaluation/eval_json_files/ac_low_processing.jsonl",
    "ac_high": ROOT / "OS-Genesis/evaluation/eval_json_files/ac_high_processing.jsonl",
}
ELEMENT_ACTIONS = {"click", "long_press"}            # only these get an element_id
TREE_RE = re.compile(r"Accessibility tree:\s*(\{.*?\})\s*\n\nPlease", re.S)
TREE_RE2 = re.compile(r"Accessibility tree:\s*(\{.*\})", re.S)
XY_RE = re.compile(r'"x"\s*:\s*(-?[\d.]+)\s*,\s*"y"\s*:\s*(-?[\d.]+)')
ATYPE_RE = re.compile(r'"action_type"\s*:\s*"([^"]+)"')


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip().lower()


def parse_tree(human: str):
    """Return (ordered list of (name, (cx,cy)), raw_dict_str) or (None, None)."""
    m = TREE_RE.search(human) or TREE_RE2.search(human)
    if not m:
        return None, None
    try:
        d = json.loads(m.group(1))
    except Exception:
        return None, None
    items = []
    for name, c in d.items():
        nums = re.findall(r"-?[\d.]+", c if isinstance(c, str) else json.dumps(c))
        if len(nums) >= 2:
            items.append((name, (float(nums[0]), float(nums[1]))))
    return items, m.group(0)


def nearest_id(items, xy):
    bx, by = xy
    best, bi = 1e18, None
    for i, (_, (cx, cy)) in enumerate(items):
        d = (cx - bx) ** 2 + (cy - by) ** 2
        if d < best:
            best, bi = d, i
    return bi, (best ** 0.5 if bi is not None else None)


def resolve_gold(items, xy, target_text):
    """(gold_id, how, dist_px). how in {text, nearest, none}."""
    if target_text:
        nt = _norm(target_text)
        for i, (name, _) in enumerate(items):
            if _norm(name) == nt:
                return i, "text", 0.0
    if xy is not None:
        bi, dist = nearest_id(items, xy)
        return bi, "nearest", dist
    return None, "none", None


def truncate(items, gold_id, cap):
    """Keep tree order, cap length, force-keep gold. Return (new_items, new_gold_id)."""
    if len(items) <= cap:
        return items, gold_id
    kept = items[:cap]
    if gold_id is not None and gold_id >= cap:
        kept = items[: cap - 1] + [items[gold_id]]
        return kept, cap - 1
    return kept, gold_id


def render_candidates(items):
    lines = ["Candidate elements:"]
    for i, (name, (cx, cy)) in enumerate(items):
        lines.append(f"[{i}] {name} ({cx:.0f},{cy:.0f})")
    return "\n".join(lines)


GUIDANCE_TEXT = (
    "The candidate element list is ONLY for choosing the element_id of a click or long_press. "
    "For scroll, navigate_back, open_app, input_text, or wait, decide the action from the "
    "instruction and screenshot and output it directly — do NOT pick an element or default to click.\n"
)
GUIDANCE = False


def rewrite_human(human: str, raw_tree_block: str, candidates_str: str) -> str:
    # replace "Accessibility tree: {..}" up to (but keeping) the trailing "\n\nPlease ..."
    guide = GUIDANCE_TEXT if GUIDANCE else ""
    repl = guide + "Accessibility tree (select by element_id):\n" + candidates_str + "\n\nPlease"
    return human.replace(raw_tree_block, repl, 1)


def rewrite_gpt(gpt: str, atype: str, gold_id) -> str | None:
    """Swap the coordinate action for an element_id action. Return None if it can't be done."""
    if atype not in ELEMENT_ACTIONS:
        return gpt  # unchanged (no element target)
    if gold_id is None:
        return None  # element action but no resolvable gold -> drop record
    def sub(m):
        return f'"element_id":{gold_id}'
    new = XY_RE.sub(sub, gpt, count=1)
    if new == gpt:  # no x,y found to replace
        return None
    return new


def native_gold_map():
    """image -> native-pixel gold (x,y) taken from ac_low (whose coords match the a11y tree).

    ac_high gold coords are normalized to a 0-999 grid, so they don't align with the tree;
    but ac_high/ac_low are the same episodes/steps/screenshots with the same target element,
    so we reuse ac_low's native gold coordinate keyed by image.
    """
    m = {}
    for line in open(SOURCES["ac_low"]):
        r = json.loads(line)
        g = r["conversations"][1]["value"]
        xy = XY_RE.search(g)
        if xy:
            m[r.get("image")] = (float(xy.group(1)), float(xy.group(2)))
    return m


def build(src_key, cap, sanity, out_path):
    path = SOURCES[src_key]
    gold_override = native_gold_map() if src_key == "ac_high" else None
    cand_counts, gold_dists, hows = [], [], {"text": 0, "nearest": 0, "none": 0}
    n_total = n_written = n_empty_tree = n_elem = n_dropped = 0
    shown = 0
    fout = open(out_path, "w") if out_path else None
    for line in open(path):
        r = json.loads(line)
        n_total += 1
        human = r["conversations"][0]["value"]
        gpt = r["conversations"][1]["value"]
        atype_m = ATYPE_RE.search(gpt)
        atype = atype_m.group(1) if atype_m else "?"
        xy_m = XY_RE.search(gpt)
        xy = (float(xy_m.group(1)), float(xy_m.group(2))) if xy_m else None
        if gold_override is not None and xy is not None:
            xy = gold_override.get(r.get("image"), xy)  # native-space gold for ac_high
        target_text = (r.get("tokmem_label") or {}).get("target_text") or ""

        items, raw_block = parse_tree(human)
        if not items:
            n_empty_tree += 1
            # element actions on an empty tree can't be converted -> drop; others pass unchanged
            if atype in ELEMENT_ACTIONS:
                n_dropped += 1
                continue
            if fout:
                fout.write(line)
            n_written += 1
            continue

        gold_id, how, dist = (None, "none", None)
        if atype in ELEMENT_ACTIONS:
            n_elem += 1
            gold_id, how, dist = resolve_gold(items, xy, target_text)
            hows[how] += 1
            if dist is not None:
                gold_dists.append(dist)

        items, gold_id = truncate(items, gold_id, cap)
        cand_counts.append(len(items))
        cstr = render_candidates(items)
        new_human = rewrite_human(human, raw_block, cstr)
        new_gpt = rewrite_gpt(gpt, atype, gold_id)
        if new_gpt is None:
            n_dropped += 1
            continue

        if sanity and shown < 10 and atype in ELEMENT_ACTIONS:
            print(f"[{shown}] {atype:10s} how={how:7s} gold_id={gold_id} "
                  f"dist={dist:.1f}px cand={len(items)}")
            print("   gpt:", new_gpt.split("action:")[-1].strip()[:80])
            shown += 1

        if fout:
            out = dict(r)
            out["conversations"] = [
                {"from": "human", "value": new_human},
                {"from": "gpt", "value": new_gpt},
            ]
            # ground-truth sidecar for the unified element-hit / coordinate-fallback scorer
            out["som_meta"] = {
                "atype": atype,
                "gold_id": gold_id,
                "gold_xy": list(xy) if xy is not None else None,
                "gold_dist": round(dist, 1) if dist is not None else None,
                "gold_how": how,
                "n_cand": len(items),
                "cand_centers": [[round(c[0]), round(c[1])] for _, c in items],
            }
            fout.write(json.dumps(out, ensure_ascii=False) + "\n")
        n_written += 1
    if fout:
        fout.close()

    print(f"\n==== build {src_key} (cap={cap}) ====")
    print(f"  总记录 {n_total} | 写出 {n_written} | 丢弃(元素动作无法解析) {n_dropped} | 空树 {n_empty_tree}")
    print(f"  元素动作(click/long_press) {n_elem} | gold来源 {hows}")
    if cand_counts:
        cc = sorted(cand_counts)
        print(f"  候选数 mean={st.mean(cc):.1f} median={st.median(cc)} max={max(cc)} "
              f"p95={cc[int(len(cc)*0.95)]} (cap后)")
    if gold_dists:
        gd = sorted(gold_dists)
        print(f"  gold映射距离 median={st.median(gd):.1f}px p90={gd[int(len(gd)*0.9)]:.1f}px "
              f">5px比例={sum(1 for d in gold_dists if d>5)/len(gold_dists)*100:.1f}%")
    if out_path:
        print(f"  -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", choices=list(SOURCES), required=True)
    ap.add_argument("--cap", type=int, default=100)
    ap.add_argument("--sanity", action="store_true", help="print 10 examples + stats, no write")
    ap.add_argument("--guidance", action="store_true",
                    help="prepend an instruction that the candidate list is only for click/long_press")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()
    global GUIDANCE
    GUIDANCE = args.guidance
    out = None if args.sanity else (args.out or "")
    if out == "":
        raise SystemExit("need --out (or --sanity)")
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
    build(args.src, args.cap, args.sanity, out)


if __name__ == "__main__":
    main()
