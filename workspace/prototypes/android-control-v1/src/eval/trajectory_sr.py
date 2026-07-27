"""
Phase B trajectory-level success rate aggregation.

Reconstructs step-level correctness by re-running the same matching logic as
ac_eval.py's Full-LL criterion, then aggregates per-episode (episode_id is
parsed from image_id, e.g. "episode_140_screenshot_0" → 140).

A trajectory is "successful" iff ALL of its steps are correct under the
Full-LL criterion. Reports:
  * Trajectory count per subsplit
  * Trajectory SR overall and per subsplit
  * Average steps per trajectory
"""

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path


EVAL_ROOT = Path(
    "/gfs/space/private/xb/gui-agent/OS-Genesis/evaluation"
)
GT_FILE   = EVAL_ROOT / "eval_json_files" / "android_control_test_data.jsonl"
SUB_FILE  = EVAL_ROOT / "eval_json_files" / "android_control_test_subsplits.json"

TOL_FRAC = 0.14     # radius = 14% of diagonal (matches ac_eval.py)
SCREEN_DIAG = math.sqrt((1080 * TOL_FRAC) ** 2 + (2400 * TOL_FRAC) ** 2)


def extract_json(s):
    m = re.search(r"\{.*?\}", s)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    return None


def parse_pred_action(pred):
    """Mirror ac_eval.py's parsing logic. Always returns a dict or None."""
    obj = None
    if "action: " in pred:
        parts = pred.split("action: ")
        if len(parts) == 2:
            try:
                obj = json.loads(parts[1])
            except json.JSONDecodeError:
                obj = None
    if obj is None:
        obj = extract_json(pred)
    if not isinstance(obj, dict):
        return None
    return obj


def calculate_f1(a, b):
    ta = set(a.lower().split())
    tb = set(b.lower().split())
    if not ta or not tb: return 0.0
    inter = ta & tb
    p = len(inter) / len(ta)
    r = len(inter) / len(tb)
    return 2 * p * r / (p + r) if (p + r) else 0.0


def step_correct(pred_action, gt_action, prompt_text):
    """Same criterion as ac_eval.py 'full_LL' (step passes if action matches)."""
    if pred_action is None or gt_action is None:
        return False
    pa = pred_action.get("action_type")
    ga = gt_action.get("action_type")
    if pa != ga and not (ga == "type" and pa == "input_text"):
        return False

    if ga in ("click", "long_press"):
        try:
            px, py = int(pred_action["x"]), int(pred_action["y"])
        except Exception:
            return False
        gx, gy = int(gt_action["x"]), int(gt_action["y"])
        return math.sqrt((px - gx) ** 2 + (py - gy) ** 2) <= SCREEN_DIAG

    if ga == "type" and pa in ("input_text", "type"):
        if gt_action.get("text") == pred_action.get("text"):
            return True
        return calculate_f1(pred_action.get("text", ""),
                            gt_action.get("text", "")) > 0.5

    if ga == "scroll":
        if "Scroll up" in prompt_text and pred_action.get("direction") == "up":
            return True
        if "Scroll down" in prompt_text and pred_action.get("direction") == "down":
            return True
        return pred_action == gt_action

    return pred_action == gt_action


def episode_id_of(image_id):
    # image_id looks like "android_control/screenshots/episode_140_screenshot_0"
    tail = image_id.split("/")[-1]
    m = re.match(r"episode_(\d+)_screenshot_\d+", tail)
    if m:
        return int(m.group(1))
    return -1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pred", required=True, help="stripped predictions.jsonl")
    p.add_argument("--out", default=None, help="json summary output")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    # Load GT (ac_eval's actual ground-truth source)
    gt = []
    with open(GT_FILE) as f:
        for line in f:
            gt.append(json.loads(line))

    pred_list = []
    with open(args.pred) as f:
        for line in f:
            pred_list.append(json.loads(line))
    if len(pred_list) != len(gt):
        print(f"WARN: pred has {len(pred_list)} rows, gt has {len(gt)}")

    with open(SUB_FILE) as f:
        subs = json.load(f)

    def subsplit(eid):
        for name, ids in subs.items():
            if eid in ids:
                return name
        return "unknown"

    # Evaluate per-step correctness.
    step_records = []
    for pred, g in zip(pred_list, gt):
        image_id = pred["image_id"]
        eid = episode_id_of(image_id)
        gt_text = g["conversations"][1]["value"]   # "actions:\n{...}"
        try:
            gt_action = json.loads(gt_text.split("actions:\n")[1])
        except Exception:
            gt_action = None
        pred_action = parse_pred_action(pred.get("pred", ""))
        ok = step_correct(pred_action, gt_action, pred.get("prompt", ""))
        step_records.append({
            "episode_id": eid,
            "subsplit": subsplit(eid),
            "correct": ok,
        })

    # Aggregate by episode.
    episodes = defaultdict(list)    # eid → [correct, correct, ...]
    ep_sub = {}
    for r in step_records:
        episodes[r["episode_id"]].append(r["correct"])
        ep_sub[r["episode_id"]] = r["subsplit"]

    per_sub_total = defaultdict(int)
    per_sub_ok    = defaultdict(int)
    total_ep = 0
    ok_ep = 0
    step_lens = []
    for eid, flags in episodes.items():
        sub = ep_sub[eid]
        total_ep += 1
        per_sub_total[sub] += 1
        step_lens.append(len(flags))
        if all(flags):
            ok_ep += 1
            per_sub_ok[sub] += 1

    def pct(a, b):
        return 100.0 * a / b if b else 0.0

    summary = {
        "pred_file": str(Path(args.pred).resolve()),
        "step_count_total": len(step_records),
        "episode_count_total": total_ep,
        "avg_steps_per_episode": sum(step_lens) / max(1, len(step_lens)),
        "trajectory_SR_overall_pct": pct(ok_ep, total_ep),
        "per_subsplit": {
            sub: {
                "num_episodes": per_sub_total[sub],
                "num_success":  per_sub_ok[sub],
                "trajectory_SR_pct": pct(per_sub_ok[sub], per_sub_total[sub]),
            } for sub in per_sub_total
        },
    }

    print(f"Trajectory SR — {args.pred}")
    print(f"  total episodes:        {total_ep}")
    print(f"  avg steps/episode:     {summary['avg_steps_per_episode']:.2f}")
    print(f"  overall trajectory SR: {summary['trajectory_SR_overall_pct']:.2f}%")
    for sub, v in summary["per_subsplit"].items():
        print(f"  {sub:<20} "
              f"{v['num_success']}/{v['num_episodes']} = {v['trajectory_SR_pct']:.2f}%")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as fout:
            json.dump(summary, fout, indent=2)
        print(f"Saved summary: {out_path}")


if __name__ == "__main__":
    main()
