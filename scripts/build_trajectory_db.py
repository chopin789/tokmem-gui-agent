"""Build a retrievable trajectory database from OS-Genesis AC training data.

The AC training jsonl holds *single-step* sharegpt samples
(`{id, image, conversations:[human, gpt]}`); each high-level instruction spans
several steps that appear as multiple prompt variants (task1 = +low-level thought,
task3 = action-only) sharing the same screenshot.

We aggregate by high-level instruction into trajectories:
    { task_description, steps: [ {image, action, order}, ... ], num_steps }
Steps are de-duplicated per screenshot (preferring the task1 variant) and ordered
by the length of the prompt's "Action history" field (proxy for step index, since
the raw data carries no explicit step ordering).

Then a CLIP text index over `task_description` is built via TrajectoryRetriever.

Usage:
    python scripts/build_trajectory_db.py \
        --out experiments/comem/ac_trajectory_db \
        --min-steps 2 --max-steps 15 [--limit N] [--no-index]
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import data_utils as du

HISTORY_RE = re.compile(r"Action history:\s*(.*?)\s*(?:Accessibility tree:|$)", re.S)


def _history_length(prompt: str) -> int:
    """Rough step index proxy: number of prior actions in the Action history block."""
    m = HISTORY_RE.search(prompt or "")
    if not m:
        return 0
    body = m.group(1).strip()
    if not body:
        return 0
    # Count "Round k:" markers, else action_type occurrences, else char length bucket.
    rounds = re.findall(r"Round\s*\d+", body)
    if rounds:
        return len(rounds)
    actions = re.findall(r'"action_type"', body)
    if actions:
        return len(actions)
    return len(body)  # last-resort monotonic proxy


def build_trajectories(
    jsonl_path: Path,
    min_steps: int = 2,
    max_steps: int = 15,
    limit: int | None = None,
) -> List[Dict]:
    # instruction -> {image -> best record}
    by_instr: Dict[str, Dict[str, dict]] = defaultdict(dict)

    n = 0
    for record in du.read_jsonl(jsonl_path):
        sample = du.parse_record(record, image_root="train")
        prompt = sample.prompt
        m = re.search(r"High-level instruction:\s*(.*)", prompt)
        if not m:
            continue
        instr = m.group(1).split("\n")[0].strip()
        if not instr or sample.target is None:
            continue
        image = Path(sample.image).name
        variant = sample.task_variant            # task1_hl | task3_ll
        order = _history_length(prompt)
        entry = {"image": image, "action": sample.target, "order": order, "variant": variant}

        slot = by_instr[instr]
        prev = slot.get(image)
        # Prefer the task1_hl variant (carries low-level thought) for a given screenshot.
        if prev is None or (prev["variant"] != "task1_hl" and variant == "task1_hl"):
            slot[image] = entry

        n += 1
        if limit is not None and n >= limit:
            break

    trajectories: List[Dict] = []
    for instr, steps_by_img in by_instr.items():
        steps = sorted(steps_by_img.values(), key=lambda s: s["order"])
        # re-index order densely
        for k, s in enumerate(steps):
            s["order"] = k
        if not (min_steps <= len(steps) <= max_steps):
            continue
        trajectories.append(
            {
                "task_description": instr,
                "num_steps": len(steps),
                "steps": [{"image": s["image"], "action": s["action"], "order": s["order"]} for s in steps],
            }
        )
    return trajectories


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", type=Path, default=du.BASE_TRAIN_JSONL)
    ap.add_argument("--out", type=str, default=str(du.EXPERIMENTS_DIR / "comem" / "ac_trajectory_db"))
    ap.add_argument("--min-steps", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=15)
    ap.add_argument("--limit", type=int, default=None, help="cap on #records scanned (debug)")
    ap.add_argument("--no-index", action="store_true", help="only write trajectories.json, skip CLIP index")
    args = ap.parse_args()

    out_prefix = Path(args.out)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    print(f"Scanning {args.jsonl} ...")
    trajs = build_trajectories(args.jsonl, args.min_steps, args.max_steps, args.limit)
    print(f"Built {len(trajs)} trajectories "
          f"(min_steps={args.min_steps}, max_steps={args.max_steps}).")
    if trajs:
        lens = [t["num_steps"] for t in trajs]
        print(f"  steps/traj: min={min(lens)} max={max(lens)} mean={sum(lens)/len(lens):.2f}")

    traj_path = f"{out_prefix}.trajectories.json"
    with open(traj_path, "w", encoding="utf-8") as f:
        json.dump(trajs, f, ensure_ascii=False)
    print(f"Wrote {traj_path}")

    if args.no_index:
        print("Skipping CLIP index (--no-index).")
        return

    from retrieval import CLIPTextEncoder, TrajectoryRetriever

    print("Building CLIP text index over task_description ...")
    retriever = TrajectoryRetriever(encoder=CLIPTextEncoder())
    metas = [{"task_description": t["task_description"], "traj_id": i, "num_steps": t["num_steps"]}
             for i, t in enumerate(trajs)]
    retriever.build(metas)
    retriever.save(str(out_prefix))
    print(f"Wrote index ({retriever.backend_name()} backend): {out_prefix}.embeddings.npy / .metas.json")


if __name__ == "__main__":
    main()
