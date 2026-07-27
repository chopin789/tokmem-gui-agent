"""Parse downloaded AndroidControl TFRecord shards -> per-episode metadata + first
screenshot, for building a same-distribution mobile retrieval bank.

Runs in the isolated tfparse_env (tensorflow-cpu). Extracts only what the retrieval
bank needs: episode_id, goal (instruction), first screenshot PNG, num_steps, actions,
step_instructions. Filters to the official `train` split.

Outputs:
  data/android_control_raw/train_first_screens/<episode_id>.png
  data/trajectory_db/ac_train.meta.jsonl   (one json per episode)
"""
import os, json, glob, sys
from pathlib import Path

import tensorflow as tf

ROOT = str(Path(__file__).resolve().parents[1])
RAW = os.path.join(ROOT, "data/android_control_raw")
SCREENS = os.path.join(RAW, "train_first_screens")
SPLITS = "/tmp/ac_splits.json"
OUT_META = os.path.join(ROOT, "data/trajectory_db/ac_train.meta.jsonl")


def _bytes_list(ex, key):
    f = ex.features.feature.get(key)
    return list(f.bytes_list.value) if f is not None else []


def _int(ex, key):
    f = ex.features.feature.get(key)
    if f is None:
        return None
    if f.int64_list.value:
        return int(f.int64_list.value[0])
    if f.bytes_list.value:
        return f.bytes_list.value[0].decode("utf-8", "replace")
    return None


def main():
    train_ids = set(json.load(open(SPLITS))["train"])
    os.makedirs(SCREENS, exist_ok=True)
    shards = sorted(glob.glob(os.path.join(RAW, "android_control-*-of-00020")))
    print(f"分片: {len(shards)} 个 | train split: {len(train_ids)} episodes")
    if not shards:
        print("没有分片，退出"); return

    ds = tf.data.TFRecordDataset(shards, compression_type="GZIP")
    # --- 先打印第一条的字段，确认 schema ---
    for raw in ds.take(1):
        ex = tf.train.Example.FromString(raw.numpy())
        print("字段 keys:", list(ex.features.feature.keys()))

    n_total = n_train = n_written = 0
    out = open(OUT_META, "w")
    for raw in ds:
        n_total += 1
        ex = tf.train.Example.FromString(raw.numpy())
        eid = _int(ex, "episode_id")
        if eid not in train_ids:
            continue
        n_train += 1
        goal_b = _bytes_list(ex, "goal")
        goal = goal_b[0].decode("utf-8", "replace") if goal_b else ""
        screens = _bytes_list(ex, "screenshots")
        actions = [a.decode("utf-8", "replace") for a in _bytes_list(ex, "actions")]
        steps_i = [s.decode("utf-8", "replace") for s in _bytes_list(ex, "step_instructions")]
        if not goal or not screens:
            continue
        png_path = os.path.join(SCREENS, f"{eid}.png")
        with open(png_path, "wb") as pf:
            pf.write(screens[0])             # 首屏
        out.write(json.dumps({
            "episode_id": eid,
            "goal": goal,
            "num_steps": len(actions),
            "num_screens": len(screens),
            "actions": actions,
            "step_instructions": steps_i,
            "first_screen": png_path,
        }) + "\n")
        n_written += 1
        if n_written % 500 == 0:
            print(f"  ...已写 {n_written}")
    out.close()
    print(f"\n扫描 {n_total} episode, 命中 train {n_train}, 写出 {n_written}")
    print(f"meta -> {OUT_META}")
    print(f"首屏 -> {SCREENS}")


if __name__ == "__main__":
    main()
