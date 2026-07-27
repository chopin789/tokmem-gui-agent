"""Re-parse the 5 AC TFRecord shards to build FULL trajectories (screenshots + actions
for the first N steps) for the 3396 train episodes already in ac_train.metas.json, then
write ac_train.trajectories.json ALIGNED to that metas order (so traj_id stays valid and
the existing text FAISS index needs no rebuild).

Runs in tfparse_env. Saves per-step screenshots to data/android_control_raw/train_traj_screens/
<eid>_<i>.png and stores ABSOLUTE paths in steps["image"] (so build_trajectory_inputs'
`image_dir / st["image"]` resolves to the absolute path regardless of image_dir).
"""
import os, json, glob
from pathlib import Path
import tensorflow as tf

ROOT = str(Path(__file__).resolve().parents[1])
RAW = os.path.join(ROOT, "data/android_control_raw")
TRAJ_SCREENS = os.path.join(RAW, "train_traj_screens")
METAS = os.path.join(ROOT, "data/trajectory_db/ac_train.metas.json")
OUT_TRAJ = os.path.join(ROOT, "data/trajectory_db/ac_train.trajectories.json")
MAX_STEPS = 6


def _bytes_list(ex, key):
    f = ex.features.feature.get(key)
    return list(f.bytes_list.value) if f is not None else []


def _eid(ex):
    f = ex.features.feature.get("episode_id")
    return int(f.int64_list.value[0]) if f and f.int64_list.value else None


def main():
    metas = json.load(open(METAS))
    want = {m["episode_id"] for m in metas}
    os.makedirs(TRAJ_SCREENS, exist_ok=True)
    shards = sorted(glob.glob(os.path.join(RAW, "android_control-*-of-00020")))
    print(f"目标 episode: {len(want)} | 分片: {len(shards)}")

    ds = tf.data.TFRecordDataset(shards, compression_type="GZIP")
    eid2traj = {}
    n = 0
    for raw in ds:
        ex = tf.train.Example.FromString(raw.numpy())
        eid = _eid(ex)
        if eid not in want or eid in eid2traj:
            continue
        goal_b = _bytes_list(ex, "goal")
        goal = goal_b[0].decode("utf-8", "replace") if goal_b else ""
        screens = _bytes_list(ex, "screenshots")
        actions = [a.decode("utf-8", "replace") for a in _bytes_list(ex, "actions")]
        steps_i = [s.decode("utf-8", "replace") for s in _bytes_list(ex, "step_instructions")]
        nstep = min(len(actions), MAX_STEPS)
        steps = []
        for i in range(nstep):
            if i >= len(screens):
                break
            png = os.path.join(TRAJ_SCREENS, f"{eid}_{i}.png")
            if not os.path.exists(png):
                with open(png, "wb") as pf:
                    pf.write(screens[i])
            instr = steps_i[i] if i < len(steps_i) else ""
            steps.append({"image": png,  # absolute path
                          "action": f"Low-level thought: {instr}\naction: {actions[i]}"})
        eid2traj[eid] = {"task_description": goal, "episode_id": eid, "steps": steps}
        n += 1
        if n % 500 == 0:
            print(f"  ...{n}")
    print(f"提取完整轨迹 {len(eid2traj)} 条")

    # align to metas order -> traj_id i == metas[i]
    out = [eid2traj[m["episode_id"]] for m in metas]
    json.dump(out, open(OUT_TRAJ, "w"))
    miss = sum(1 for t in out if not t["steps"])
    print(f"写出 {OUT_TRAJ}  (空步骤轨迹: {miss})")
    # sanity: a couple of resolved paths exist
    for t in out[:2]:
        for st in t["steps"][:2]:
            print("  exists", os.path.exists(st["image"]), st["image"])


if __name__ == "__main__":
    main()
