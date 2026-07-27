"""Diagnose CoMEM top-3 retrieval quality on the AC trajectory DB.

(2) 5 random AC high-level instructions -> top-3 (task_description + cosine), judge relevance
(3) overall: top-1/top-3 cosine distribution over all unique AC instructions; share with top-1<0.5
(4) trajectory-library task_description coverage (apps / first verbs)
"""
from __future__ import annotations
import json, re, random
from collections import Counter
import numpy as np
import data_utils as du
from retrieval import TrajectoryRetriever

DB = str(du.ROOT / "data" / "trajectory_db" / "ac_traj")


def instr_of(prompt: str) -> str:
    m = re.search(r"High-level instruction:\s*(.*)", prompt)
    if m:
        return m.group(1).split("\n")[0].strip()
    m = re.search(r"Goal:\s*(.*)", prompt)
    return m.group(1).split("\n")[0].strip() if m else ""


def main():
    retr = TrajectoryRetriever.load(DB)
    trajs = json.load(open(f"{DB}.trajectories.json"))
    metas = retr.metas
    print(f"轨迹库: {len(metas)} 条 metas, {len(trajs)} trajectories, backend={retr.backend_name()}")

    samples = du.load_ac_samples(du.AC_HIGH_JSONL, image_root="eval", require_images=False)
    instrs = [instr_of(s.prompt) for s in samples]
    uniq = sorted(set(i for i in instrs if i))
    print(f"AC ac_high: {len(samples)} 样本, {len(uniq)} 条唯一 high-level instruction\n")

    # ---- (2) 5 random examples ----
    print("=" * 70)
    print("(2) 随机 5 条 query 的 top-3 检索 (exclude_exact=True, 即评测时真实用的)")
    print("=" * 70)
    rng = random.Random(42)
    for q in rng.sample(uniq, 5):
        hits = retr.retrieve(q, top_k=3, exclude_exact=True)
        print(f"\nQUERY: {q}")
        if not hits:
            print("  (无检索结果)")
        for j, h in enumerate(hits):
            print(f"  top{j+1} [{h['_score']:.3f}] {h['task_description'][:90]}")

    # ---- (3) overall similarity distribution ----
    print("\n" + "=" * 70)
    print("(3) 整体检索质量 (对全部唯一 instruction)")
    print("=" * 70)
    top1, top3mean = [], []
    self_match_exists = 0
    for q in uniq:
        # with self-match (诊断库覆盖): top-1 应≈1.0 若库里有同条
        raw = retr.retrieve(q, top_k=1, exclude_exact=False)
        if raw and raw[0]["_score"] > 0.999:
            self_match_exists += 1
        hits = retr.retrieve(q, top_k=3, exclude_exact=True)
        if hits:
            top1.append(hits[0]["_score"])
            top3mean.append(float(np.mean([h["_score"] for h in hits])))
    top1 = np.array(top1); top3 = np.array(top3mean)
    print(f"库内能找到自身完全匹配的 query: {self_match_exists}/{len(uniq)} "
          f"({self_match_exists/len(uniq)*100:.1f}%)  <- 说明库对 AC 的覆盖度")
    print(f"\n[排除自身后的 top-1 cosine]  mean={top1.mean():.3f}  median={np.median(top1):.3f}  "
          f"min={top1.min():.3f}  max={top1.max():.3f}")
    print(f"[top-3 平均 cosine]          mean={top3.mean():.3f}")
    for thr in (0.5, 0.7, 0.8, 0.9):
        print(f"  top-1 < {thr}: {(top1<thr).sum():4d}/{len(top1)} ({(top1<thr).mean()*100:.1f}%)")
    print("注: CLIP 文本 embedding 各向异性, cosine 绝对值偏高(随机两句也常 0.7+);")
    print("    关键看相对排序与人工语义判断, 不是绝对阈值。")

    # ---- (4) library coverage ----
    print("\n" + "=" * 70)
    print("(4) 轨迹库 task_description 覆盖分布")
    print("=" * 70)
    descs = [m["task_description"] for m in metas]
    # 首动词
    firstverb = Counter(d.strip().split()[0].lower() for d in descs if d.strip())
    print("首词(动作类型) Top-15:")
    for w, c in firstverb.most_common(15):
        print(f"  {w:<14} {c}")
    # app 名启发匹配
    APPS = ["settings","contacts","calendar","clock","camera","chrome","gmail","maps","photos",
            "youtube","tasks","keep","drive","pinterest","spotify","pocketbook","markor","simple",
            "broccoli","retro","osmand","vlc","joplin","tasks.org","music","files","phone","messages","clock"]
    appcount = Counter()
    for d in descs:
        dl = d.lower()
        for a in APPS:
            if a in dl:
                appcount[a] += 1
    print("\n提到的 app(启发匹配) Top-20:")
    for a, c in appcount.most_common(20):
        print(f"  {a:<14} {c}")
    covered = sum(1 for d in descs if any(a in d.lower() for a in APPS))
    print(f"\n含已知 app 名的轨迹: {covered}/{len(descs)} ({covered/len(descs)*100:.0f}%)")
    lens = sorted(len(d.split()) for d in descs)
    print(f"task_description 词数: median={lens[len(lens)//2]} min={lens[0]} max={lens[-1]}")


if __name__ == "__main__":
    main()
