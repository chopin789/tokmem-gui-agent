"""Build text / image / multimodal retrieval indices from the parsed AndroidControl
TRAIN episodes (same-distribution mobile bank), then validate retrieval quality vs the
old OS-Genesis bank on the SAME eval queries + report app-coverage gain.

Runs in tokmem_env (torch + CLIP). Reads data/trajectory_db/ac_train.meta.jsonl.

  python build_ac_train_db.py --build --validate
"""
from __future__ import annotations
import argparse, json, os, random, re
import numpy as np
from PIL import Image
import data_utils as du
from retrieval import CLIPEncoder, TrajectoryRetriever

DB_DIR = du.ROOT / "data" / "trajectory_db"
META = DB_DIR / "ac_train.meta.jsonl"
T_DB = str(DB_DIR / "ac_train")          # text-only
I_DB = str(DB_DIR / "ac_train_img")      # image-only
M_DB = str(DB_DIR / "ac_train_mm")       # multimodal concat


def _load_meta():
    rows = [json.loads(l) for l in open(META)]
    return rows


def build(preprocess: str):
    rows = _load_meta()
    print(f"AC-train episodes: {len(rows)}")
    metas = [{"task_description": r["goal"], "traj_id": i,
              "episode_id": r["episode_id"], "num_steps": r["num_steps"]}
             for i, r in enumerate(rows)]
    enc = CLIPEncoder(image_preprocess=preprocess)
    imgs = [Image.open(r["first_screen"]) for r in rows]
    print("编码首屏 + goal ...")
    img_emb = enc.encode_image(imgs)
    txt_emb = enc.encode_text([r["goal"] for r in rows])
    mm_emb = np.concatenate([txt_emb, img_emb], axis=1).astype("float32")
    TrajectoryRetriever().build(metas, embeddings=txt_emb).save(T_DB)
    TrajectoryRetriever().build(metas, embeddings=img_emb).save(I_DB)
    TrajectoryRetriever().build(metas, embeddings=mm_emb).save(M_DB)
    for db in (T_DB, I_DB, M_DB):
        with open(f"{db}.trajectories.json", "w") as f:
            json.dump(rows, f)
    print(f"已保存 {T_DB} / _img / _mm  (text={txt_emb.shape} img={img_emb.shape} mm={mm_emb.shape})")


def instr_of(p):
    m = re.search(r"High-level instruction:\s*(.*)", p)
    return m.group(1).split("\n")[0].strip() if m else ""


def _apps(texts):
    from collections import Counter
    c = Counter()
    for t in texts:
        for m in re.findall(r"([A-Z][a-zA-Z]+(?: [A-Z][a-zA-Z]+){0,2}) app", t):
            c[m.strip()] += 1
    return c


def validate(preprocess: str, n_show=5):
    enc = CLIPEncoder(image_preprocess=preprocess)
    new_t = TrajectoryRetriever.load(T_DB)
    new_i = TrajectoryRetriever.load(I_DB)
    new_m = TrajectoryRetriever.load(M_DB)
    old_t = TrajectoryRetriever.load(str(DB_DIR / "ac_traj"))  # old OS-Genesis text bank

    samples = du.load_ac_samples(du.AC_HIGH_JSONL, image_root="eval", require_images=False)
    seen, uniq = set(), []
    for s in samples:
        ins = instr_of(s.prompt)
        if ins and ins not in seen and s.image_path.exists():
            seen.add(ins); uniq.append(s)

    # ---- app coverage gain ----
    bank_apps = set(_apps([m["task_description"] for m in new_t.metas]))
    eval_apps = set(_apps([instr_of(s.prompt) for s in uniq]))
    covered = eval_apps & bank_apps
    print(f"\n=== app 覆盖: AC-train 库 app {len(bank_apps)} 种 | 评测 app {len(eval_apps)} 种 ===")
    print(f"被覆盖: {len(covered)}/{len(eval_apps)} ({len(covered)/len(eval_apps)*100:.0f}%)")
    print("覆盖到的: " + ", ".join(list(covered)[:30]))

    rng = random.Random(42)
    print("\n" + "=" * 78)
    print("5 条随机 query: 旧库(text) vs 新AC-train(text/image/mm)")
    print("=" * 78)
    for s in rng.sample(uniq, n_show):
        ins = instr_of(s.prompt)
        qimg = enc.encode_image([Image.open(s.image_path)])
        qtxt = enc.encode_text([ins])
        qmm = np.concatenate([qtxt, qimg], axis=1)
        print(f"\nQUERY: {ins}")
        print("  [旧库 OS-Genesis text]")
        for h in old_t.retrieve(ins, top_k=3, exclude_exact=True):
            print(f"    [{h['_score']:.3f}] {h['task_description'][:74]}")
        print("  [新库 AC-train text]")
        for h in new_t.retrieve(ins, top_k=3, exclude_exact=True):
            print(f"    [{h['_score']:.3f}] {h['task_description'][:74]}")
        print("  [新库 AC-train image]")
        for h in new_i.retrieve_by_vector(qimg, top_k=3, exclude_key=ins):
            print(f"    [{h['_score']:.3f}] {h['task_description'][:74]}")
        print("  [新库 AC-train multimodal]")
        for h in new_m.retrieve_by_vector(qmm, top_k=3, exclude_key=ins):
            print(f"    [{h['_score']:.3f}] {h['task_description'][:74]}")

    # overall top-1 cosine
    print("\n" + "=" * 78 + "\n整体 top-1 cosine (排除自身), n=", len(uniq))
    qi = enc.encode_image([Image.open(s.image_path) for s in uniq])
    qt = enc.encode_text([instr_of(s.prompt) for s in uniq])
    qm = np.concatenate([qt, qi], axis=1)
    for name, r, Q in [("旧 text", old_t, None), ("新 text", new_t, None),
                       ("新 image", new_i, qi), ("新 mm", new_m, qm)]:
        t1 = []
        for i, s in enumerate(uniq):
            ins = instr_of(s.prompt)
            hits = r.retrieve(ins, top_k=1, exclude_exact=True) if Q is None \
                else r.retrieve_by_vector(Q[i], top_k=1, exclude_key=ins)
            if hits:
                t1.append(hits[0]["_score"])
        a = np.array(t1)
        print(f"  {name:<9} mean={a.mean():.3f} median={np.median(a):.3f} min={a.min():.3f} max={a.max():.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--preprocess", default="pad_square", choices=["pad_square", "clip_default"])
    args = ap.parse_args()
    if not (args.build or args.validate):
        args.build = args.validate = True
    if args.build:
        build(args.preprocess)
    if args.validate:
        validate(args.preprocess)


if __name__ == "__main__":
    main()
