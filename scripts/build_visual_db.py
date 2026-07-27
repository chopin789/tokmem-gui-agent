"""Build image-only & multimodal CLIP retrieval indices over the 818 AC trajectories,
aligning to CoMEM official (memory/help_functions.py): multimodal = concat[CLIP_text(
task_description), CLIP_image(first screenshot)]. Then validate top-3 quality vs the
existing text-only index on sample AC eval queries (query image = eval screenshot).

Usage:
  python build_visual_db.py --build          # build & save ac_traj_img / ac_traj_mm
  python build_visual_db.py --validate        # compare text/image/mm on 5 queries + stats
  python build_visual_db.py --build --validate
"""
from __future__ import annotations
import argparse, json, os, random, re
import numpy as np
from PIL import Image
import data_utils as du
from retrieval import CLIPEncoder, TrajectoryRetriever

DB_DIR = du.ROOT / "data" / "trajectory_db"
TEXT_DB = str(DB_DIR / "ac_traj")          # existing text-only
IMG_DB = str(DB_DIR / "ac_traj_img")       # image-only
MM_DB = str(DB_DIR / "ac_traj_mm")         # multimodal concat (official)


def _first_images(metas, trajs):
    paths = []
    for m in metas:
        t = trajs[m["traj_id"]]
        paths.append(du.TRAIN_IMAGE_DIR / os.path.basename(t["steps"][0]["image"]))
    return paths


def build(preprocess: str):
    metas = json.load(open(f"{TEXT_DB}.metas.json"))
    trajs = json.load(open(f"{TEXT_DB}.trajectories.json"))
    texts = [m["task_description"] for m in metas]
    img_paths = _first_images(metas, trajs)
    enc = CLIPEncoder(image_preprocess=preprocess)
    print(f"编码 {len(metas)} 条轨迹首屏 (preprocess={preprocess}) ...")
    imgs = [Image.open(p) for p in img_paths]
    img_emb = enc.encode_image(imgs)
    txt_emb = enc.encode_text(texts)
    mm_emb = np.concatenate([txt_emb, img_emb], axis=1).astype("float32")
    print(f"  text={txt_emb.shape} image={img_emb.shape} mm={mm_emb.shape}")
    TrajectoryRetriever().build(metas, embeddings=img_emb).save(IMG_DB)
    TrajectoryRetriever().build(metas, embeddings=mm_emb).save(MM_DB)
    # copy trajectories.json so the new DBs are self-contained for downstream
    for db in (IMG_DB, MM_DB):
        with open(f"{db}.trajectories.json", "w") as f:
            json.dump(trajs, f)
    print(f"已保存 {IMG_DB} 和 {MM_DB}")


def instr_of(prompt: str) -> str:
    m = re.search(r"High-level instruction:\s*(.*)", prompt)
    if m:
        return m.group(1).split("\n")[0].strip()
    m = re.search(r"Goal:\s*(.*)", prompt)
    return m.group(1).split("\n")[0].strip() if m else ""


def validate(preprocess: str, n_show: int = 5):
    enc = CLIPEncoder(image_preprocess=preprocess)
    r_txt = TrajectoryRetriever.load(TEXT_DB)
    r_img = TrajectoryRetriever.load(IMG_DB)
    r_mm = TrajectoryRetriever.load(MM_DB)
    samples = du.load_ac_samples(du.AC_HIGH_JSONL, image_root="eval", require_images=False)
    # unique (instruction, screenshot) — use first occurrence's screenshot as the query obs
    seen, uniq = set(), []
    for s in samples:
        ins = instr_of(s.prompt)
        if ins and ins not in seen and s.image_path.exists():
            seen.add(ins); uniq.append(s)
    print(f"唯一 (instruction, 截图) query: {len(uniq)}\n")

    rng = random.Random(42)
    print("=" * 78)
    print(f"5 条随机 query 的 top-3 对比 (text vs image vs multimodal, preprocess={preprocess})")
    print("=" * 78)
    for s in rng.sample(uniq, n_show):
        ins = instr_of(s.prompt)
        qimg = enc.encode_image([Image.open(s.image_path)])
        qtxt = enc.encode_text([ins])
        qmm = np.concatenate([qtxt, qimg], axis=1)
        print(f"\nQUERY: {ins}")
        print("  [TEXT]")
        for h in r_txt.retrieve(ins, top_k=3, exclude_exact=True):
            print(f"    [{h['_score']:.3f}] {h['task_description'][:78]}")
        print("  [IMAGE]")
        for h in r_img.retrieve_by_vector(qimg, top_k=3, exclude_key=ins):
            print(f"    [{h['_score']:.3f}] {h['task_description'][:78]}")
        print("  [MULTIMODAL]")
        for h in r_mm.retrieve_by_vector(qmm, top_k=3, exclude_key=ins):
            print(f"    [{h['_score']:.3f}] {h['task_description'][:78]}")

    # overall similarity distribution (image & mm), all unique queries
    print("\n" + "=" * 78)
    print("整体 top-1 cosine 分布 (排除自身)")
    print("=" * 78)
    qimgs = enc.encode_image([Image.open(s.image_path) for s in uniq])
    qtxts = enc.encode_text([instr_of(s.prompt) for s in uniq])
    qmms = np.concatenate([qtxts, qimgs], axis=1)
    for name, r, Q in [("TEXT", r_txt, None), ("IMAGE", r_img, qimgs), ("MM", r_mm, qmms)]:
        top1 = []
        for i, s in enumerate(uniq):
            ins = instr_of(s.prompt)
            hits = r.retrieve(ins, top_k=1, exclude_exact=True) if Q is None \
                else r.retrieve_by_vector(Q[i], top_k=1, exclude_key=ins)
            if hits:
                top1.append(hits[0]["_score"])
        a = np.array(top1)
        print(f"  {name:<11} mean={a.mean():.3f} median={np.median(a):.3f} "
              f"min={a.min():.3f} max={a.max():.3f}  n={len(a)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--preprocess", default="pad_square", choices=["pad_square", "clip_default"])
    ap.add_argument("--n-show", type=int, default=5)
    args = ap.parse_args()
    if not (args.build or args.validate):
        args.build = args.validate = True
    if args.build:
        build(args.preprocess)
    if args.validate:
        validate(args.preprocess, args.n_show)


if __name__ == "__main__":
    main()
