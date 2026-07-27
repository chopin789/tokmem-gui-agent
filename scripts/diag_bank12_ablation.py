"""Causal diagnosis: does the 24 episodic-token prefix cause the ac_low degradation?

Run the SAME fusion-A model on an ac_low subset twice:
  (a) real episodic memory (top-3 retrieved -> 24 tokens), as in normal eval;
  (b) ZERO memory (24 all-zero prefix tokens) -> isolates the bank-12 path alone.

If (b) recovers parse-rate / Step-SR toward the bank-12 baseline (74.0 / parse 99),
the episodic prefix is the culprit at INFERENCE time (fix: don't inject episodic on
low-level). If (b) is still degraded, the joint TRAINING hurt the bank-12 tokens.
"""
from __future__ import annotations
import argparse, json
import torch
import data_utils as du
from comem_encoder import CoMEMEncoder
from comem_train import CoMEMModel, build_query_inputs, build_trajectory_inputs
from comem_eval import type_matches, full_matches, parse_gt_action, _instruction
from comem_bank12_train import build_bank12_processor, load_bank12_embeddings
from retrieval import TrajectoryRetriever


@torch.no_grad()
def run(model, processor, retriever, trajectories, K, max_new_tokens, max_traj_steps):
    samples = du.load_ac_samples(du.AC_LOW_JSONL, image_root="eval", limit=K, require_images=False)
    gt_records = list(du.read_jsonl(du.AC_GT_JSONL))[: len(samples)]
    zero_mem = model.build_memory([])                       # (1, 24, h) all-zeros
    mem_cache = {}
    agg = {"real": dict(n=0, parse=0, type=0, full=0), "zero": dict(n=0, parse=0, type=0, full=0)}
    for sample, gt in zip(samples, gt_records):
        if not sample.image_path.exists():
            continue
        instr = _instruction(sample)
        if instr not in mem_cache:
            hits = retriever.retrieve(instr, top_k=3, exclude_exact=True) if instr else []
            exp = []
            for h in hits:
                ti = build_trajectory_inputs(processor, trajectories[h["traj_id"]], du.TRAIN_IMAGE_DIR, max_traj_steps)
                if ti is not None:
                    exp.append(ti)
            mem_cache[instr] = model.build_memory(exp)
        gt_action = parse_gt_action(gt)
        q = build_query_inputs(processor, sample, with_target=False)
        for tag, mem in (("real", mem_cache[instr]), ("zero", zero_mem)):
            raw = model.generate_action(processor, q, mem=mem, max_new_tokens=max_new_tokens,
                                        use_cache=True, skip_special_tokens=False)
            _, pred = du.normalize_pred_for_ac_eval(raw)
            a = agg[tag]; a["n"] += 1
            if pred is not None:
                a["parse"] += 1
                if type_matches(gt_action, pred): a["type"] += 1
                if full_matches(sample.prompt, gt_action, pred): a["full"] += 1
    for tag, a in agg.items():
        n = max(1, a["n"])
        print(f"[{tag:>4} mem] n={a['n']}  parse={a['parse']/n*100:.1f}  "
              f"Type-SR={a['type']/n*100:.1f}  Step-SR={a['full']/n*100:.1f}")
    print("\n参考 bank-12 baseline (ac_low full): Step-SR 74.03  Type-SR 87.55  parse 99.12")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=str(du.EXPERIMENTS_DIR / "comem_bank12" / "checkpoint" / "final"))
    ap.add_argument("--trajectory-db", type=str, default=str(du.ROOT / "data" / "trajectory_db" / "ac_traj"))
    ap.add_argument("--k", type=int, default=300)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--max-traj-steps", type=int, default=6)
    ap.add_argument("--num-mem-tokens", type=int, default=8)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor, token_ids, _ = build_bank12_processor()
    emb = load_bank12_embeddings(token_ids)
    encoder = CoMEMEncoder(str(du.BACKBONE_PATH), num_mem_tokens=args.num_mem_tokens,
                           extra_vocab_size=len(processor.tokenizer), extra_token_ids=token_ids,
                           extra_token_embeddings=emb, train_extra_embeddings=False).to(device)
    encoder.load_trained(args.ckpt)
    import os
    tok_pt = os.path.join(args.ckpt, "token_embeddings.pt")
    if os.path.exists(tok_pt):
        encoder.load_token_embeddings(tok_pt)
    else:
        print("no token_embeddings.pt (bank-12 frozen) -> seeded bank-12 rows")
    encoder.eval()
    model = CoMEMModel(encoder, max_mem_tokens=args.num_mem_tokens * 3).to(device)
    model.eval()
    retriever = TrajectoryRetriever.load(args.trajectory_db)
    trajectories = json.load(open(f"{args.trajectory_db}.trajectories.json"))
    print(f"=== ablation on ac_low first {args.k} (real vs zero episodic memory) ===")
    run(model, processor, retriever, trajectories, args.k, args.max_new_tokens, args.max_traj_steps)


if __name__ == "__main__":
    main()
