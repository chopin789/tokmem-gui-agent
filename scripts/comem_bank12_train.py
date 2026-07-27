"""CoMEM + bank-12 FUSION training (Scheme A: prefix concatenation) for Qwen3-VL-4B.

Layout (Scheme A):  [24 episodic prefix] [user prompt] [assistant: <ACT><ROLE> thought action]

vs pure CoMEM the ONLY differences are:
  * the assistant target begins with bank-12 procedural tokens (<ACT_x>[<ROLE_y>]) which are
    CE-supervised like the rest of the action — the model learns to emit routing tokens;
  * the 13 procedural token embeddings (ids 151669..151681) are made trainable (row-masked,
    lr=1e-3) and seeded from the pretrained bank-12 checkpoint;
  * training data is train_ac_bank12.jsonl (bank-12 assistant format).

The 24 episodic tokens are injected exactly as in pure CoMEM (DeepStack-aware prefix,
frozen generator via disable_adapter()). We reuse CoMEMModel / retrieval / trajectory cache
verbatim from comem_train.py.

Trainable: Q-Former (91.8M) + encoder LoRA (5.9M) @ lr=5e-5  +  13 procedural rows @ lr=1e-3.
Frozen: the generator backbone.

Usage:
    CUDA_VISIBLE_DEVICES=0 python scripts/comem_bank12_train.py            # full run
    CUDA_VISIBLE_DEVICES=0 python scripts/comem_bank12_train.py \
        --limit 100 --max-steps 50 --save-every 0 --output-dir experiments/comem_bank12/sanity
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch

import data_utils as du
from comem_encoder import CoMEMEncoder
from comem_train import (
    CoMEMModel,
    build_query_inputs,
    configure_image_budget,
    precompute_retrieval,
    _instruction_of,
    _TrajInputCache,
)

# bank-12 assets (see memory bank12-checkpoint-location)
BANK12_DIR = du.ROOT / "bank12_checkpoint"
BANK12_JSONL = BANK12_DIR / "train_ac_bank12.jsonl"
BANK12_EMB_PT = BANK12_DIR / "checkpoint" / "tokmem_embeddings.pt"


def build_bank12_processor():
    """Processor with the 13 bank-12 procedural tokens registered (ids 151669..151681)."""
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(str(du.BACKBONE_PATH))
    configure_image_budget(processor)
    n = processor.tokenizer.add_special_tokens(
        {"additional_special_tokens": list(du.BANK12_TOKENS)}
    )
    token_ids = processor.tokenizer.convert_tokens_to_ids(list(du.BANK12_TOKENS))
    return processor, token_ids, n


def load_bank12_embeddings(token_ids):
    """Return (k, hidden) init embeddings aligned to BANK12_TOKENS order from the checkpoint."""
    payload = torch.load(str(BANK12_EMB_PT), map_location="cpu", weights_only=False)
    # checkpoint tokens are in BANK12_TOKENS order (verified); align defensively by token string.
    ck_tokens = list(payload["tokens"])
    ck_emb = payload["input_embeddings"]
    order = [ck_tokens.index(t) for t in du.BANK12_TOKENS]
    emb = ck_emb[order]
    assert emb.shape[0] == len(token_ids), (emb.shape, len(token_ids))
    return emb


def build_fusion_encoder(processor, token_ids, device, args):
    emb = load_bank12_embeddings(token_ids)
    encoder = CoMEMEncoder(
        str(du.BACKBONE_PATH),
        num_mem_tokens=args.num_mem_tokens,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        extra_vocab_size=len(processor.tokenizer),     # 151682 (<= table 151936 -> no resize)
        extra_token_ids=token_ids,
        extra_token_embeddings=emb,                     # always seed from bank-12 ckpt
        train_extra_embeddings=not args.freeze_bank12,  # frozen: seed-only, no grad
    ).to(device)
    return encoder


def _save_ckpt(encoder, out: Path, tag: str):
    d = out / tag
    d.mkdir(parents=True, exist_ok=True)
    encoder.backbone.save_pretrained(str(d / "lora"))
    torch.save(encoder.qformer.state_dict(), d / "qformer.pt")
    encoder.save_token_embeddings(str(d / "token_embeddings.pt"))
    print(f"  [ckpt] saved {d}")


def run_training(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor, token_ids, n_added = build_bank12_processor()
    print(f"bank-12 tokens registered: {n_added} added, ids={token_ids[0]}..{token_ids[-1]}")
    assert token_ids == list(range(token_ids[0], token_ids[0] + len(token_ids)))

    print("Loading fusion encoder (shared backbone + LoRA + Q-Former + bank-12 token rows) ...")
    encoder = build_fusion_encoder(processor, token_ids, device, args)
    if args.resume_from:
        encoder.load_trained(args.resume_from)  # load lora+qformer; bank-12 rows stay seeded (frozen)
        print(f"RESUME: loaded weights from {args.resume_from}, continuing at step {args.resume_step}")
    model = CoMEMModel(encoder, max_mem_tokens=args.num_mem_tokens * 3).to(device)

    n_qf_lora = sum(p.numel() for p in encoder.qformer_lora_parameters())
    if encoder.token_embedding_parameters():
        n_tok = len(token_ids) * encoder.hidden_size  # effective trainable rows (row-masked)
        print(f"Trainable: Q-Former+LoRA {n_qf_lora/1e6:.1f}M @ lr={args.lr} | "
              f"bank-12 rows {n_tok/1e3:.1f}K @ lr={args.token_lr} (row-masked)")
    else:
        print(f"Trainable: Q-Former+LoRA {n_qf_lora/1e6:.1f}M @ lr={args.lr} | "
              f"bank-12 embedding FROZEN (seed from 3-epoch ckpt, no grad)")

    # retrieval DB (same AC trajectory DB as pure CoMEM)
    from retrieval import TrajectoryRetriever
    retriever = TrajectoryRetriever.load(args.trajectory_db)
    with open(f"{args.trajectory_db}.trajectories.json", encoding="utf-8") as f:
        trajectories = json.load(f)
    traj_cache = _TrajInputCache(processor, trajectories, du.TRAIN_IMAGE_DIR,
                                 args.max_traj_steps, cap=args.cache_cap)

    samples = du.load_ac_samples(args.jsonl, image_root="train", limit=args.limit, require_images=False)
    samples = [s for s in samples if s.has_target and s.image_path.exists()]
    print(f"Training on {len(samples)} steps (data={args.jsonl}).")

    instrs = [_instruction_of(s) for s in samples]
    instr2trajs, leak_blocked = precompute_retrieval(retriever, instrs, top_k=3)
    covered = sum(1 for i in instrs if instr2trajs.get(i))
    print(f"Retrieval: {len(instr2trajs)} unique instr; self-matches blocked={leak_blocked}; "
          f"samples with mem={covered}/{len(samples)}")

    if args.require_memory:
        keep = [k for k in range(len(samples)) if instr2trajs.get(instrs[k])]
        samples = [samples[k] for k in keep]
        instrs = [instrs[k] for k in keep]
        print(f"--require-memory: kept {len(samples)} samples.")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    loss_log = open(out / "loss_curve.jsonl", "w")

    max_steps = args.max_steps if args.max_steps else len(samples) * args.epochs
    # param groups: Q-Former/LoRA (5e-5) always; procedural rows (1e-3, wd=0) only if trainable.
    param_groups = [{"params": encoder.qformer_lora_parameters(), "lr": args.lr, "weight_decay": 0.1}]
    max_lrs = [args.lr]
    tok_params = encoder.token_embedding_parameters()
    if tok_params:
        param_groups.append({"params": tok_params, "lr": args.token_lr, "weight_decay": 0.0})
        max_lrs.append(args.token_lr)
    else:
        print("bank-12 embedding FROZEN (seed-only, no grad) — single Q-Former/LoRA param group.")
    optim = torch.optim.AdamW(param_groups)
    total_updates = max(1, max_steps // args.grad_accum)
    resume_updates = args.resume_step // args.grad_accum if args.resume_step else 0
    sched = torch.optim.lr_scheduler.OneCycleLR(
        optim, max_lr=max_lrs, total_steps=total_updates + 2,
        pct_start=0.03, anneal_strategy="cos", cycle_momentum=False,
    ) if args.lr_schedule else None
    if sched is not None and resume_updates > 0:
        # OneCycleLR isn't resumable via last_epoch; fast-forward the schedule instead.
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for _ in range(resume_updates):
                sched.step()
        print(f"RESUME: fast-forwarded LR schedule by {resume_updates} updates "
              f"(lr_qf now {optim.param_groups[0]['lr']:.2e})")

    # --- track parameter movement (sanity). When frozen, confirm bank-12 rows DON'T move. ---
    frozen = not tok_params
    tok_w = encoder._vlm.get_input_embeddings().weight  # always accessible (table)
    qf_ref = encoder.qformer.proj_in.weight
    init_tok = tok_w.detach()[torch.tensor(token_ids, device=tok_w.device)].clone()
    init_qf = qf_ref.detach().clone()

    model.train()
    rng = random.Random(args.seed)
    step = args.resume_step          # resume: continue the same (seeded) epoch from here
    running = 0.0
    t0 = time.time()
    optim.zero_grad()
    stop = False
    for epoch in range(args.epochs):
        if stop:
            break
        order = list(range(len(samples)))
        rng.shuffle(order)           # same seed -> same order, so order[resume_step:] are the unseen samples
        for pos, idx in enumerate(order):
            if epoch == 0 and pos < args.resume_step:
                continue             # skip samples already trained before the resume ckpt
            if max_steps and step >= max_steps:
                stop = True
                break
            sample = samples[idx]
            instr = instrs[idx]
            traj_ids = instr2trajs.get(instr, [])
            exp_inputs = [ti for ti in (traj_cache.get(t) for t in traj_ids) if ti is not None]

            q = build_query_inputs(processor, sample, with_target=True)
            labels = q.pop("labels")
            try:
                _, loss = model(q, exp_inputs, labels=labels)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(f"[OOM] skip step {step} (idx={idx})")
                optim.zero_grad()
                step += 1
                continue

            (loss / args.grad_accum).backward()
            running += loss.item()
            if (step + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(encoder.trainable_parameters(), 1.0)
                optim.step()
                if sched is not None:
                    sched.step()
                optim.zero_grad()

            if step % args.log_every == 0:
                lr_qf = optim.param_groups[0]["lr"]
                lr_tok = optim.param_groups[1]["lr"] if len(optim.param_groups) > 1 else 0.0
                rec = {"epoch": epoch, "step": step, "loss": round(loss.item(), 4),
                       "lr_qf": lr_qf, "lr_tok": lr_tok, "elapsed_s": round(time.time() - t0, 1)}
                print(f"epoch {epoch} step {step}/{len(samples)*args.epochs} "
                      f"loss {loss.item():.4f} lr_qf {lr_qf:.2e} lr_tok {lr_tok:.2e} ({rec['elapsed_s']}s)")
                loss_log.write(json.dumps(rec) + "\n"); loss_log.flush()
                running = 0.0
            if args.save_every and step > 0 and step % args.save_every == 0:
                _save_ckpt(encoder, out, tag=f"step{step}")
            step += 1

    loss_log.close()
    _save_ckpt(encoder, out, tag="final")

    # --- report movement of both parameter groups (sanity) ---
    cur_tok = tok_w.detach()[torch.tensor(token_ids, device=tok_w.device)]
    dtok = (cur_tok - init_tok).norm().item()
    dqf = (qf_ref.detach() - init_qf).norm().item()
    # confirm row-mask: rows OUTSIDE the procedural set must be unchanged
    tag = "(frozen, expect ~0)" if frozen else "(trainable)"
    print(f"Δ bank-12 rows = {dtok:.4e} {tag} | Δ Q-Former proj_in = {dqf:.4e}")
    if frozen:
        assert dtok < 1e-6, f"bank-12 rows moved despite freeze: {dtok}"
    print(f"Done. Saved to {out}")
    return {"delta_token_emb": dtok, "delta_qformer": dqf}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", type=Path, default=BANK12_JSONL)
    ap.add_argument("--trajectory-db", type=str,
                    default=str(du.ROOT / "data" / "trajectory_db" / "ac_train"))
    ap.add_argument("--output-dir", type=str, default=str(du.EXPERIMENTS_DIR / "comem_bank12_actrain" / "checkpoint"))
    ap.add_argument("--freeze-bank12", action="store_true", default=True,
                    help="freeze bank-12 embedding (seed-only, no grad); default True")
    ap.add_argument("--no-freeze-bank12", dest="freeze_bank12", action="store_false")
    ap.add_argument("--resume-from", type=str, default=None,
                    help="ckpt dir (lora/ + qformer.pt) to resume weights from")
    ap.add_argument("--resume-step", type=int, default=0,
                    help="sample-step to continue the seeded epoch from (e.g. 4000)")
    ap.add_argument("--num-mem-tokens", type=int, default=8)
    ap.add_argument("--max-traj-steps", type=int, default=6)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5, help="Q-Former + LoRA lr")
    ap.add_argument("--token-lr", type=float, default=1e-3, help="bank-12 token embedding lr")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-pixels", type=int, default=200704)
    ap.add_argument("--lr-schedule", action="store_true", default=True)
    ap.add_argument("--cache-cap", type=int, default=400)
    ap.add_argument("--require-memory", action="store_true", default=True)
    ap.add_argument("--no-require-memory", dest="require_memory", action="store_false")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=10)
    args = ap.parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
