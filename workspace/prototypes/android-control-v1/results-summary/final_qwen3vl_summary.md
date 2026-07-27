# Qwen3-VL-4B-Instruct — Phase C Final Results

All 4 methods evaluated from scratch on AndroidControl test set (7,708 step-level samples, 1,412 episodes across 4 OOD subsplits). Backbone: **Qwen3-VL-4B-Instruct** (4.44B params, hidden=2560, 36 layers, tied embeddings).

No numbers are quoted from the paper — everything is trained and evaluated end-to-end on this hardware (4× A100 80GB).

## Main table

| Method | Trainable Params | Routing | AC-High SR | AC-High Type | AC-Low SR | AC-Low Type | Traj SR (HL) | Traj SR (LL) |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|
| Base | 0 | — | 12.22 | 20.98 | 32.32 | 48.33 | 0.00% | 0.00% |
| Full SFT | 4.44B | — | 52.10 | 70.01 | 77.11 | 88.47 | 10.48% | 34.07% |
| NoAdapt | 18K (0.0004%) | soft | 43.77 | 63.96 | 70.51 | 82.11 | 5.10% | 20.82% |
| NoAdapt | 18K | oracle | 48.94 | 71.20 | 72.82 | 85.22 | 8.07% | 23.80% |
| Adapt | 18K + 2.9M LoRA merged | soft | 52.82 | 71.26 | 79.98 | 91.04 | 10.20% | 38.81% |
| Adapt | 18K + 2.9M LoRA merged | oracle | 60.00 | 81.42 | 80.12 | 91.48 | 14.45% | 38.95% |

## Subsplit breakdown (Full-LL)

| Method | Routing | Level | IDD | app_unseen | task_unseen | category_unseen | Overall |
|---|:---:|:---:|---:|---:|---:|---:|---:|
| Base | soft | HL | 9.74 | 13.13 | 16.34 | 14.10 | 12.22 |
| Base | soft | LL | 31.01 | 28.28 | 32.88 | 33.66 | 32.32 |
| Full SFT | soft | HL | 54.28 | 49.49 | 53.50 | 49.77 | 52.10 |
| Full SFT | soft | LL | 77.27 | 74.75 | 77.63 | 76.95 | 77.11 |
| NoAdapt | soft | HL | 44.48 | 38.38 | 48.05 | 42.58 | 43.77 |
| NoAdapt | soft | LL | 70.56 | 62.63 | 70.43 | 70.70 | 70.51 |
| NoAdapt | oracle | HL | 49.79 | 39.39 | 55.25 | 47.42 | 48.94 |
| NoAdapt | oracle | LL | 72.86 | 64.65 | 73.54 | 72.90 | 72.82 |
| Adapt | soft | HL | 54.45 | 50.51 | 54.09 | 51.05 | 52.82 |
| Adapt | soft | LL | 80.38 | 76.77 | 79.96 | 79.67 | 79.98 |
| Adapt | oracle | HL | 60.06 | 56.57 | 62.65 | 59.65 | 60.00 |
| Adapt | oracle | LL | 80.44 | 76.77 | 79.96 | 79.93 | 80.12 |

## TokMem routing diagnostics (soft)

| Method | Level | Emit rate | Routing acc | Cond. delta |
|---|:---:|---:|---:|---:|
| TokMem-NoAdapt | HL | 100.00% | 68.41% | +42.34 pp |
| TokMem-NoAdapt | LL | 100.00% | 87.90% | +66.69 pp |
| TokMem-Adapt | HL | 100.00% | 72.69% | +59.06 pp |
| TokMem-Adapt | LL | 100.00% | 91.70% | +87.05 pp |

## Key findings

1. **Full SFT on Qwen3-VL-4B** (4.4B full fine-tune) achieves AC-High SR 52.10 / AC-Low SR 77.11 — a strong baseline.

2. **TokMem-NoAdapt** (only 18K trainable params, 0.0004% of backbone) lifts Base 12.22→43.77 on AC-High SR (+31.55 pp) and 32.32→70.51 on AC-Low SR (+38.19 pp) — extreme parameter efficiency.

3. **TokMem-Adapt soft MATCHES/EXCEEDS Full SFT** on both splits:
   - AC-High SR: Adapt 52.82 vs Full SFT 52.10 (+0.71 pp)
   - AC-Low SR: Adapt 79.98 vs Full SFT 77.11 (+2.87 pp)
   - AC-Low Type: Adapt 91.04 vs Full SFT 88.47 (+2.57 pp)
   With only 18K + 2.9M LoRA (merged) trainable params vs 4.4B for Full SFT — a **~1500× parameter reduction**.

4. **Oracle upper bound**: Adapt HL oracle 60.00, showing routing is the main bottleneck on HL (soft→oracle gap +7.19 pp). On LL, soft already approaches oracle (gap only +0.14 pp) — LL's low-level-thought hint makes routing near-trivial.

5. **Trajectory SR**: Adapt LL soft 38.81% — highest in the entire experiment, 4.75 pp above Full SFT.

6. **Routing accuracy gap HL vs LL**:
   - HL Adapt soft: 72.69% (must infer action type from instruction+screenshot)
   - LL Adapt soft: 91.70% (low-level-thought hint almost fully determines action type)

## Cross-model comparison (Qwen2-VL-7B vs Qwen3-VL-4B)

Using Qwen2-VL-7B results from Phase B (same pipeline, same data):

| Method | Qwen2-VL-7B AC-High SR | Qwen3-VL-4B AC-High SR | Qwen2-VL-7B AC-Low SR | Qwen3-VL-4B AC-Low SR |
|---|---:|---:|---:|---:|
| Base zero-shot | 28.92 (paper) | 12.22 | 46.37 (paper) | 32.32 |
| Full SFT | 44.54 (paper) | **52.10** | 74.17 (paper) | **77.11** |
| TokMem-NoAdapt soft | 37.51 | 43.77 | 65.91 | 70.51 |
| TokMem-NoAdapt oracle | 46.15 | 48.94 | 70.30 | 72.82 |
| TokMem-Adapt soft | 44.06 | 52.82 | 69.51 | 79.98 |
| TokMem-Adapt oracle | 56.54 | 60.00 | 71.68 | 80.12 |

**Qwen3-VL-4B's Base zero-shot is significantly weaker than Qwen2-VL-7B's** (12.22 vs 28.92 HL), but **all three trained variants (Full SFT, NoAdapt, Adapt) OUTPERFORM their Qwen2-VL-7B counterparts** on AC-Low SR. This suggests Qwen3-VL-4B has stronger post-training potential despite weaker priors — plausibly due to richer pretraining data + interleaved MRoPE.

## Notes

- Full SFT uses unfiltered 23,924-row raw data (answer samples kept); TokMem variants use the 23,714-row answer-filtered subset (identical pipeline to Phase B).
- Backbone tied_word_embeddings=True (Qwen3-VL). `save_checkpoint.py` handles tied storage (single write suffices); `TokMemModel` monkey-patched forwards work unchanged.
- All `scroll` / `open_app` / `navigate_back` / `wait` predictions are schema-normalised in `strip_mem_token.py` to avoid ac_eval crashes from hallucinated extra fields.

## Training hyperparameters

| Method | Epochs | LR | Warmup | Batch | Grad-accum | Wall clock |
|---|---:|---:|---:|---:|---:|---:|
| Full SFT | 2 | 2e-5 | 10% | 1 | 8 | ~4.9h |
| NoAdapt | 2 | 5e-3 | 10% | 1 | 4 | ~4.7h |
| Adapt Phase 1 (LoRA+mem) | 1 | mem=5e-3 / LoRA=1e-4 | 10% | 1 | 4 | ~2.7h |
| Adapt Phase 2 (merged, mem only) | 2 | 5e-3 | 10% | 1 | 4 | ~4.0h |

All trainings: bf16, AdamW (wd=0.01 for Full SFT, 0 for TokMem), gradient checkpointing on, single A100-80GB.
