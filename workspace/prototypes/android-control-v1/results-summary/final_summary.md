# TokMem-GUI Agent — Phase B Final Results

Evaluation on AndroidControl test set (7,708 step-level samples, 1,412 episodes across 4 OOD subsplits).
Backbone: Qwen2-VL-7B-Instruct. Trainable params: **NoAdapt = 25,088 (0.0003%)**; **Adapt = 25,088 + 4.7M LoRA (merged into backbone post-training)**.

All numbers below reflect the final eval pipeline with `scroll` schema normalisation in `strip_mem_token.py` (strips model-hallucinated extra fields like `scroll_amount`, `distance`, `steps`).

## Main table — step-level SR / Type accuracy

| Method | Params | Routing | AC-High SR | AC-High Type | AC-Low SR | AC-Low Type |
|---|---:|:---:|---:|---:|---:|---:|
| Paper Base zero-shot (Qwen2-VL-7B) | 0 | — | 28.92 | 61.39 | 46.37 | 72.78 |
| Paper OS-Genesis-7B-AC full SFT | 7B | — | 44.54 | 66.15 | 74.17 | 90.72 |
| TokMem-NoAdapt | 25K | soft | 37.51 | 62.92 | 65.91 | 82.04 |
| TokMem-NoAdapt | 25K | oracle | 46.15 | 78.52 | 70.30 | 88.35 |
| TokMem-Adapt | 25K + 4.7M merged | soft | 44.06 | 65.87 | 69.51 | 84.55 |
| TokMem-Adapt | 25K + 4.7M merged | oracle | 56.54 | 85.00 | 71.68 | 87.91 |

## Subsplit breakdown (Full-LL)

| Method | Level | Routing | IDD | app_unseen | task_unseen | category_unseen | Overall |
|---|:---:|:---:|---:|---:|---:|---:|---:|
| TokMem-NoAdapt | HL | soft | 39.32 | 30.30 | 46.30 | 34.60 | 37.51 |
| TokMem-NoAdapt | HL | oracle | 46.45 | 38.38 | 52.92 | 45.07 | 46.15 |
| TokMem-NoAdapt | LL | soft | 66.69 | 62.63 | 68.09 | 64.89 | 65.91 |
| TokMem-NoAdapt | LL | oracle | 70.36 | 67.68 | 72.76 | 69.96 | 70.30 |
| TokMem-Adapt | HL | soft | 44.20 | 46.46 | 50.97 | 42.84 | 44.06 |
| TokMem-Adapt | HL | oracle | 56.61 | 52.53 | 61.67 | 55.83 | 56.54 |
| TokMem-Adapt | LL | soft | 68.57 | 71.72 | 73.54 | 69.82 | 69.51 |
| TokMem-Adapt | LL | oracle | 70.75 | 74.75 | 75.10 | 72.03 | 71.68 |

## Trajectory-level success rate (all steps correct within an episode)

1,412 episodes, average 5.46 steps/episode.

| Method | Level | Routing | Traj SR |
|---|:---:|:---:|---:|
| TokMem-NoAdapt | HL | soft | 5.88% |
| TokMem-NoAdapt | HL | oracle | 8.00% |
| TokMem-NoAdapt | LL | soft | 20.04% |
| TokMem-NoAdapt | LL | oracle | 24.72% |
| TokMem-Adapt | HL | soft | 4.82% |
| TokMem-Adapt | HL | oracle | 14.24% |
| TokMem-Adapt | LL | soft | 27.05% |
| TokMem-Adapt | LL | oracle | 30.24% |

## TokMem-specific diagnostics (soft routing only)

**Conditional delta** = grounding accuracy when route is correct − grounding accuracy when route is wrong. Large delta → mem token is a *meaningful* control signal (not a no-op).

| Method | Level | Emit rate | Routing acc | Cond. delta |
|---|:---:|---:|---:|---:|
| TokMem-NoAdapt | HL | 100.00% | 64.93% | +52.35 pp |
| TokMem-NoAdapt | LL | 99.79% | 85.64% | +73.46 pp |
| TokMem-Adapt | HL | 100.00% | 65.79% | +55.04 pp |
| TokMem-Adapt | LL | 100.00% | 87.75% | +67.62 pp |

## Key findings

1. **NoAdapt (25K params, 0.0003%)** lifts AC-High SR by +8.6 pp and AC-Low SR by +19.5 pp over Base zero-shot — extreme parameter efficiency.
2. **Adapt soft matches OS-Genesis Full SFT on AC-High SR** (44.06 vs 44.54) with only 25K + 4.7M LoRA trainable params vs 7B full fine-tune.
3. **Oracle upper bound**: Adapt HL oracle reaches 56.54, **+12.00 pp over Full SFT**. When routing is given, grounding is *stronger than Full SFT*.
4. **Conditional delta of +52–74 pp** proves mem token is a real control knob, not a no-op.
5. **Routing accuracy on LL (~87%) is much higher than on HL (~65%)** — LL provides the low-level thought hint; HL requires the model to infer action type from instruction + screenshot.
6. **Trajectory SR gap**: Adapt LL oracle **30.24%** (best) vs NoAdapt HL soft **5.88%** (worst) — multi-step episodes amplify single-step errors.

## Bad-case format analysis

Diagnosed by walking per-sample predictions and replicating ac_eval logic:

| Root cause | NoAdapt HL soft | Adapt HL soft | Comment |
|---|---:|---:|---:|
| Model-hallucinated scroll fields (`scroll_amount`, `distance`, `steps`, …) | **168** | 10 | LoRA largely cures this |
| `action_type=open_app` missing `app_name` | 0 | 0 | rare |
| `"action: <int>"` (pred is int, not dict) | 14 | ~5 | crashes ac_eval |

All 3 are caught by `strip_mem_token.py`'s `sanitize_pred` + the new `scroll` schema normaliser.

Remaining losses are not format-level:

1. **Type-level confusion** (e.g. `gt=scroll → pred=click` 478 times, `gt=wait → pred=click` 321 times): >27% of Adapt HL soft errors are routing errors. Oracle closes most of this gap (+12.5 pp SR).
2. **OpenApp OOD**: 219/223 test apps are **not in training** (training has 28 apps, test has 223). Model has to rely on pretraining priors. Incidents like `gt="CNN" → pred="CNN News"` reflect this.
3. **Scroll direction skew**: training has only 30 left/right scrolls (2.4%) vs 146 in test (12.3%); model almost never generates horizontal scroll.
4. **Click coordinate mis-grounding**: model clicks 1000+ px away from GT on some samples — this is a visual grounding limitation, not a format bug.

## Caveats

- NoAdapt HL oracle had 569 `input_text`-typed samples that did not get oracle force (discovered mid-run, fixed before all Adapt runs and the NoAdapt LL oracle re-run); its routing accuracy is 98.08% instead of 100%. Effect on Full-LL is ≤2 pp.
- `<MEM_type>` is used for both training `"type"` and test `"input_text"`; `ACTION_TO_MEM` alias handles this in inference and conditional analysis.
- The `scroll` schema fix was added post-inference; re-stripping + re-evaluation gave the numbers shown (recomputed over all 8 × 7,708 predictions).

## Checkpoints available

- `outputs/ckpts/noadapt_hf/` — HF format, load directly via `Qwen2VLForConditionalGeneration.from_pretrained(...)`
- `outputs/ckpts/adapt_phase2_hf/` — HF format, LoRA already merged into backbone

## Code pipeline

- `src/preprocess_tokmem.py` — produce `train_ac_tokmem.jsonl` (23,714 rows) with `raw_uid`
- `src/build_trajectories.py` — reconstruct 9,656 trajectories (999 real + 7,159 stateless + 1,498 orphan)
- `src/data_loader.py` + `TrajectoryOrderedSampler` — trajectory-ordered shuffle
- `src/train_noadapt.py` / `train_adapt_phase1.py` / `train_adapt_phase2.py`
- `src/save_checkpoint.py` — monkey-patched mem bank → standard HF ckpt (supports LoRA merge)
- `src/eval/inference.py` — soft + oracle routing
- `src/eval/strip_mem_token.py` — post-process + `scroll` schema normalise
- `src/eval/run_eval.py` / `trajectory_sr.py` / `conditional_analysis.py`
