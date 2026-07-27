# Experiment Plan — MemoryGate-CMAE

**Date**: 2026-04-28
**Deadline**: ARR 2026 May cycle, **2026-05-25 11:59 PM AoE** (27 days from start).
**Compute**: 4 × H800 (single node, 80 GB HBM each, NVLink).
**Backbone**: **Qwen3-VL-4B-Instruct** (local at `/gfs/space/private/xb/gui-agent/workspace/models/Qwen3-VL-4B-Instruct`). 4B params, 262K context, bfloat16. No fallback needed (already 4B).

---

## Claims to Prove

| # | Claim | Evidence required |
|---|---|---|
| **C1** | RL-trained typed memory actions causally improve multimodal long-horizon language understanding by GUI agents under fixed memory budget. | Killer 4-way: RL+CMAE > CoMEM-supervised by ≥ 5 abs pts on AndroTMem-Bench memory-critical eval. |
| **C1'** (specificity, **must-do**) | The improvement is causal in the *content of what was written*, not in any input perturbation. | Slot-drop specificity: drop-actual-write loses ≥ 6 abs pts; drop-random and swap-actual-with-other-trajectory lose < 3 abs pts. |
| **C2** | CMAE provides a real algorithmic contribution beyond standard GRPO. | RL+CMAE > RL-no-CMAE by ≥ 3 abs pts; **AND** sham-CMAE ablation: CMAE > sham > extra-rollout-baseline. |
| **C3** | The gain is not just "more compute / more rollouts." | Compute-matched control: RL-no-CMAE with matched extra rollouts ≤ RL+CMAE − 2 pts. |
| **C3'** (necessity vs long context, **must-do**) | Learned memory beats raw context expansion in the budget-constrained regime. | Token-budget frontier: at ≤ 16K context-token budget, RL+CMAE ≥ full-replay; at > 64K, full-replay catches up but RL+CMAE does not regress. |
| **C4** (NLP-flavored, **must-do**) | The gains correspond to identifiable long-horizon multimodal language understanding phenomena. | Phenomenon-tagged eval: RL+CMAE outperforms baselines by larger margin on ≥ 3 of {entity_carryover, constraint_carryover, cross_app_reference, deferred_argument_binding, plan_resumption} categories. |
| **C5** (nice-to-have, lower priority) | CMAE has empirically lower variance than naive independent counterfactual rollouts. | Variance comparison of `Â_CMAE` vs uncoupled estimator on 100 saved states. |
| ~~C-OOD~~ | ~~Memory-action policy generalizes to MemGUI-Bench cross-spatial.~~ | **Cut**: lower priority than C1', C3', C4 per IDEA_DEEPER.md GPT-5.4 review. Mention as future work. |

C1 + C1' + C2 + C3 + C3' + C4 = the paper. C5 is appendix-level.

C1 + C2 together = the paper. C3 buttresses C1/C2 against the "more compute" objection. C4 is the OOD booster. C5 is the theorem-lite empirical companion.

## Run Order (priority and decision gates)

**Major change post-IDEA_DEEPER.md (4/28 evening)**: Cut OOD transfer (Block 7); add three game-changers (slot-drop specificity, token-budget frontier, phenomenon-tagged eval). Phenomenon annotation starts on D5 in parallel with infra (no GPU needed).

| Order | Block | Claim | Days | Gate |
|---|---|---|---|---|
| **1** | Infra: AndroTMem-Bench harness + Qwen3-VL-4B inference + Q-Former + GRPO loop + SFT warm-start | — | D1-D5 | Throughput ≥ 0.10 step/s; if not, reduce max_steps_per_episode 32→24. |
| **1.5** | **NEW** Phenomenon annotation: 60-100 eval tasks tagged across {entity_carryover, constraint_carryover, cross_app_reference, deferred_argument_binding, plan_resumption} | C4 prep | D5-D7 (parallel, CPU only) | All eval tasks tagged before D11. |
| **2** | Pilot: 3-arm × 96-task dev split (CoMEM-supervised / RL-no-CMAE / RL+CMAE) | C1 partial, C2 partial | D6-D11 | Green/Yellow/Red decision (see § Pilot Decision). |
| **3** | **UPGRADED** Slot-drop specificity test on all 3 arms × {drop-actual / drop-random / swap-actual / drop-padding} | C1' (causal specificity) | D11-D13 | drop-actual loss > drop-random loss by ≥ 3 abs pts on RL+CMAE arm; else C1' fails. |
| **4** | Main run: scale 3-arm to 240 train / 80 eval split + add full-replay arm | C1, C2 | D13-D18 | Reproduce pilot deltas at scale. |
| **5** | Sham-CMAE ablation (true-CMAE vs sham-mask vs extra-rollout) | C2 | D17-D19 (parallel) | CMAE > sham > extra-rollout. |
| **6** | Compute-matched control | C3 | D19-D20 | If matched > RL+CMAE: reframe paper. |
| **7** | **NEW** Token-budget frontier: 4 arms × {1K, 4K, 16K, 64K, 256K} context budget on best checkpoints | C3' (necessity vs long context) | D19-D21 | At ≤ 16K, RL+CMAE ≥ full-replay; at > 64K, RL+CMAE doesn't regress > 2 pts. |
| **8** | **NEW** Phenomenon-tagged eval: re-eval all arms with phenomenon labels; report category-wise gains | C4 (NLP-flavored) | D20-D22 | RL+CMAE wins on ≥ 3/5 phenomenon categories. |
| **9** | Branch-coupling validity diagnostic (CRN remains coupled for how many steps?) | theorem-lite | D22 | Empirical companion to appendix proposition. |
| **10** | Variance ablation (coupled vs uncoupled CMAE) | C5 | D22 | Background; small overhead. |
| ~~**OLD-7**~~ | ~~OOD transfer to MemGUI-Bench~~ | ~~C-OOD~~ | ~~CUT~~ | per IDEA_DEEPER.md analysis: lower priority than C1'/C3'/C4. |
| ~~**OLD-9**~~ | ~~Memory-budget K-sweep~~ | ~~analysis~~ | ~~CUT~~ | If time, only K=8 vs K=16 in appendix. |
| **11** | Paper writing (start in parallel from D17) — **with NLP-flavored framing** | — | D17-D27 | 5/25 AoE submission. |
| **12** | **NEW** Framing rewrite pass on title/abstract/related work: shift from "RL paper" → "multimodal note-taking under bandwidth limits" | venue-fit | D24-D25 | Sentence-level audit: count of "RL/policy/GRPO" in abstract reduced; "note-taking / structured memory / discourse state / phenomenon" added. |

## Daily GPU Allocation (4 × H800)

The 4 GPUs are partitioned per task. Bracketed numbers are GPU-days.

```
Day 1   [GPU0..3] Setup environment, vLLM, AndroTMem-Bench harness checkout. Smoke-test Qwen3-VL-4B inference. (4)
Day 2   [GPU0..3] LoRA + Q-Former scaffold; GRPO loop sketch. (4)
Day 3   [GPU0..3] Throughput benchmark Qwen3-VL-4B + LoRA + rollout on multimodal long context. (4)
Day 4   [GPU0..3] Curate AndroTMem-Bench memory-critical 96-task split. Annotate 2k SFT demos. (4)
Day 5   [GPU0..3] SFT warm-start: full-attention LoRA fine-tune, 1 epoch. (~4 hrs × 1 = 4 GPU-hr; rest of day = infra)

Day 6   [GPU0,1] CoMEM-supervised baseline training. (~2 days for one arm; 16 GPU-day total)
Day 6   [GPU2,3] RL-no-CMAE training arm. (~3 days; 24 GPU-day total → start now, finish D9)
Day 7   [GPU0,1] CoMEM continues.
Day 7   [GPU2,3] RL-no-CMAE continues.
Day 8   [GPU0,1] CoMEM finishes; eval pass on 24-task slice.
Day 8   [GPU2,3] RL-no-CMAE continues.
Day 9   [GPU0,1] RL+CMAE training start (high cost: 2× rollouts per WRITE step).
Day 9   [GPU2,3] RL-no-CMAE finishes; eval pass.
Day 10  [GPU0..3] RL+CMAE continues. (use all 4 GPUs to speed up)
Day 11  [GPU0..3] RL+CMAE finishes; eval pass on 24-task slice.

Day 12  [GPU0..3] Slot-drop causal test on top-K successful trajectories. Fast (eval-only).
Day 12  [---]    DECISION: Green / Yellow / Red.

Day 13-18  [GPU0..3] (Green path) Main run scaled to 240 train / 80 eval. 4 arms × ~1.5 days each, parallelized.
                  D13-15: CoMEM-sup, RL-no-CMAE, RL+CMAE retrains
                  D16-18: Full-replay upper-bound arm + extra eval

Day 17-19  (parallel with D17) Sham-CMAE ablation: rerun with sham-counterfactual on 1-2 GPUs while main runs continue.
Day 19-20  Compute-matched control.
Day 20-22  OOD: MemGUI-Bench eval on best checkpoint of each arm.
Day 22     Variance ablation (lightweight, eval-mode).
Day 22-23  Memory-budget K-sweep (if on schedule).

Day 17-27  PAPER WRITING (in parallel with experiments from D17)
Day 27     Final 5/25 submission. Aim for D26 lock to keep 24h buffer.
```

## Pilot Decision Protocol (D12)

Compute on the 24-task pilot eval slice:

| Metric | Green | Yellow | Red |
|---|---|---|---|
| RL+CMAE − CoMEM-supervised | ≥ +5 abs | +2 to +5 | < +2 |
| RL+CMAE − RL-no-CMAE | ≥ +3 abs | +1 to +3 | ≤ +1 |
| Slot-drop loss on RL+CMAE | ≥ +6 abs | +3 to +6 | < +3 |
| Train stability (eval std across last 3 ckpts) | < 3 abs | 3-6 | > 6 |

**All four green** → proceed to full Run Order (Block 4+).
**All four yellow or worse** → abort full run; keep pilot results; pivot to one of:
  - "Memory-budget control study" (drop method claim, keep diagnostic)
  - Findings-level submission with current pilot evidence
  - Skip ARR May cycle; redo for ARR August
**Mixed** (some green, some red): cut the failing claim and submit the rest as a narrower paper. Specifically:
  - If C1 green but C2 red: keep "RL memory works" claim, cut CMAE.
  - If C2 green but slot-drop red: keep CMAE as a credit-assignment contribution, but reframe the paper as "credit-assignment for memory operations" without strong causal-memory framing.

## Claims-to-Results Matrix

(8 cells; see REVIEW_REPORT.md for full version. Reproduced here for reference.)

| Gap (RL+CMAE vs CoMEM) | Slot-drop | Sham vs CMAE | Allowed claim |
|---|---|---|---|
| Large | Large | CMAE > sham > none | Full paper: RL memory + CMAE method + causal evidence |
| Large | Large | CMAE ≈ sham | RL memory works; cut CMAE as headline; keep as ablation |
| Large | Small | — | Cut memory-causal claim; investigate confound; possible regularization paper |
| Small | Large | — | Diagnostics paper; modest gains over supervised |
| Zero | — | — | Pivot to dataset/protocol paper or skip cycle |

## Compute-Matched Controls (must do)

To defend against "the gain is just from more rollouts":
- **CMAE branch** uses 2× rollouts per WRITE step (factual + counterfactual).
- **Compute-matched RL-no-CMAE** uses 2× group size in standard GRPO (i.e., spends the same total rollout budget but on group-policy advantage instead of CMAE).
- We report both.

## What to Cut if Behind Schedule (in order, post-IDEA_DEEPER)

1. **Variance ablation** (Block 10) → cut first; defer to camera-ready.
2. **Branch-coupling validity diagnostic** (Block 9) → cut second; mention informally in appendix.
3. **Memory-budget K-sweep** → already cut.
4. **OOD transfer** → already cut.
5. **Full-replay upper bound arm** (Block 4 partial) → cut fifth; replace with extrapolated retrieval baseline.
6. **Phenomenon-tagged eval** (Block 8) → DO NOT CUT. This is what makes the paper EMNLP-fit.
7. **Token-budget frontier** (Block 7) → DO NOT CUT. This defends against the 262K-context attack.
8. **Slot-drop specificity** (Block 3) → DO NOT CUT. This is C1's true causal evidence.
9. **Sham-CMAE ablation** (Block 5) → DO NOT CUT. This is what makes CMAE a method, not window-dressing.
10. **Killer 4-way** (Block 4) → DO NOT CUT. This is the paper.

The three "DO NOT CUT" items added (slot-drop specificity, token-budget frontier, phenomenon-tagged eval) are explicitly reviewer-defensive: each closes a specific attack identified in `idea-stage/IDEA_DEEPER.md`.

## Code Deliverables per Phase

| Days | Deliverable |
|---|---|
| D1-D2 | `src/{env, harness, vllm_client}.py`; AndroTMem-Bench dev split loader. |
| D3 | `src/q_former.py`; LoRA wiring; throughput benchmark log. |
| D4 | `src/sft_pipeline.py`; 2k SFT demonstrations annotated. |
| D5 | `src/grpo_trainer.py`; smoke-test on 4 episodes. |
| D6 | `src/cmae.py` — branch-coupled rollout, CRN seed management. |
| D8-D11 | Pilot eval logs in `logs/pilot/` (per-arm). |
| D12 | `scripts/slot_drop.py`; pilot decision report. |
| D13-D22 | Main results in `logs/main/`. |
| D17-D27 | `paper/` LaTeX, figures, tables. |

## ARR Submission Logistics

- ARR submission deadline: **2026-05-25 11:59 PM UTC-12 (AoE)**.
- Required at submission: paper PDF (8 pages + unlimited references), title, abstract, author info (anonymized), targeted conference (must select EMNLP 2026 main, **binding**), checklist.
- Pre-submission checks: anonymity in repo links, ethics statement, reproducibility statement, compute disclosure (4×H800).
- Aim to lock D26 for last-minute polish; D27 for submission with 24h overhead.

## Post-Submission

- Reviews land typically 6-8 weeks after ARR cycle close → late July 2026.
- Rebuttal window typically 2 weeks.
- Decisions: ARR meta-review then EMNLP 2026 commitment / direct accept/reject.
- Post-acceptance: camera-ready typically Aug-Sep 2026; conference Nov 2026.

**Bookmark in the calendar.** Today is 4/28; the next 27 days are the highest-leverage period.
