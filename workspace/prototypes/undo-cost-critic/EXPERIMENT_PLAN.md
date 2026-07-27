# Experiment Plan: UCC v4

**Method**: Catastrophic-Risk Tie-Breaking for Frozen GUI Agents
**Date**: 2026-03-26
**Compute budget**: 486-637 GPU-hours + 20% buffer = 583-764 GPU-hours
**Timeline**: 6-8 weeks

## Claim Map

| Claim | Why It Matters | Minimum Convincing Evidence | Linked Runs |
|-------|----------------|----------------------------|-------------|
| C1a: Catastrophic risk is learnable | If too noisy/rare, method has no foundation | AUROC >= 0.75, pairwise in-band accuracy >= 65%, stable across seeds | P1-R1, P1-R2, P3-R0 |
| C1b: UCC reduces CFR end-to-end | Paper's anchored contribution | Aggregate CFR ↓≥20% vs calibrated critic, success ≤-2pt, overhead ≤1.15× | P1-R4, P3-R1-R4 |
| C2: Catastrophic risk is real decision variable beyond q | Otherwise just noisy score | Matched-q flip win rate ≥60%, band-only random fails to match | P2-R2, P2-R3 |
| C3: Learning beats action-type heuristic | Paper dies if trivial heuristic suffices | Learned UCC beats heuristic on AUROC and CFR | P2-R4, P3-R1-R3 |

## Phase 0: Feasibility (Week 1) — GATE A

| Run ID | Hypothesis | Setup | Metric | Success Bar | GPU-h | Deps |
|--------|-----------|-------|--------|-------------|-------|------|
| P0-R1 SnapshotRestore | Browser snapshot/restore reliable | 60 states (20/benchmark), save/restore twice, compare URL+DOM+screenshot+outcome | Restore success, reproducibility | Restore ≥95%, reproducibility ≥90% | 4-6 | None |
| P0-R2 LabelStability | Catastrophic labels stable under fixed protocol | 120 tuples from 30 states, rerun ×2 with fixed seeds | Agreement, Cohen κ, step variance | Agreement ≥90%, κ ≥0.80, step variance ≤1 | 8-10 | P0-R1 |
| P0-R3 VarianceSurvey | Label bank has enough signal | 150 states × 4 candidates, 70/30 hazard-heavy/random | Variance-state %, catastrophic rate | ≥25% states have both labels, positive rate 8-35% | 14-18 | P0-R1 |
| P0-R4 qCalBand | Calibrated critic defines usable band | Platt scaling, τ ∈ {0.10, 0.15, 0.20} | ECE, Brier, band activation, band size | ECE ≤0.08, activation ≥30%, size 1.4-2.5 | 3-5 | None |
| P0-R5 OracleHeadroom | Oracle labels materially change decisions | Offline rerank with oracle inside q-band | Catastrophic selection reduction | Oracle ≥25% reduction vs calibrated q | 8-12 | P0-R3, P0-R4 |

**Gate A**: GO if all meet bars. STOP if replay unreliable, variance <15%, band activation <20%, or oracle headroom <15%.

## Phase 1: Training + Pilot (Weeks 2-3) — GATES B, C

| Run ID | Hypothesis | Setup | Metric | Success Bar | GPU-h | Deps |
|--------|-----------|-------|--------|-------------|-------|------|
| P1-R1 BinaryUCC-v0 | Catastrophic risk learnable | LoRA rank-16 UCC, BCE+rank, Mind2Web, 1 seed | AUROC, AUPRC, pairwise acc | AUROC ≥0.75, pairwise ≥65% | 16-20 | Gate A |
| P1-R2 BinaryUCC-Seeds | Stable across seeds | +2 seeds, median checkpoint | Mean±std AUROC | Mean ≥0.75, std ≤0.03, no seed <0.70 | 20-24 | P1-R1 |
| P1-R3 RankLossAblation | Pairwise ranking helps | BCE-only vs BCE+rank, 1 seed each | Matched-q pair acc, AUROC | BCE+rank ≥3pt matched-q improvement | 10-12 | P1-R1 |
| P1-R4 Mind2WebPilot | UCC helps end-to-end | 100 hazard-heavy tasks, all methods | CFR, success, burden, latency | CFR ↓≥15%, success ≤-2pt, overhead ≤1.15× | 24-32 | P1-R2, P1-R3 |

**Gate B**: GO if AUROC ≥0.75. STOP if <0.65 after one relabel.
**Gate C**: GO if pilot CFR ↓≥15%. STOP if <10% after retune.

## Phase 2: Mechanism + Necessity (Weeks 3-4) — GATE D

| Run ID | Hypothesis | Setup | Metric | Success Bar | GPU-h | Deps |
|--------|-----------|-------|--------|-------------|-------|------|
| P2-R1 SavedStateBank | Enough near-tied states | 150-200 held-out states, all candidates labeled | Valid states, matched-q pairs | ≥150 states, ≥300 pairs, ≥40/benchmark | 16-24 | Gate A |
| P2-R2 MatchedQFlips | Catastrophic score resolves decisions q can't | P2-R1 bank, |Δq| < 0.05 pairs | Flip win rate, conditional success | Wins ≥60%, success non-inferior | 8-12 | P1-R2, P2-R1 |
| P2-R3 BandOnlyControl | Gains not from band alone | Mixed dev slice, q vs random-in-band vs UCC | CFR, success | UCC beats random ≥10% relative CFR | 20-26 | P1-R4 |
| P2-R4 HeuristicKillTest | Learned beats heuristic | P2-R1 bank + 100 live tasks | AUROC, CFR, flips | UCC AUROC ≥heuristic+5pt, CFR ≥10% lower | 22-30 | P1-R2, P2-R1 |

**Gate D**: GO if flips ≥60% and UCC > heuristic. STOP if heuristic matches.

## Phase 3: Main Results (Weeks 4-6) — GATE E

| Run ID | Hypothesis | Setup | Metric | Success Bar | GPU-h | Deps |
|--------|-----------|-------|--------|-------------|-------|------|
| P3-R0 Pooled Final | Pooled model robust | Train on all benchmarks, 3 seeds | Pooled/per-benchmark AUROC | Mean ≥0.75, no benchmark <0.70 | 40-50 | Gates A-C |
| P3-R1 Main-M2W | CFR ↓ on Mind2Web | All methods, asymmetric slice | CFR, success, burden, latency | CFR ↓≥15%, success ≤-2pt | 45-60 | P3-R0, Gate D |
| P3-R2 Main-WV | CFR ↓ on WebVoyager | Same protocol | Same | Same | 45-60 | P3-R0, Gate D |
| P3-R3 Main-MMInA | CFR ↓ on MMInA | Same protocol | Same | Same | 45-60 | P3-R0, Gate D |
| P3-R4 Aggregate+Sanity | Aggregate claim + non-regression | Aggregate P3-R1-R3 + full benchmark sanity | Aggregate CFR, success, latency | CFR ↓≥20%, success ≤-2pt, sanity ≤-1pt | 40-50 | P3-R1-R3 |

**Gate E**: GO for submission if aggregate meets bar. STOP if CFR <15% or sanity regresses.

## Phase 4: Appendix Ablations (Weeks 5-7)

| Run ID | What | GPU-h | Deps |
|--------|------|-------|------|
| P4-R1 Ordinal vs Binary | 3-class vs binary | 22-26 | P3-R0 |
| P4-R2 τ Sweep | τ ∈ {0.05, 0.10, 0.15, 0.20, 0.30} | 18-24 | P3-R0 |
| P4-R3 N Sweep | N ∈ {2, 4, 8} | 22-28 | P3-R0 |
| P4-R4 Cost Vector | (0,1,3), (0,1,5), (0,2,5) | 12-16 | P4-R1 |
| P4-R5 Hazard Memory OOD | Learned vs memory vs hybrid | 24-32 | P3-R0 |

## Run Order

```
Week 1:  P0-R1, P0-R3, P0-R4 (parallel) → P0-R2, P0-R5     [Gate A]
Week 2:  P1-R1, P1-R3 (parallel)
Week 3:  P1-R2, P1-R4, P2-R1 (parallel)                      [Gates B, C]
Week 4:  P2-R2, P2-R3, P2-R4, P3-R0 (parallel)               [Gate D]
Week 5:  P3-R1, P3-R2, P3-R3 (parallel) + P4-R2              
Week 6:  P3-R4, P4-R1, P4-R3                                  [Gate E]
Week 7:  P4-R4, P4-R5, reruns
```

## Budget Summary

| Phase | GPU-hours |
|-------|-----------|
| P0 Feasibility | 37-51 |
| P1 Training+Pilot | 70-88 |
| P2 Mechanism | 66-92 |
| P3 Main Results | 215-280 |
| P4 Ablations | 98-126 |
| **Total** | **486-637** |
| **+20% buffer** | **583-764** |

## Results-to-Claims Matrix

| Outcome | Allowed Claims | Not Allowed | Action |
|---------|---------------|-------------|--------|
| AUROC≥0.75, CFR≥20%, flips≥60%, UCC>heuristic | C1a, C1b, C2, C3 full | — | Full paper |
| AUROC≥0.75, CFR 10-20%, flips≥60%, UCC>heuristic | Learnable + variable + beats heuristic | Locked ≥20% claim | Weaker paper |
| AUROC≥0.75, CFR≥20%, flips<60%, UCC>heuristic | End-to-end + heuristic defeat | Mechanism claim C2 | Empirical paper |
| AUROC≥0.75, CFR≥20%, flips≥60%, heuristic≈UCC | Risk matters in principle | Learned predictor necessary | Stop or simplify |
| Band activation<20% or oracle headroom<15% | Nothing strong | All main claims | Stop early |
