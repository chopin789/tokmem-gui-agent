# Experiment Tracker: UCC v4

**Last updated**: 2026-03-26
**Overall status**: Phase 0 (not started)

## Status Legend
- TODO: Not started
- RUNNING: In progress
- DONE: Completed, meets bar
- FAIL: Completed, below bar
- BLOCKED: Waiting on dependency
- SKIP: Skipped (gate failed or not needed)

## Phase 0: Feasibility — GATE A

| Run ID | Name | Priority | Status | Gate | Deps | GPU-h (est) | GPU-h (actual) | Result | Notes |
|--------|------|----------|--------|------|------|-------------|----------------|--------|-------|
| P0-R1 | SnapshotRestore | P0 | TODO | A | None | 4-6 | — | — | Week 1, parallel with P0-R3/R4 |
| P0-R2 | LabelStability | P0 | TODO | A | P0-R1 | 8-10 | — | — | After P0-R1 passes |
| P0-R3 | VarianceSurvey | P0 | TODO | A | P0-R1 | 14-18 | — | — | Week 1, parallel with P0-R1/R4 |
| P0-R4 | qCalBand | P0 | TODO | A | None | 3-5 | — | — | Week 1, parallel with P0-R1/R3 |
| P0-R5 | OracleHeadroom | P0 | TODO | A | P0-R3, P0-R4 | 8-12 | — | — | After P0-R3 and P0-R4 pass |

**Gate A decision**: — (pending)

## Phase 1: Training + Pilot — GATES B, C

| Run ID | Name | Priority | Status | Gate | Deps | GPU-h (est) | GPU-h (actual) | Result | Notes |
|--------|------|----------|--------|------|------|-------------|----------------|--------|-------|
| P1-R1 | BinaryUCC-v0 | P1 | TODO | B | Gate A | 16-20 | — | — | First training run |
| P1-R2 | BinaryUCC-Seeds | P1 | TODO | B | P1-R1 | 20-24 | — | — | Stability check |
| P1-R3 | RankLossAblation | P1 | TODO | — | P1-R1 | 10-12 | — | — | Loss function ablation |
| P1-R4 | Mind2WebPilot | P1 | TODO | C | P1-R2, P1-R3 | 24-32 | — | — | First end-to-end test |

**Gate B decision**: — (pending)
**Gate C decision**: — (pending)

## Phase 2: Mechanism + Necessity — GATE D

| Run ID | Name | Priority | Status | Gate | Deps | GPU-h (est) | GPU-h (actual) | Result | Notes |
|--------|------|----------|--------|------|------|-------------|----------------|--------|-------|
| P2-R1 | SavedStateBank | P2 | TODO | — | Gate A | 16-24 | — | — | Matched-q pair construction |
| P2-R2 | MatchedQFlips | P2 | TODO | D | P1-R2, P2-R1 | 8-12 | — | — | Claim C2 evidence |
| P2-R3 | BandOnlyControl | P2 | TODO | D | P1-R4 | 20-26 | — | — | Band-only baseline |
| P2-R4 | HeuristicKillTest | P2 | TODO | D | P1-R2, P2-R1 | 22-30 | — | — | Claim C3 evidence |

**Gate D decision**: — (pending)

## Phase 3: Main Results — GATE E

| Run ID | Name | Priority | Status | Gate | Deps | GPU-h (est) | GPU-h (actual) | Result | Notes |
|--------|------|----------|--------|------|------|-------------|----------------|--------|-------|
| P3-R0 | Pooled Final | P3 | TODO | — | Gates A-C | 40-50 | — | — | Pooled model training |
| P3-R1 | Main-M2W | P3 | TODO | E | P3-R0, Gate D | 45-60 | — | — | Mind2Web main results |
| P3-R2 | Main-WV | P3 | TODO | E | P3-R0, Gate D | 45-60 | — | — | WebVoyager main results |
| P3-R3 | Main-MMInA | P3 | TODO | E | P3-R0, Gate D | 45-60 | — | — | MMInA main results |
| P3-R4 | Aggregate+Sanity | P3 | TODO | E | P3-R1-R3 | 40-50 | — | — | Final aggregate claim |

**Gate E decision**: — (pending)

## Phase 4: Appendix Ablations

| Run ID | Name | Priority | Status | Gate | Deps | GPU-h (est) | GPU-h (actual) | Result | Notes |
|--------|------|----------|--------|------|------|-------------|----------------|--------|-------|
| P4-R1 | Ordinal vs Binary | P4 | TODO | — | P3-R0 | 22-26 | — | — | 3-class variant |
| P4-R2 | τ Sweep | P4 | TODO | — | P3-R0 | 18-24 | — | — | Band threshold sweep |
| P4-R3 | N Sweep | P4 | TODO | — | P3-R0 | 22-28 | — | — | Candidate count sweep |
| P4-R4 | Cost Vector | P4 | TODO | — | P4-R1 | 12-16 | — | — | Cost weighting ablation |
| P4-R5 | Hazard Memory OOD | P4 | TODO | — | P3-R0 | 24-32 | — | — | Memory retrieval for OOD |

## Budget Tracking

| Phase | Estimated GPU-h | Actual GPU-h | Status |
|-------|----------------|--------------|--------|
| P0 Feasibility | 37-51 | 0 | TODO |
| P1 Training+Pilot | 70-88 | 0 | TODO |
| P2 Mechanism | 66-92 | 0 | TODO |
| P3 Main Results | 215-280 | 0 | TODO |
| P4 Ablations | 98-126 | 0 | TODO |
| **Total** | **486-637** | **0** | — |
| **+20% buffer** | **583-764** | — | — |

## Claims Status

| Claim | Required Evidence | Current Status | Supported? |
|-------|-------------------|----------------|------------|
| C1a: Catastrophic risk is learnable | AUROC ≥0.75, pairwise ≥65%, stable seeds | No data | — |
| C1b: UCC reduces CFR end-to-end | Aggregate CFR ↓≥20%, success ≤-2pt | No data | — |
| C2: Real decision variable beyond q | Matched-q flip win rate ≥60% | No data | — |
| C3: Learning beats heuristic | UCC AUROC ≥heuristic+5pt, CFR ≥10% lower | No data | — |

## Decision Log

| Date | Decision | Rationale |
|------|----------|-----------|
| 2026-03-26 | Plan finalized (v4) | 4 rounds of refinement complete |
| — | — | — |
