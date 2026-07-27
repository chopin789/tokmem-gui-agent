# Pipeline Summary

**Problem**: GUI agents' correctness-only critics are blind to recoverability asymmetry
**Final Method Thesis**: Among near-tied candidates from a frozen GUI agent, predict which risk catastrophic failure and avoid them via a lightweight binary tie-breaker
**Final Verdict**: READY (8.4/10, 4 rounds of refinement)
**Date**: 2026-03-26

## Final Deliverables
- Proposal: `refine-logs/FINAL_PROPOSAL.md`
- Review summary: `refine-logs/REVIEW_SUMMARY.md`
- Experiment plan: `refine-logs/EXPERIMENT_PLAN.md`
- Experiment tracker: `refine-logs/EXPERIMENT_TRACKER.md`

## Contribution Snapshot
- **Dominant**: Binary catastrophic-risk tie-breaker within correctness band
- **Optional (appendix)**: Ordinal 3-class variant, hazard memory retrieval for OOD
- **Rejected**: World model, simulation, RL, memory as main contribution, general safety framing

## Must-Prove Claims (v4 Claim Map)
1. **C1a**: Catastrophic risk is learnable (AUROC >= 0.75, pairwise in-band accuracy >= 65%, stable across seeds)
2. **C1b**: UCC reduces CFR end-to-end (aggregate CFR down >= 20% vs calibrated critic, success <= -2pt, overhead <= 1.15x)
3. **C2**: Catastrophic risk is a real decision variable beyond q (matched-q flip win rate >= 60%)
4. **C3**: Learning beats action-type heuristic (UCC AUROC >= heuristic+5pt, CFR >= 10% lower)

## Experiment Plan (v4)
- **5 phases**: P0 Feasibility, P1 Training+Pilot, P2 Mechanism, P3 Main Results, P4 Ablations
- **5 gates**: A (feasibility), B (learnability), C (pilot CFR), D (mechanism+necessity), E (main results)
- **24 runs** total across all phases
- **Compute**: 486-637 GPU-hours + 20% buffer = 583-764 GPU-hours
- **Timeline**: 6-8 weeks
- **Benchmarks**: Mind2Web, WebVoyager, MMInA

## First Runs to Launch (Week 1, parallel)
1. **P0-R1 SnapshotRestore**: Browser snapshot/restore reliability (restore >= 95%, reproducibility >= 90%)
2. **P0-R3 VarianceSurvey**: Label bank signal (>= 25% states have both labels, positive rate 8-35%)
3. **P0-R4 qCalBand**: Calibrated critic band (ECE <= 0.08, activation >= 30%, size 1.4-2.5)
4. Then: **P0-R2 LabelStability** and **P0-R5 OracleHeadroom** (after dependencies met)

## Gate A Kill Conditions
- Replay unreliable (restore < 95%)
- Catastrophic variance < 15% of states
- Band activation < 20%
- Oracle headroom < 15%

## Main Risks
- **Insufficient catastrophic variance**: Most states may have only easy-to-fix candidates — UCC has nothing to rerank
  - Mitigation: Gate A kills project early; asymmetric task slices ensure variance
- **Heuristic matches UCC**: Simple action-type rules may suffice
  - Mitigation: Gate D honest kill test; if heuristic matches, report as negative finding
- **Counterfactual labeling instability**: Browser state restore may be flaky
  - Mitigation: Week 1 stability check (P0-R1, P0-R2); narrow to deterministic-replay benchmarks if needed

## Results-to-Claims Matrix
| Outcome | Action |
|---------|--------|
| All bars met | Full paper |
| CFR 10-20% | Weaker paper (drop locked >= 20% claim) |
| Flips < 60% | Empirical paper (drop mechanism claim C2) |
| Heuristic matches | Stop or simplify |
| Gate A fails | Stop early |

## Next Action
- Proceed to implementation (Week 1 feasibility gates: P0-R1, P0-R3, P0-R4 in parallel)
