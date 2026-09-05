# CUMA 2,000-State Learnability Stop Report

**Date:** 2026-08-15  
**Decision:** stop controller iteration at the substantive-failure boundary;
preserve the mechanism result and reject the current realization claim.

## What survived scaling

The frozen intervention environment contains 2,000 AndroidControl states from
376 episodes. Every state has aligned outcomes for `0`, `P`, `E`, and all nine
positive-gain joint branches. The newly added states 1000--1999 are harder for
the procedural source, but both non-procedural mechanisms remain measurable.

| Quantity | Full 2,000 | New states 1000--1999 |
|---|---:|---:|
| Fixed `0 / P / E` success | 13.35 / 48.15 / 16.75% | -- / 45.50 / 16.20% |
| Atomic oracle `{0,P,E}` | 53.85% | 51.30% |
| Full oracle `{0,P,E,J*}` | 55.65% | 52.20% |
| E increment over `{0,P}` | +2.75 pp, 55 states, CI `[2.05,3.50]` | +2.50 pp, 25 states, CI `[1.60,3.50]` |
| J increment over atomic oracle | +1.80 pp, 36 states, CI `[1.25,2.40]` | +0.90 pp, 9 states, CI `[0.40,1.50]` |
| Strict joint synergy | 3.20%, 64 states | 2.80%, 28 states |
| Fixed `(1,1)` / J* success | 4.60 / 13.45% | 3.70 / 12.10% |

The J increment is smaller on the new half than the old half, but remains
strictly positive and its confidence interval excludes zero. Therefore the
evidence does not falsify episodic complementarity, compositional headroom, or
the need for state-conditioned gains.

## What failed to scale

The primary controller uses five episode-disjoint outer folds, a separate
calibration fold, three training folds, three random seeds, proposal-conditioned
descriptors, realized-J targets, and null-relative held-out risk calibration.

| System | Success | Delta vs fixed P (episode-cluster 95% CI) | Harm vs 0 | Exact harm vs 0 | Mean selections `[0,P,E,J]` |
|---|---:|---:|---:|---:|---:|
| Fixed P | 48.15% | 0 | 5.25% | 2.95% | `[0,2000,0,0]` |
| Null-relative CUMA | 48.77 +/- 0.13% | +0.62 pp `[-0.30,+1.53]` | 1.65% | 1.20% | `[88.7,1774.7,123.7,13.0]` |
| P-reference diagnostic | 48.47 +/- 0.10% | +0.32 pp `[-0.16,+0.79]` | 4.08% | 2.32% | `[21.3,1949.0,28.0,1.7]` |

The success gains remain unresolved. More importantly, source-conditioned
decomposition shows that neither calibration convention learns the intended
E/J switches.

| Variant / seed | `0` net vs P | E net vs P | J net vs P | Total net successes |
|---|---:|---:|---:|---:|
| Null-relative / 1 | +22 | -10 | -2 | +10 |
| Null-relative / 2 | +26 | -14 | 0 | +12 |
| Null-relative / 3 | +21 | -4 | -2 | +15 |
| P-reference / 1 | +8 | -5 | +1 | +4 |
| P-reference / 2 | +7 | 0 | 0 | +7 |
| P-reference / 3 | +10 | -3 | +1 | +8 |

For the P-reference diagnostic, E is selected only `32/24/28` times and J only
`1/0/4` times. Its entire mean gain is again explained by null rejection plus
two isolated J wins; E contributes `-8` net successes across seeds. The
null-relative primary switches more often, but E and J together contribute
`-32` net successes across seeds. This is not merely a wide confidence interval
on a positive multi-source result: the learned non-procedural switches have the
wrong realized sign.

## Stop decision

The following statements are separated rather than jointly weakened:

1. **Mechanism claim retained:** controlled branches prove that E has unique
   utility and J has additional, state-conditioned compositional utility under
   the frozen policy.
2. **Current learnability claim rejected:** the present descriptor, ordinal
   objective, gain head, and scalar held-out calibrator do not recover that E/J
   utility out of fold.
3. **Paper readiness:** the current implementation is not an ICLR-level CUMA
   method result. A safety/abstention result dominated by `P -> 0` switches is
   insufficient for the proposed heterogeneous arbitration thesis.

This satisfies the requested stopping condition. No further threshold,
loss-weight, gain-head, or calibration variants should be selected on this
2,000-state test cache. Resuming the project requires a new registered learning
design and a fresh evaluation partition, not additional test-guided tuning.

## Reproducible artifacts

- Frozen environment: `artifacts/manifests/frozen_environment_r020_2000.json`
- Full aligned cache: `artifacts/r020/ac_high_0PEJ_lattice_full2000.jsonl`
- Full oracle report: `artifacts/r020/ac_high_0PEJ_lattice_full2000_oracle.json`
- New-half oracle report: `artifacts/r020/ac_high_0PEJ_lattice_new1000_oracle.json`
- Descriptor artifact: `artifacts/r020/ac_high_controller_descriptors_proposal_2000.pt`
- Null-relative controller: `artifacts/r020/controller_oof_proposal_2000_v1semantic_closure/cuma_report.json`
- P-reference diagnostic: `artifacts/r020/controller_oof_proposal_2000_v2reference_relative/cuma_reference_report.json`
- Matched bootstrap analysis: `artifacts/r020/controller_2000_matched_analysis.json`
- Source decomposition: `artifacts/r020/controller_2000_source_decomposition.json`

Environment digest:
`0077b367829317c43cf64808b50f0bcef3081969767210282d1403714b62e99c`.
Intervention digest:
`42930eaa5200c8541e31204a088fc590ba19681d233bffbf71334b8ea0de3f56`.
