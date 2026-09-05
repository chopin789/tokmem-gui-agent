# CUMA 1,000-State Controller Report

**Date:** 2026-08-15  
**Protocol:** five episode-disjoint outer folds; one held-out calibration fold;
three training folds; three seeds; frozen 1,000-state intervention cache.

## Mechanism gate

| Quantity | Full 1,000 | Independent states 500–999 |
|---|---:|---:|
| Fixed 0 / P / E success | 13.0 / 50.8 / 17.3% | 11.8 / 50.6 / 15.0% |
| Atomic oracle `{0,P,E}` | 56.4% | 54.4% |
| Full oracle `{0,P,E,J*}` | 59.0% | 57.0% |
| J-only oracle increment | +2.6 pp, 26 states | +2.6 pp, 13 states |
| Strict joint synergy | 3.4%, 34 states | 3.2%, 16 states |
| Fixed `(1,1)` / J* success | 5.1 / 14.7% | 4.2 / 12.2% |

The independent extension exactly retains the J increment and near-retains the
strict-synergy rate. The composition premise therefore passes the predeclared
stop rule; the remaining bottleneck is learning rare switches, not absence of
counterfactual headroom.

## Corrected primary controller

The primary result uses proposal-conditioned descriptors, ordinal CUMA
supervision, realized-J utility/sign targets, and held-out risk calibration.
"Realized J" means the utility target is rebuilt for the gain point currently
instantiated by the model; the best lattice point remains the gain teacher.
This closes an earlier semantic mismatch in which J utility was labeled with
the oracle-teacher outcome even when the gain predictor instantiated another
point.

| System | Success | Delta vs P (episode-cluster 95% CI) | Harmful | Exact harm | Coverage |
|---|---:|---:|---:|---:|---:|
| Fixed P | 50.80% | 0 | 4.60% | 2.60% | 100% |
| **CUMA** | **51.37 ± 0.25%** | **+0.57 pp `[-0.35,+1.42]`** | **2.50%** | **1.50%** | 97.77% |
| Relevance labels | 49.97 ± 0.25% | -0.83 pp `[-1.59,-0.17]` | 3.93% | 2.20% | 94.53% |
| Matched winner CE | 43.40 ± 0.46% | -7.40 pp `[-9.69,-5.25]` | 0.23% | 0.17% | 61.10% |
| P-anchored ordinal ablation | 51.30 ± 0.10% | +0.50 pp `[-0.29,+1.29]` | 2.57% | 1.50% | 97.07% |

Matched paired contrasts are resolved even though the small gain over fixed P
is not: CUMA exceeds relevance supervision by +1.40 pp (95% CI
`[+0.30,+2.47]`) and matched CE by +7.97 pp (`[+5.86,+10.26]`). Relative to
fixed P it reduces lexicographic harm by 2.10 pp (`[-2.90,-1.36]`) and exact
harm by 1.10 pp (`[-1.71,-0.56]`). On the independently added states 500–999,
CUMA is 51.27% versus P at 50.60%, and exceeds relevance by +1.93 pp
(`[+0.56,+3.39]`).

## Failure decomposition

Average primary selections are `[0=22.3, P=939.7, E=33.3, J=4.7]` per 1,000
states. The net success improvement currently comes from correctly rejecting P
in favor of 0. E selections are net negative versus P in all three primary
seeds (`-1,-1,-3` successes), and J is approximately neutral (`-1,0,+1`). Thus
the 1,000-state controller result supports counterfactual abstention and the
ordinal objective, but does **not yet** support a claim that the learned router
realizes the E/J oracle headroom.

This also exposes why null-relative risk and safe improvement are distinct:
among the 46–72 switches away from P, 16.7–21.7% are lexicographically worse
than P even though overall harm relative to 0 is only 2.3–2.9%. The
reference-relative diagnostic enforces the intended risk on its calibration
folds, but with only 200 calibration states its test-fold switch risk ranges
from 0% to 23.3%. Scaling is therefore required before making a procedural-
default risk guarantee.

Two targeted diagnostics were retained rather than promoted:

- A categorical 3×3 gain head raises masked exact gain recovery from roughly
  10–12% to 27–31%, but selects J incorrectly and lowers overall success to
  50.50%. The available 298 gain-supervised states do not support stable
  nine-class composition.
- A P-relative sign head makes E switches net positive on average
  (`+3,-1,+1`), but threshold instability across 200-state calibration folds
  lowers aggregate success to 51.07%. A scalar default-relative calibrator is
  even more conservative (50.90%).

These results motivate data scaling rather than post-hoc threshold tuning. The
next registered step expands the frozen cache to 2,000 states, doubling the
number of gain/synergy events and the size of each episode-disjoint calibration
fold. The stopping criterion is mechanism-level: if the new independent 1,000
states lose the positive E or J oracle increment, further controller scaling is
not justified.

## Registered 2,000-state extension: atomic checkpoint

The E checkpoint passed on the untouched sequential extension before any J or
controller result was inspected. States 1000–1999 are harder for P (45.5%
versus 50.8% in the first 1,000), bringing full-2,000 P to 48.15%, close to the
complete legacy-set estimate. Nevertheless E contributes 25 successes missed
by `{0,P}` on the new 1,000 (+2.5 pp, CI `[+1.6,+3.5]`). Across all 2,000, E
contributes 55 successes (+2.75 pp, CI `[+2.05,+3.50]`) and raises the atomic
oracle from 51.10% to 53.85%. The E complementarity hypothesis therefore
survives the harder extension. The subsequent full J lattice also passed its
mechanism gate, but the 2,000-state controller hit the learnability stop: E/J
switches remained net harmful while aggregate gains came from rejecting P for
0. See `docs/CONTROLLER_2000_STOP_REPORT.md`.

## Reproducible artifacts

- Primary report: `artifacts/r020/controller_oof_proposal_1000_v6semantic_closure/cuma_report.json`
- Matched analysis: `artifacts/r020/controller_oof_proposal_1000_v6semantic_closure/analysis_matched.json`
- Matched CE: `artifacts/r020/controller_oof_proposal_1000_v6semantic_closure_ce/ce_report.json`
- P-anchor ablation: `artifacts/r020/controller_oof_proposal_1000_v7p_anchor/cuma_p_anchor_report.json`
- Reference-relative diagnostic: `artifacts/r020/controller_oof_proposal_1000_v9reference_relative/cuma_reference_report.json`
- Full joint report: `artifacts/r020/ac_high_0PEJ_lattice_full1000_joint_report.json`
