# R078: MobiBench Extra-Trajectory Replication

Date: 2026-08-16

## Scope

R078 evaluates every non-canonical aligned trajectory in the MobiBench base
split: 2,387 states from 375 complete episodes, spanning 18 apps. The original
source directories remain untouched. Candidate generation uses the frozen
Qwen3-VL-4B policy, procedural token memory, episodic encoder, and nine-point
joint gain lattice used by the canonical MobiBench run.

All 2,387 states have complete `0/P/E/9xJ` coverage. E is parse-valid on all
states. Each joint point is parse-valid on 2,374--2,387 states (at least
99.46%).

## Raw candidate evidence

| Candidate | Successes | Success rate |
|---|---:|---:|
| 0 | 739 | 30.96% |
| P | 458 | 19.19% |
| E | 866 | 36.28% |
| J(0.25, 0.25) | 851 | 35.65% |
| J(0.25, 0.5) | 873 | 36.57% |
| J(0.25, 1) | **890** | **37.29%** |
| J(0.5, 0.25) | 865 | 36.24% |
| J(0.5, 0.5) | 865 | 36.24% |
| J(0.5, 1) | 881 | 36.91% |
| J(1, 0.25) | 870 | 36.45% |
| J(1, 0.5) | 868 | 36.36% |
| J(1, 1) | 865 | 36.24% |

The atomic oracle is 1,122/2,387 = 47.00%. The full-bank oracle is
1,289/2,387 = 54.00%. Thus the joint lattice contributes 167 state-level
rescues unavailable to the atomic bank, an absolute 7.00-point headroom.

## Frozen-transfer result: failed

The AC+Odyssey verifier and CEV gate were evaluated without target-domain
training. Under the original ordered-prefix protocol, 75 calibration episodes
contain 473 states but only two apps (446 states from Amap and 27 from JD),
whereas the 300 test episodes contain 1,914 states across 17 apps.

On the test block, the strongest fixed candidate is J(0.25, 1) at
752/1,914 = 39.29%. The frozen online VERA-v4 ensemble reaches only
640/1,914 = 33.44%, a delta of -5.85 points. The paired episode-bootstrap
interval is [-7.59, -4.16] points. Full-compute frozen VERA-v3 has the same
640 successes, so expansion allocation is not the cause; the transferred
candidate verifier is misranking the new target candidates.

Seeded random complete-episode calibration does not repair the failure. For
calibration seeds 17/29/43, the frozen ensemble remains -6.43/-5.92/-5.47
points below the strongest fixed candidate on the corresponding held-out
states. This falsifies the strong hypothesis that source-only verifier and gate
training plus marginal prior transport is sufficient for arbitrary later
MobiBench trajectories.

## In-domain episode-disjoint OOF result: passed

The same candidate features and learner configuration were then evaluated with
five-fold episode-disjoint OOF training. Each fold uses three folds for
training, one for complete-episode calibration, and one for testing.

| Seed | VERA-v4 online CEV | Gain vs best fixed | 95% episode-bootstrap interval | J expansion | Draft reduction |
|---:|---:|---:|---:|---:|---:|
| 17 | 1,029/2,387 = 43.11% | +5.82 pp | [+4.35, +7.31] | 74.07% | 19.45% |
| 29 | 1,047/2,387 = 43.86% | +6.58 pp | [+5.10, +8.09] | 74.74% | 18.95% |
| 43 | 1,039/2,387 = 43.53% | +6.24 pp | [+4.76, +7.72] | 74.32% | 19.26% |
| Mean +/- sample std | **43.50 +/- 0.38%** | **+6.21 +/- 0.38 pp** | all lower bounds positive | 74.38% | 19.22% |

The 100%-expansion endpoint averages 43.67%. Online CEV therefore gives up
only 0.17 +/- 0.04 points while reducing drafts by 19.22%; the paired
differences are -4/-3/-5 successes and are not significant at the 0.05 level.

At the same nominal 75% budget, calibration-selected atomic uncertainty
averages 43.61%. Online CEV is lower by 0.11 +/- 0.09 points on this block.
The difference is tiny compared with the +6.21-point gain over fixed policy,
but it means CEV is not universally more accurate than the simpler
compute-matched uncertainty gate.

## Findings

1. **Observation:** the extra trajectory bank preserves 7.00 points of joint
   oracle headroom. **Interpretation:** structured memory interventions remain
   complementary outside the canonical trajectory. **Implication:** the bank
   construction hypothesis survives. **Next step:** retain the joint lattice
   and measure how bank-size reductions trade off against this headroom.
2. **Observation:** domain-trained OOF VERA gains 6.21 points with all three
   bootstrap lower bounds positive. **Interpretation:** candidate utility is
   learnable at 375-episode scale. **Implication:** the primary supervised or
   OOF method claim strengthens. **Next step:** repeat on official full splits
   and a cached web benchmark.
3. **Observation:** the frozen source-only selector loses 5--6 points even
   after seeded random calibration. **Interpretation:** marginal candidate
   prior transport cannot repair conditional verifier shift. **Implication:**
   universal zero-shot transfer is removed from the main claim; frozen transfer
   remains a failure diagnostic. **Next step:** test lightweight target-domain
   verifier adaptation or conditional transport as a separate method branch.
4. **Observation:** CEV is near the full-bank endpoint but trails uncertainty
   by 0.11 points here. **Interpretation:** learned expansion value is not
   uniformly superior at a fixed budget. **Implication:** report the full
   compute-matched frontier and avoid claiming per-benchmark dominance.
   **Next step:** add random, margin, predicted-failure, uniform-J, and oracle
   budget baselines before changing the gate.

## Decision

R078 passes the core method gate and fails the strong frozen-transfer gate.
VERA remains the active method because its deployable, episode-disjoint
target-domain result is strongly positive and compute-efficient. The paper
must distinguish this primary result from the failed source-only transfer
diagnostic. No assumption about universal frozen transfer is retained after
this evidence.

## Artifacts

- Candidate cache and bank: `artifacts/vera/r078/mobibench_extra_trajectories/`
- Frozen ordered evaluation: `frozen_v4_expansion_results.json`
- Frozen seeded-calibration diagnostics: `frozen_v4_random_cal_seed*_pilot.json`
- OOF seed reports: `oof_seed17.json`, `oof_seed29.json`, `oof_seed43.json`
- Main statistical summary: `oof_summary_main_vs_best_fixed.json`
- Full-bank comparison: `oof_summary_main_vs_full.json`
- Uncertainty comparison: `oof_summary_main_vs_uncertainty75.json`
