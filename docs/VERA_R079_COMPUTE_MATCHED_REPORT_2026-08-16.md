# R079: Compute-Matched Expansion Frontier

Date: 2026-08-16

## Scope

R079 isolates the source of the R078 gain on the 2,387-state MobiBench
extra-trajectory block. It keeps the episode-disjoint five-fold protocol,
candidate bank, shared candidate-success verifier, and seeds 17/29/43 fixed,
then changes only how joint proposals receive computation.

The comparison includes random state expansion, atomic uncertainty, top-two
margin, top atomic score, binary entropy, a learned atomic-failure difficulty
gate, uniform random J-subset allocation, online Counterfactual Expansion Value
(CEV), and a hindsight oracle expansion mask. Every deployable method is
charged for the number of realized drafts rather than its nominal budget.

## Raw accuracy frontier

Entries are mean step success across the three verifier seeds. The strongest
fixed candidate is J(0.25, 1) at 37.29%. The 0% and 100% endpoints are shared:
the atomic-only verifier reaches 40.29%, and the full twelve-candidate verifier
reaches 43.67%.

| Allocation rule | 0% J | 25% J | 50% J | 75% J | 100% J | Normalized accuracy--drafts area |
|---|---:|---:|---:|---:|---:|---:|
| Random states | 40.29 | 41.42 | 42.05 | 42.66 | 43.67 | 42.0266 |
| Top-two margin | 40.29 | 41.43 | 42.47 | 43.29 | 43.67 | 42.2921 |
| Top atomic score | 40.29 | 42.24 | 43.23 | 43.61 | 43.67 | 42.7667 |
| Binary entropy | 40.29 | 40.23 | 41.00 | 42.31 | 43.67 | 41.3811 |
| Learned atomic failure | 40.29 | 42.08 | **43.44** | **43.63** | 43.67 | 42.7807 |
| Uniform random J subset | 40.29 | **42.66** | 43.14 | 43.46 | 43.67 | **42.8083** |
| Atomic uncertainty | 40.29 | 42.20 | 43.19 | 43.61 | 43.67 | 42.7457 |
| Online CEV | 40.29 | 42.56 | 43.16 | 43.50 | 43.67 | **42.8084** |
| Hindsight oracle expansion | 40.29 | 45.41 | 45.41 | 45.41 | 43.67 | 44.5530 |

The exact state-expansion baselines use approximately
3.000/5.251/7.494/9.749/12.000 drafts per state. Online CEV uses
3.000/5.214/7.503/9.694/12.000 because its threshold is fixed on calibration
episodes and each target decision is independent. Uniform-J is charged for
the exact mean number of sampled J drafts, including partial expansion of every
state.

## Three-seed raw 75% results

| Allocation rule | Seed 17 | Seed 29 | Seed 43 | Mean +/- sample std | Gain over best fixed |
|---|---:|---:|---:|---:|---:|
| Random states | 42.48 | 42.86 | 42.65 | 42.66 +/- 0.19 | +5.38 pp |
| Top-two margin | 42.77 | 43.49 | 43.61 | 43.29 +/- 0.45 | +6.00 pp |
| Top atomic score | 43.19 | 43.90 | 43.74 | 43.61 +/- 0.37 | +6.33 pp |
| Binary entropy | 41.94 | 42.61 | 42.40 | 42.31 +/- 0.34 | +5.03 pp |
| Learned atomic failure | 43.19 | 43.90 | 43.78 | **43.63 +/- 0.38** | **+6.34 pp** |
| Uniform random J subset | 43.07 | 43.78 | 43.53 | 43.46 +/- 0.36 | +6.17 pp |
| Atomic uncertainty | 43.19 | 43.90 | 43.74 | 43.61 +/- 0.37 | +6.33 pp |
| Online CEV | 43.11 | 43.86 | 43.53 | 43.50 +/- 0.38 | +6.21 pp |
| Hindsight oracle expansion | 44.95 | 45.75 | 45.54 | 45.41 +/- 0.41 | +8.13 pp |
| Full twelve-candidate verifier | 43.28 | 43.99 | 43.74 | 43.67 +/- 0.36 | +6.38 pp |

Every deployable 75% rule has a positive episode-bootstrap lower bound against
the strongest fixed candidate. Online CEV beats random expansion by 15/24/21
successes across the three seeds, or +0.84 +/- 0.19 points; all three paired
episode-bootstrap intervals are positive. Against uniform-J, CEV differs by
only +1/+2/0 successes. Against the learned atomic-failure gate it differs by
-2/-1/-6 successes, or -0.13 +/- 0.11 points. These small gate-to-gate
differences are not a substitute for the much larger shared-verifier gain.

At 25% and 50%, CEV remains +1.15 and +1.12 points above random expansion.
It is statistically tied with uniform-J at all three budgets. Relative to
learned atomic failure, CEV is +0.49 points at 25%, -0.28 at 50%, and -0.13 at
75%; most seed-wise paired intervals cross zero.

## Findings

1. **Observation:** the atomic-only verifier already improves the strongest
   fixed intervention by 3.00 points. **Interpretation:** state-conditioned
   verification, not joint compute alone, is load-bearing. **Implication:** the
   primary method is the structured candidate bank plus shared verifier.
   **Next step:** retain atomic/full ablations in the main table.
2. **Observation:** all deployable 75% strategies gain at least 5.03 points over
   the strongest fixed candidate. **Interpretation:** the bank contains broadly
   useful proposals and the verifier realizes them under many allocation
   policies. **Implication:** the main gain cannot be attributed to one favored
   gate. **Next step:** reproduce the frontier on the existing AC, Odyssey, and
   canonical Mobi banks.
3. **Observation:** CEV significantly beats random allocation at 25%, 50%, and
   75%, and ties the best deployable normalized frontier area. **Interpretation:**
   its atomic-only evidence contains real expansion-value information.
   **Implication:** CEV remains justified as an adaptive-compute module.
   **Next step:** report CEV gate AUROC/AUPRC, rescue recall, wasted expansion,
   and regret to hindsight expansion.
4. **Observation:** learned atomic failure is the best deployable 50%/75%
   point, while uniform-J is best at 25%; CEV is not pointwise dominant.
   **Interpretation:** different regimes reward different allocation signals.
   **Implication:** claim cross-budget efficiency, not universal pointwise
   dominance. **Next step:** test whether rescue probability and verifier regret
   can be combined without target-test tuning.
5. **Observation:** hindsight expansion reaches 45.41% once the 25% budget can
   cover every J-only rescue state. **Interpretation:** approximately 1.75--2.85
   accuracy points remain in allocation/selection rather than candidate
   generation at practical budgets. **Implication:** there is concrete method
   headroom. **Next step:** localize missed rescues by action type, app, atomic
   margin, and proposal disagreement.

## Decision

R079 passes the compute-matched gate. The ICLR method claim remains strong:
structured memory interventions create a complementary proposal bank, a shared
candidate-conditioned verifier converts that bank into a 6-point realized
gain, and adaptive expansion preserves nearly all full-bank accuracy with
about 19% fewer drafts. CEV stays in the method as the learned online compute
controller, while the paper will show the complete frontier and will not claim
that CEV wins every individual budget on every benchmark.

## Artifacts and verification

- Extended OOF reports: `artifacts/vera/r078/mobibench_extra_trajectories/oof_baselines_seed*.json`
- Multi-seed summaries: `artifacts/vera/r079/mobibench_extra_compute_matched/`
- Evaluator: `scripts/eval_vera_staged_bank_oof.py`
- Tests: 53 passed with `PYTHONPATH=.:src pytest -q`
