# R082: Cross-Benchmark Compute-Matched Frontier

Date: 2026-08-16

## Scope

R082 repeats the R079 allocation comparison on all four existing candidate
banks: AndroidControl High 2K, full cached GUI-Odyssey, canonical MobiBench,
and the disjoint MobiBench extra-trajectory block. Candidate verifiers, folds,
seeds, and actual-draft accounting remain fixed. The only changed variable is
how additional J proposals are allocated.

## Accuracy--drafts area

Each value is the trapezoidal mean success over the 3-to-12 drafts/state
frontier, averaged over seeds 17/29/43. Higher is better. The macro column gives
equal weight to each benchmark block.

| Allocation | AC High 2K | GUI-Odyssey | Mobi canonical | Mobi extra | Macro |
|---|---:|---:|---:|---:|---:|
| Random states | 50.7021 | 44.3537 | 52.3843 | 42.0266 | 47.3667 |
| Top-two margin | 50.7687 | 44.2528 | 52.0477 | 42.2921 | 47.3403 |
| Top atomic score | 50.7521 | 44.6311 | 53.0476 | 42.7667 | 47.7994 |
| Binary entropy | 50.6604 | 44.1106 | 52.2577 | 41.3811 | 47.1025 |
| Learned atomic failure | 50.7521 | 44.6311 | 53.0792 | 42.7807 | 47.8108 |
| Uniform random J subset | **50.7938** | **44.7662** | 53.0800 | 42.8083 | **47.8621** |
| Calibration-selected uncertainty | 50.6979 | 44.5944 | 52.6587 | 42.7457 | 47.6742 |
| Online CEV | 50.7591 | 44.7029 | **53.1309** | **42.8084** | **47.8503** |
| Hindsight oracle expansion | 51.0979 | 46.2889 | 55.6985 | 44.5535 | 49.4097 |

Online CEV ranks first on both Mobi blocks and is within 0.03/0.06 area points
of the best deployable rule on AC/Odyssey. Its macro area is 0.484 points above
random allocation and only 0.012 below uniform-J, an operational tie at the
scale of seed variation.

## Paired CEV comparisons

The table reports mean CEV gain over random state expansion at identical
nominal budgets. Online CEV uses its calibration-frozen realized draft count,
which is recorded separately and is generally slightly below the nominal
state-expansion cost.

| Benchmark | 25% | 50% | 75% | Positive seed comparisons |
|---|---:|---:|---:|---:|
| AC High 2K | +0.18 | +0.03 | +0.02 | 6/9 |
| GUI-Odyssey | +0.44 | +0.69 | +0.28 | 8/9 |
| Mobi canonical | +1.31 | +1.01 | +0.76 | 9/9 |
| Mobi extra | +1.15 | +1.12 | +0.84 | 9/9 |

All twelve benchmark--budget means are positive. Across the 36 seed-level
comparisons, 32 are positive, two tie, and two are negative. The clearest
individual evidence is on the large Mobi-extra block: all nine seed-wise
episode-bootstrap lower bounds across 25/50/75% are positive. Odyssey also has
positive paired lower bounds for several seed/budget pairs. AC is effectively
saturated, so its allocation differences are only a few successes.

Against uniform-J, CEV has five positive, five negative, and two tied
benchmark--budget means. Neither dominates the other. Uniform-J spends partial
J computation on every state, whereas CEV preserves the operational property
of making an independent binary expansion decision before any J candidate is
generated.

## Findings

1. **Observation:** CEV beats random allocation in mean on every benchmark and
   budget. **Interpretation:** its atomic-only features carry reproducible
   information about where structured expansion is valuable. **Implication:**
   CEV is more than a nominal budget mechanism. **Next step:** retain random as
   the primary allocation control in the main compute table.
2. **Observation:** CEV and uniform-J have nearly identical macro frontier
   area. **Interpretation:** structured candidate diversity itself is strongly
   load-bearing, while state allocation provides a smaller second-order gain.
   **Implication:** present the bank/verifier as the primary method and CEV as
   adaptive deployment. **Next step:** report both full curves without a
   universal dominance claim.
3. **Observation:** oracle expansion remains 1.56 macro area points above CEV.
   **Interpretation:** meaningful rescue-localization headroom remains.
   **Implication:** future gate work should target missed rescues rather than
   add another generic uncertainty score. **Next step:** add gate AUROC/AUPRC,
   rescue recall, and action/app breakdowns.
4. **Observation:** the hybrid R080 gate does not close this oracle gap.
   **Interpretation:** calibration-time mixing of two correlated scores is not
   sufficient. **Implication:** v4 stays active while official-split evidence
   is expanded. **Next step:** complete R081 before another gate redesign.

## Decision

R082 passes the cross-benchmark compute-matched gate. Online CEV is retained as
the active v4 controller because it is consistently better than random,
matches the best deployable macro frontier, and supports independent online
decisions. Uniform-J remains a mandatory strong baseline. The core paper claim
continues to center on structured candidate generation and shared verification,
whose gains are much larger than allocator-to-allocator differences.

## Artifacts

- Cross-benchmark OOF reports: `artifacts/vera/r080/cross_benchmark_hybrid/`
- Mobi-extra OOF reports: `artifacts/vera/r080/mobibench_extra_hybrid/`
- Paired summaries: `artifacts/vera/r082/compute_frontier_cross_benchmark/`
- R079 paired summaries: `artifacts/vera/r079/mobibench_extra_compute_matched/`
