# R081: Official Full AndroidControl High

Date: 2026-08-16

## Outcome

R081 closes the official-scale AndroidControl High gate. The complete bank has
7,708 states from 1,412 episodes and uses the same frozen `0/P/E/9xJ` candidate
schema, episode-disjoint five-fold protocol, and verifier configuration as the
earlier registered experiments.

The online 75% CEV protocol reaches **50.43 +/- 0.01%** across seeds 17/29/43,
versus **48.08%** for the strongest fixed candidate P: a **+2.35 +/- 0.01 pp**
gain. Every seed has a positive episode-clustered 95% interval with a lower
bound of approximately +1.96 points. It uses 9.76 drafts per state on average,
about 19% fewer than the full twelve-candidate bank.

## Complete candidate bank

| Quantity | Successes | Rate |
|---|---:|---:|
| Fixed 0 | 971 | 12.60% |
| Fixed P | 3,706 | 48.08% |
| Fixed E | 1,262 | 16.37% |
| Best fixed J dose, J(1, 0.25) | 391 | 5.07% |
| Atomic oracle over 0/P/E | 4,125 | 53.52% |
| Full-bank oracle | 4,247 | 55.10% |

The nine joint interventions add 122 successes unavailable to the atomic
oracle, or **+1.58 pp**. No fixed J dose is competitive by itself; the signal
is state-conditional complementarity, which is exactly the bank-verification
setting VERA is designed to exploit.

## Main three-seed result

| Seed | VERA-v4 online 75% | Gain vs P | Benefit / harm vs P | Episode-bootstrap 95% gain |
|---:|---:|---:|---:|---:|
| 17 | 3,887 / 7,708 = 50.43% | +2.35 pp | 215 / 34 | [+1.96, +2.74] pp |
| 29 | 3,888 / 7,708 = 50.44% | +2.36 pp | 219 / 37 | [+1.96, +2.77] pp |
| 43 | 3,887 / 7,708 = 50.43% | +2.35 pp | 218 / 37 | [+1.96, +2.76] pp |
| Mean +/- sample std | **50.43 +/- 0.01%** | **+2.35 +/- 0.01 pp** | — | all positive |

The paired exact tests are below `1.3e-32` for all three seeds. The result is
therefore not driven by one split or one verifier initialization.

## Joint bank is realized, not only oracle headroom

| Selector | Mean success | Gain vs atomic-only | Seed-wise 95% intervals |
|---|---:|---:|---|
| Atomic-only verifier, 3 drafts | 50.19 +/- 0.03% | — | — |
| Online 75% CEV, 9.76 drafts | **50.43 +/- 0.01%** | **+0.238 pp** | [+0.064,+0.416], [+0.089,+0.472], [+0.039,+0.383] |
| Full-bank verifier, 12 drafts | **50.47 +/- 0.01%** | **+0.272 pp** | [+0.102,+0.479], [+0.091,+0.488], [+0.066,+0.432] |

Both realized comparisons are positive in every seed. The full-bank paired
exact p-values are 0.0038, 0.0054, and 0.0094; the online 75% p-values are
0.011, 0.0065, and 0.023. This supplies a second full-scale benchmark, in
addition to GUI-Odyssey, where J improves the learned selector rather than
only the candidate oracle.

## Compute-matched 75% comparison

| Allocation rule | Mean success | Drafts/state |
|---|---:|---:|
| Random state expansion | 50.38% | 9.75 |
| Top atomic score | 50.45% | 9.75 |
| Learned atomic failure | 50.45% | 9.75 |
| Uniform random J subset | 50.47% | 9.75 |
| Online CEV threshold | **50.43%** | 9.76 |
| Full bank | 50.47% | 12.00 |
| Hindsight oracle expansion | 50.68% | 9.75 |

Online CEV is statistically tied with full computation: its mean difference
is -0.035 points, and all three paired intervals include zero. It is also tied
with uniform-J and random expansion on this saturated AC split. The reason to
retain CEV is the already completed cross-benchmark frontier: it beats random
allocation across all benchmark-budget means and permits independent online
decisions before J generation. R081 does not introduce a target-specific gate.

## Findings

1. The shared verifier is load-bearing at official scale: atomic arbitration
   alone gains **+2.11 pp** over fixed P, with all seed-wise interval lower
   bounds above +1.73 points.
2. Structured joint interventions remain load-bearing after scaling from 2,000
   to 7,708 states: J adds +1.58 oracle points and +0.24 to +0.27 realized
   points beyond the atomic verifier.
3. The 75% online protocol preserves the full-bank accuracy region while
   removing about one fifth of generation.
4. The remaining 4.63 points between the full verifier and the bank oracle are
   concrete selector headroom. This supports improving candidate verification
   rather than adding unstructured samples.

## Decision

R081 **passes**. The active ICLR method claim is strengthened: a structured
memory-intervention bank plus a shared candidate-conditioned verifier produces
a significant official-scale gain; the joint gain lattice contributes a
separately significant realized improvement; and adaptive deployment retains
that gain at lower generation cost.

The next independent tests are the corrected official GUI-Odyssey Task split
and Multimodal-Mind2Web Cross-Task. Both are cached, simulator-free, and use
official episode-level splits.

## Artifacts

- Candidate bank: `artifacts/vera/r081/ac_high_full7708/candidate_bank_full7708.pt`
- Seed reports: `artifacts/vera/r081/ac_high_full7708/oof_seed17.json`,
  `oof_seed29.json`, and `oof_seed43.json`
- Primary paired summary: `artifacts/vera/r081/ac_high_full7708/oof_main_vs_best_fixed.json`
- Joint realization summaries: `oof_main_vs_atomic.json` and
  `oof_full_vs_atomic.json`
- Cost-equivalence summary: `oof_main_vs_full.json`
