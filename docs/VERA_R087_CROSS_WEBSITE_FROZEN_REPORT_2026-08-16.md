# R087: Frozen Cross-Website Factorized Verification

## Outcome

The preregistered Cross-Website headline gate for Factorized Action
Verification (FAV) is **FAIL**. With both component heads trained only on all
Cross-Task generated candidates, factor closure changes exact success by
`-1/+1/-1` states for seeds 17/29/43 relative to the matched generated-only FAV
argmax. The seed-averaged effect is `-0.03` percentage points, with a pooled
episode-clustered 95% interval of `[-1.14,+1.14]` points.

This result stops the raw donor-product realization as a headline method. It
does not negate the support hypothesis: the same six fixed bindings add 28
successes unavailable to the complete 12-candidate generated bank, increasing
the oracle from 209 to 237 (`+2.75` points).

## Frozen protocol and leakage boundary

- Source fitting: all 1,339 Cross-Task states and 177 episodes.
- Target: all 1,019 Cross-Website states and 142 episodes.
- Seeds: 17, 29, and 43.
- Generated bank: `{0,P,E,9xJ}`.
- Closure: six ordered atomic operation/value-to-target bindings.
- Score: raw component-probability product with `beta=0`.
- No target fitting, calibration, prior transport, threshold, pair exception,
  risk ceiling, admission gate, or factor-specific expert.

Target selection used a separate label-free inference artifact containing only
state/candidate features, fixed candidate syntax, and the legality mask. It
explicitly excluded outcomes, folds, preferences, and component labels. The
labeled evaluation bank was loaded only after both generated-only and closed
selections had been materialized.

## Primary matched result

| Seed | FAV generated-only | FAV + factor closure | Delta | Benefit / harm | Clustered 95% CI |
|---:|---:|---:|---:|---:|---:|
| 17 | 166 (16.29%) | 165 (16.19%) | -1 / -0.10 pp | 18 / 19 | [-1.28,+1.12] pp |
| 29 | 159 (15.60%) | 160 (15.70%) | +1 / +0.10 pp | 19 / 18 | [-1.09,+1.35] pp |
| 43 | 168 (16.49%) | 167 (16.39%) | -1 / -0.10 pp | 19 / 20 | [-1.31,+1.20] pp |
| Pooled | 16.13% | 16.09% | -0.03 pp | — | [-1.14,+1.14] pp |

The registered rule declares FAIL whenever the three-seed mean is non-positive.
No formula change is permitted after this outcome.

## Support and mechanism audit

The generated bank oracle is 209/1,019 (`20.51%`); factor closure raises it to
237/1,019 (`23.26%`). All 28 added oracle successes are unique support holes.

| Seed | Factor selections | Successful factors | Unique holes recovered | Delta on 54 factor-applicable states | Delta on other 965 states |
|---:|---:|---:|---:|---:|---:|
| 17 | 133 | 22 | 18 / 28 | +13 | -14 |
| 29 | 134 | 22 | 18 / 28 | +17 | -16 |
| 43 | 140 | 21 | 18 / 28 | +15 | -16 |

The realization therefore transfers the intended rescue mechanism: every seed
recovers 64% of the new support holes. The failure is collateral selection on
states without a successful factor. Cross-Task happened to have a positive
rescue/harm balance; Cross-Website does not. This directly falsifies the
assumption that the uncalibrated raw product is a shift-stable realization of
factor closure.

## Preserved positive controls

The fresh split strongly supports the general VERA verification backbone even
though the factor extension fails its matched gate.

- The FAV generated-only selector is `+3.66` points above the strongest fixed
  candidate (`0`) on average; all three seed-wise clustered intervals are
  strictly positive.
- The independently frozen holistic 12-bank verifier reaches 165/166/170
  successes, averaging `16.39%` and `+3.93` points over fixed `0=12.46%`.
  Every seed-wise interval versus fixed `0` is positive.
- The holistic full-bank selector is positive over its atomic-restricted
  counterpart in all seeds (`+4/+2/+4` successes, `+0.33` points on average),
  although the individual intervals cross zero.

These controls show that source-trained candidate verification and generated
joint-memory diversity transfer to a new website split. FAV does not outperform
the ordinary holistic verifier here, so factorized scoring is not promoted on
the basis of the fixed-candidate comparison.

## Decision

- FAV factor closure is kept outside the title, abstract headline, and main
  positive contribution list.
- No Cross-Website selector repair, bias fit, target calibration, candidate
  pruning, or formula revision will be attempted.
- Cross-Domain is not needed to adjudicate this realization because the
  preregistered first fresh gate already failed.
- The verified support fact remains: structured donor recombination exposes 28
  fresh target successes at zero additional decoding cost.
- The paper centers on the completed grammar-closed VERA-v5 method and CEV cost
  controller. R087 enters as a high-value boundary study separating support
  creation from reliable realization under shift.

This is the serious mismatch boundary for the FAV branch, not for the main
VERA-v5 method.
