# R086: Typed Factor Closure — Realization Stop Report

## Outcome

R086 confirms that Multimodal-Mind2Web contains a real factor-fragmentation
bottleneck, but the registered realization—treating recombined actions as
ordinary binary-success candidates in the existing shared verifier—does not
produce a net gain.  This implementation is stopped before multi-seed
replication or further threshold search.

The stop applies to the current scoring realization, not to the factor-closure
hypothesis.  The evidence still shows 27 unique zero-decoding oracle rescues,
and the episode-disjoint verifier actually recovers eight of them.  The failure
is collateral ranking harm outside those holes, which motivates a materially
different factorized verifier rather than another admission heuristic.

## Registered closure

For each state, the original generated bank contains three atomic candidates
`{0, P, E}` and nine joint-memory candidates.  R086 adds exactly six ordered
atomic source pairs:

```text
F_s_to_t = bind(operation_and_value_from_s, target_from_t),  s != t.
```

Each factor candidate is a first-class object with:

- a canonical parsed action;
- deterministic legality, masking, and deduplication;
- operation-donor and target-donor identities;
- both donor proposal embeddings;
- target-donor UI geometry;
- no additional model decoding.

Invalid and duplicate candidates are masked before training and selection.  All
rules are label independent; labels are used only for training and evaluation.

## Candidate-support result

On 1,339 Cross-Task states from 177 episodes:

| Bank | Oracle successes | Oracle rate |
|---|---:|---:|
| Generated 12-bank | 326 | 24.35% |
| Generated + six factor candidates | 353 | 26.36% |

Factor closure therefore adds 27 unique successes, or 2.02 percentage points,
without another VLM decode.  Across the six fixed slots, 65 states have at
least one successful factor candidate.

## Episode-disjoint realized result

Seed 17 uses five outer episode folds.  For every test fold, fitting uses three
folds and threshold calibration uses the remaining disjoint fold.

| Selector | Successes | Step success | Delta vs same-model generated-only | Factor selections | Clustered 95% CI |
|---|---:|---:|---:|---:|---:|
| Same-model generated-only | 234 | 17.48% | — | 0 | — |
| Unified binary argmax | 232 | 17.33% | -2 / -0.15 pp | 125 | [-0.86, +0.58] pp |
| Calibrated single-margin admission | 234 | 17.48% | 0 / 0.00 pp | 65 | [-0.52, +0.51] pp |
| Margin + generated-risk ceiling | 233 | 17.40% | -1 / -0.07 pp | 69 | [-0.57, +0.40] pp |

The same-model generated-only comparison is the primary paired control because
adding donor features and hard negatives changes the fitted verifier.  The old
12-bank seed-17 run reached 242 successes; that cross-artifact difference is an
additional warning that the current closure representation perturbs generated
candidate learning, but it is not used as the causal closure estimate.

## Mechanism audit

| Selector | Benefit / harm vs generated-only | Unique-hole recovery | Delta on 65 factor-applicable states | Delta on other 1,274 states |
|---|---:|---:|---:|---:|
| Unified binary argmax | 10 / 12 | 8 / 27 | +5 | -7 |
| Single-margin admission | 6 / 6 | 5 / 27 | +4 | -4 |
| Risk-ceiling admission | 5 / 6 | 3 / 27 | +3 | -4 |

This is not an oracle-only effect: the direct verifier surfaces successful
factor candidates on eight states where every generated candidate fails.  It
nevertheless loses more already-solvable states than it rescues overall.
Calibration reduces both rescue and harm at nearly the same rate; the second
risk signal does not separate them.

## Falsification boundary and decision

The following claim is contradicted and retired:

> A donor-aware representation plus the existing binary step-success verifier
> is sufficient to turn the six-candidate factor closure into a net Cross-Task
> gain.

The following hypotheses remain supported or unresolved:

- operation/value and target evidence is genuinely fragmented across proposals;
- deterministic factor closure creates useful zero-decoding support;
- the support can be selected on held-out episodes, as shown by eight recovered
  unique holes;
- a verifier aligned with the factorized success structure may realize the
  support without the observed collateral harm.

Accordingly, identical seeds 29 and 43 are not run.  Further calibration search
on the same OOF predictions is also stopped.  The next authorized experiment is
a preregistered, materially different Factorized Action Verification model that
learns operation/value correctness and target correctness separately, composes
their scores according to the donor graph, and reserves Cross-Website and
Cross-Domain for fresh validation.

## Impact on the main method

R086 does not alter the validated v5 result.  Grammar-closed counterfactual
verification remains positive across GUI-Odyssey, full AndroidControl High, and
MobiBench extra for all nine benchmark/seed evaluations.  The general web
candidate-bank verifier also remains positive on Cross-Task.  Factor closure is
kept as an active higher-novelty extension whose first realization has reached
a documented stop boundary.
