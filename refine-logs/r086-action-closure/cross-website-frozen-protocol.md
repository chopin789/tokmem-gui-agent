# Frozen Cross-Website FAV Protocol

This protocol is registered before any Cross-Website proposal generation or FAV
evaluation.

## Purpose

Test whether Factorized Action Verification transfers beyond its Cross-Task
development split without target fitting, calibration, or formula changes.

## Source fitting

- Source data: all 1,339 Multimodal-Mind2Web Cross-Task states and 177 episodes.
- Training candidates: the 12 ordinary generated candidates only.
- Heads: exact operation/value correctness and target grounding correctness.
- Seeds: 17, 29, and 43 with the frozen ExtraTrees configuration.
- Synthetic factor candidates never enter head fitting.

Each seed fits its two heads once on the complete source split.  Cross-Website
outcomes are unavailable to fitting and are used only after all selections are
materialized.

The implementation enforces this boundary with a separate target inference
view. It contains only state/candidate features, candidate syntax, and the
label-independent legality mask; `outcomes`, folds, preferences, and component
labels are absent. The labeled target evaluation bank is loaded only after the
generated-only and factor-closed selections have both been materialized.

## Frozen target construction

- Target: all 1,019 Cross-Website states and 142 episodes, including retained
  unscorable states.
- Proposal bank: the same frozen `{0,P,E,9xJ}` intervention environment.
- Closure: exactly six ordered atomic operation/value-to-target bindings.
- Canonicalization, deduplication, legality masks, feature layout, and candidate
  ordering are identical to Cross-Task.

## Frozen score

```text
q_gen(A_i)       = p_sem(x,A_i) * p_tgt(x,A_i)
q_factor(F_s->t) = p_sem(x,A_s) * p_tgt(x,A_t)
```

`beta=0`. Invalid or duplicate factors receive negative infinity. There is no
target prior transport, bias, threshold, risk ceiling, pair exception, factor
expert, or factor admission gate.

## Matched comparison

- Baseline: the same source-trained heads selecting among 12 generated scores.
- Method: the same heads selecting among 12 generated plus six factor scores.
- Primary metric: exact step success.
- Diagnostics: benefit/harm, factor selections and precision, closed-bank oracle,
  unique support holes recovered, and collateral harm on states without a
  successful factor candidate.

## Pooled uncertainty

For each target state, compute the paired success delta for all three seeds and
average those three deltas.  Episode-cluster bootstrap resamples the 142 target
episodes with replacement and reports the 2.5/97.5 percentiles of the
state-count-weighted mean seed-averaged delta.  No seed or episode is selected
after observing outcomes.

## Decision rule

- **PASS:** three-seed mean delta is greater than zero and the pooled clustered
  95% interval lower bound is greater than zero. FAV becomes headline-eligible
  with Cross-Website-bounded wording.
- **BORDERLINE:** mean delta is greater than zero but the pooled interval crosses
  zero. FAV remains supportive method evidence outside the headline.
- **FAIL:** mean delta is zero or negative. FAV remains non-headline and the
  formula is not modified on Cross-Website.

Cross-Domain is run only as stronger confirmation after PASS, or as a
predeclared diagnostic if resources are already committed. In-domain
Cross-Website fitting is not required for the primary gate.

## Prohibited responses to the result

- no global or pair-specific bias fitting;
- no target-label calibration or source/target mixing;
- no candidate removal based on target outcomes;
- no change to factor syntax or donor ordering;
- no further Cross-Website selector search.
