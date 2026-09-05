# Round 2 Frozen FAV Implementation Contract

This contract is written before the authorized Cross-Task FAV run.

## Training data

- Use only the 12 ordinary generated candidates for component-head fitting.
- Fit only on source episodes assigned to the outer-fold training partition.
- Use exact operation/value correctness as the semantic target and element
  correctness as the grounding target.
- Do not train on synthetic factor rows or reuse predictions from the stopped
  binary factor experiment.

## Primary scores

```text
q_gen(A_i)       = p_sem(x,A_i) * p_tgt(x,A_i)
q_factor(F_s->t) = p_sem(x,A_s) * p_tgt(x,A_t)
```

The primary method has `beta=0`: no factor bias or admission threshold.
Invalid and duplicate factor slots are assigned negative infinity.  Selection
is a single argmax.  The matched control uses the identical component heads and
selects only among the 12 generated scores.

## Prohibited changes

- pair-specific bias or threshold;
- generated-risk ceiling;
- factor-specific classifier or expert;
- outcome-aware factor construction;
- target-fold labels in fitting, calibration, or preprocessing;
- any selector edit after observing the seed-17 primary result.

## Required outputs

- component-head label prevalence and fold isolation audit;
- FAV generated-only and FAV closed exact successes;
- paired benefit/harm and clustered interval;
- factor selection count and precision;
- recovery on the 27 unique support holes;
- change on factor-applicable and other states.

## Decision rule

Net positive success versus the matched FAV generated-only control authorizes
seeds 29/43 and untouched Cross-Website/Cross-Domain generation.  A tie or loss
stops factor realization on Cross-Task with no further selector search.
