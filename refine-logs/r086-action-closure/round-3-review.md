# Round 3 Method Review

## Parsed scores

| Dimension | Score |
|---|---:|
| Problem Fidelity | 9.0 |
| Method Specificity | 9.0 |
| Contribution Quality | 7.8 |
| Frontier Leverage | 8.2 |
| Feasibility | 8.5 |
| Validation Focus | 8.8 |
| Venue Readiness | 6.8 |
| **Weighted overall** | **8.4** |

**Verdict:** REVISE

## Parsed decision

The current line is method-level.  Keep FAV in the method section but outside
the title/abstract headline until it passes frozen Cross-Website.  The minimum
fresh gate is source-trained/frozen Cross-Website; an in-domain rerun is only a
diagnostic.  The raw product formula must remain unchanged regardless of the
fresh result.

<details>
<summary>Full raw review</summary>

OVERALL: 8.4/10  
VERDICT: REVISE

Scores:

- Problem Fidelity: 9.0
- Method Specificity: 9.0
- Contribution Quality: 7.8
- Frontier Leverage: 8.2
- Feasibility: 8.5
- Validation Focus: 8.8
- Venue Readiness: 6.8

This is materially stronger than Round 2. The line is now genuinely
method-shaped rather than selector-shaped. FAV is a frozen structural scorer
with a specific supervision decomposition and donor-composition rule: train
only on ordinary generated candidates, learn denser semantic and target signals
separately, compose them along the donor graph with a raw product, and forbid
post-hoc margins, risk ceilings, pair exceptions, and factor experts. That is a
real method change, not a benchmark patch in the usual sense.

The evidence also matters. The direct binary realization was negative; frozen
FAV is positive in all three seeds against its matched generated-only control
(+7/+7/+5), recovers 19/17/18 of the 27 unique holes, and beats the original
holistic 12-bank verifier in every seed (+1/+4/+10). The causal story now holds:
there is real support headroom, and a structure-aligned verifier converts part
of it into realized gains without another decode or a selector stack.

The paper is still not READY because the unresolved issue is external validity.
The Cross-Task gain is credible development evidence but modest (+0.47 points),
and each seed-wise clustered interval crosses zero. The correct interpretation
is that v5 grammar closure is already validated, FAV is a credible method
extension, and FAV is not yet a headline contribution until it survives at
least one untouched shifted split with the same formula.

The overall line is method-level with a narrow scope: an offline method for
frozen GUI policies on cached benchmarks with decomposable action structure.
FAV should remain in the method section now and move into the headline only
after a fresh split.

The minimum necessary fresh test is source-trained/frozen Cross-Website, not an
in-domain Cross-Website OOF run. The latter is useful diagnostically but does
not cleanly test whether FAV is more than a Cross-Task-specific repair. If
compute permits only one fresh test, frozen Cross-Website should be first.

The scoring rule must remain:

- six ordered factor candidates only;
- `q_gen(A_i) = p_sem(x,A_i) * p_tgt(x,A_i)`;
- `q_factor(F_s_to_t) = p_sem(x,A_s) * p_tgt(x,A_t)`;
- `beta=0`;
- invalid/duplicate factor rows receive negative infinity;
- no pair-specific threshold, risk ceiling, factor expert, admission gate, or
  use of fresh-split outcomes to alter the scorer.

The fresh decision rule is:

- **PASS for headline promotion:** three-seed mean paired delta is positive and
  the pooled episode-clustered 95% interval has lower bound above zero;
- **BORDERLINE:** mean paired delta is positive but the pooled interval crosses
  zero; retain supportive fresh evidence but keep FAV outside the headline;
- **FAIL:** mean paired delta is non-positive; make no formula changes and keep
  FAV outside the headline.

If Cross-Website passes but Cross-Domain later fails, use domain-bounded wording.
If both shifted splits are non-positive, retain only oracle/support evidence
plus the independently validated v5 core.

### Weaknesses for scores below 7

**Venue Readiness — 6.8**

- Weakness: FAV evidence is confined to the development split and its realized
  effect is modest enough that seed-wise clustered intervals cross zero.
- Concrete fix: run exact frozen FAV on source-trained Cross-Website and promote
  it only if the matched result is positive with pooled clustered lower bound
  above zero.
- Priority: High

### Simplification Opportunities

- Keep the headline on support-closed counterfactual verification until the
  fresh gate passes.
- Keep raw product primary and all bias variants out of scope.
- Spend compute on frozen Cross-Website before any in-domain rerun.

### Modernization Opportunities

- Report a pooled paired clustered interval across seeds.
- Add reliability diagnostics for the semantic and target heads.
- Repeat the rescue/harm and unique-hole audit on the fresh split.

### Drift Warning

- Do not rescue a weak fresh result with bias, pair exceptions, risk ceilings,
  or hybrid admission rules.
- Do not let FAV displace the validated v5 core before fresh evidence.
- Do not present Cross-Task as general web realization.

### Single highest-risk empirical assumption

Semantic and target probabilities learned on generated candidates must remain
compositionally useful under website shift, so factor closure rescues more
states than it harms.

### Strict recommendation

The main line is method-level enough.  Run frozen/source-trained Cross-Website
next, do not change the formula afterward, and promote FAV to the headline only
after the registered paired gate passes.

</details>
