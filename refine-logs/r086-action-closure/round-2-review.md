# Round 2 Method Review

## Parsed scores

| Dimension | Score |
|---|---:|
| Problem Fidelity | 9.0 |
| Method Specificity | 8.0 |
| Contribution Quality | 6.5 |
| Frontier Leverage | 7.0 |
| Feasibility | 7.5 |
| Validation Focus | 8.5 |
| Venue Readiness | 5.5 |
| **Weighted overall** | **7.5** |

**Verdict:** REVISE

## Parsed action items

1. Freeze raw donor-product scoring as the primary FAV rule.
2. Train semantic and target heads only on generated candidates in source
   episode folds.
3. Mask invalid/duplicate factor candidates and forbid pair-specific gates,
   risk ceilings, factor experts, or reuse of the failed OOF predictions.
4. Run exactly one seed-17 Cross-Task realization against the matched FAV
   generated-only control, including rescue, harm, and factor precision.
5. If positive, freeze immediately and move to new seeds and untouched shifted
   splits; if non-positive, stop factor realization on Cross-Task.

<details>
<summary>Full raw review</summary>

OVERALL: 7.5/10  
VERDICT: REVISE

Scores:

- Problem Fidelity: 9.0
- Method Specificity: 8.0
- Contribution Quality: 6.5
- Frontier Leverage: 7.0
- Feasibility: 7.5
- Validation Focus: 8.5
- Venue Readiness: 5.5

This revision is much better at the method level than Round 1, even though the
empirical situation is harsher. The important improvement is that the proposal
now correctly treats the failed direct realization as a real falsification of
one interface claim, not as something to hide with more thresholding. That
honesty matters. The new evidence is clear: factor closure creates real support
headroom (+27 oracle, 65 factor-applicable states), and the current unified
binary realization is not pure fantasy because it does recover 8/27 unique
holes on held-out episodes. But the actual realized selector is still net
negative (direct -2, margin 0, risk -1). So the correct interpretation is not
“factor closure failed”; it is “holistic binary success is the wrong learning
interface for factor closure.”

That diagnosis is methodologically coherent. FAV is the first refinement in
this line that actually matches the observed failure. The previous model asked
one sparse conjunction label to evaluate a synthetic candidate whose semantics
and grounding came from different donors. FAV changes the supervision target,
the training distribution, and the inference composition rule. That is a real
model change, not just a new admission heuristic.

So on the specific question: yes, FAV is substantial enough to deserve exactly
one next and only Cross-Task realization. The reason is not that it is
guaranteed to work. The reason is that it is the smallest materially different
scorer that is directly implied by the stop report. It trains only on
in-distribution generated candidates, uses denser component supervision, and
composes donor evidence structurally at test time. That is qualitatively
different from the already-failed family of “score synthetic factors directly,
then gate them with margins/risk ceilings.”

At the same time, FAV is only defensible as a method if it is frozen very
tightly. If it turns into “raw product + offset + pairwise exceptions +
generated-risk ceilings + extra conditions after seeing Cross-Task harm,” then
it collapses back into post-hoc selector tuning. The stop report already used up
the slack for that style of iteration.

My main praise is that the proposal now has the right control logic. The matched
baseline is FAV generated-only, not the old binary verifier. The stop boundary
is explicit. Cross-Task is correctly treated as development for this factor
path. Cross-Website and Cross-Domain are held out as fresh validation. That is
good experimental hygiene.

My main concern is contribution quality, not specificity. The method is now
specific. The open question is whether the contribution is truly paper-worthy
beyond this benchmark family. FAV leans on an evaluator-decomposable action
structure: exact operation/value correctness and target correctness. That is
acceptable for this offline GUI setting, and it is not information leakage if
training uses only train-fold labels and inference uses only learned scores. But
it does narrow the claim. This should be presented as a structured offline
verifier for cached GUI benchmarks, not as a generally deployable online
GUI-controller principle unless shifted-split evidence is good.

The other major concern is that the factorization assumption itself is now the
central empirical risk. FAV assumes the product of donor-side semantic
correctness and donor-side target correctness is a useful ranking surrogate for
recombined actions. That could be right, but it is also exactly where the next
failure could happen. If `p_sem` and `p_tgt` do not transfer compositionally,
then FAV will just be a cleaner way to fail.

On information leakage and deployability: there is no intrinsic leakage problem
provided the implementation obeys the stated boundaries. Richer component
labels from the offline evaluator are training supervision, not runtime oracle
information. At inference, the scorer uses only model outputs on generated
candidates and a deterministic donor-composition rule. That is deployable within
the paper's offline setting. The real risk is evaluator dependence. If target
correctness labels require benchmark-specific backend matching or exact
coordinate logic, that limits externality of the claim. That is acceptable if
reported plainly.

The minimum credible frozen scoring rule is:

- train `p_sem(x,A_i)` for exact operator/value correctness and `p_tgt(x,A_i)`
  for target grounding correctness on generated candidates only;
- use `q_gen(A_i) = p_sem(x,A_i) * p_tgt(x,A_i)`;
- use `q_factor(F_s_to_t) = p_sem(x,A_s) * p_tgt(x,A_t)`;
- assign negative infinity to invalid or duplicate factor candidates;
- use no pair-specific thresholds, generated-risk ceiling, factor-specific
  expert, or old Cross-Task OOF factor prediction;
- keep any single global factor bias secondary, with `beta=0` as primary.

### Weaknesses for scores below 7

**Contribution Quality — 6.5**

- Weakness: FAV is coherent, but it still sits between a real new verifier and a
  benchmark-shaped repair. Without realized matched gains and at least one
  untouched shifted split, it is not yet a convincing paper contribution.
- Concrete fix: Freeze raw donor composition and require net-positive Cross-Task
  evidence followed by Cross-Website or Cross-Domain survival without selector
  edits.
- Priority: High

**Venue Readiness — 5.5**

- Weakness: The factor path still has no positive realized result; the current
  evidence is diagnosis rather than acceptance evidence.
- Concrete fix: Run exactly one preregistered FAV realization. If it is positive,
  freeze and move immediately to untouched splits. If not, remove factor
  realization from the headline and retain it as unresolved support headroom.
- Priority: High

### Simplification Opportunities

- Make raw product scoring primary and any scalar factor offset secondary.
- Keep factor closure fixed to six ordered atomic pairs.
- Do not force FAV onto mobile primitives.
- Keep CEV secondary and separate from the factor claim.

### Modernization Opportunities

- Report per-head calibration and reliability, not only final success.
- Add a factor precision versus harm curve for the frozen FAV score, without
  adding gates.
- Improve component-head calibration rather than selector logic if future fresh
  data warrants further work.

### Drift Warning

- Do not turn FAV into a post-hoc stack of margin, risk ceiling, pair exceptions,
  or artifact-specific comparisons.
- Do not oversell evaluator-factorized supervision as universal deployment.
- Do not leave factor closure in the headline if its one authorized FAV
  realization fails.

### Single highest-risk empirical assumption

Semantic and target correctness learned on ordinary generated candidates must
transfer compositionally, so donor products rescue more unique holes than they
destroy already-solvable states.

### Strict recommendation

FAV is worth exactly one next and only Cross-Task realization, frozen as raw
donor-product scoring with a matched FAV generated-only control. No further
Cross-Task selector search is justified after that run.

### Remaining action items

- Freeze the formula before running.
- Verify fold isolation and candidate masking.
- Run seed 17 with rescue/harm/factor-precision audit.
- If positive, freeze completely and move to seeds 29/43 plus untouched splits.
- If non-positive, stop factor realization and preserve only the unresolved
  oracle/support evidence.

</details>
