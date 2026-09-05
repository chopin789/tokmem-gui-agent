# Mock ICLR 2026 Review

## Summary

This paper studies a simple but real failure mode of test-time GUI
verification: a verifier cannot select an action that is absent from its
candidate bank. The proposed method, VERA, augments a memory-conditioned bank
of 12 model-generated candidates with ten fixed, parameter-free mobile GUI
actions, and scores the resulting bank with one candidate-conditioned
ExtraTrees verifier. A secondary Counterfactual Expansion Value (CEV) gate
decides whether to materialize nine expensive joint-memory candidates.

The paper reports matched generated-versus-closed comparisons on three mobile
benchmarks. The headline gains are +4.65 pp on a fresh GUIOdyssey
dev-200-to-held-out-935 split, +2.18 pp on AndroidControl-High, and +7.37 pp
on MobiBench extra. The CEV operating point reduces model-draft count by about
18--19% while remaining close to the full bank.

## Strengths

1. The problem statement is crisp and practically meaningful. The support
   versus ranking distinction is easy to understand and the elementary bound
   makes the failure mode explicit.
2. The intervention is simple, low-cost, and easy to implement. The fixed
   grammar does not require additional language-model decoding.
3. The evaluation is stronger than a single benchmark result: it includes a
   fresh GUIOdyssey evaluation, episode-disjoint OOF analyses, three seeds,
   paired episode-cluster uncertainty, and mechanism strata.
4. The paper reports realized next-action success rather than only oracle
   support. The MobiBench result is a useful check against the explanation
   that the gain is only due to HOME/RECENT omissions.
5. The manuscript is unusually disciplined about claim boundaries. It does not
   claim live end-to-end task success or universal superiority of CEV.
6. The writing, table/figure organization, and frozen configuration are good;
   there are no overfull boxes in the compiled PDF and the final references
   resolve cleanly.

## Main weaknesses

### 1. The main comparison does not fully isolate support expansion

The generated-bank verifier and closed-bank verifier are both retrained, but
they are trained on different candidate populations. The closed model sees
additional grammar rows, additional positive/negative outcome labels, and new
candidate-identity values. Therefore the +4.65/+2.18/+7.37 pp gains can reflect
both (i) extra candidate support and (ii) a changed fitted verifier or class
distribution. “Same feature families, classifier, folds, and seeds” is not the
same as the same scoring function.

This is the most important technical issue. A reviewer will likely request a
2x2 evaluation: train on generated candidates and test on generated/closed;
train on closed candidates and test on generated/closed. At minimum, report a
frozen generated-trained verifier applied to the augmented bank, plus a
closed-trained verifier with grammar candidate identity masked. A random
legal-action or dummy-row control would further quantify the effect of the
extra training rows.

### 2. The algorithmic novelty is currently modest

The inequality that a verifier cannot recover an absent action is correct but
elementary, and adding fixed legal actions to a candidate set is intuitive.
The paper's value therefore rests on the empirical finding and its broader
lesson, not on a new learning algorithm. An ICLR reviewer may view this as a
well-executed benchmark intervention rather than a sufficiently general ML
contribution.

The paper should make the general abstraction more explicit (support closure
as a structured candidate-set operator) and show at least one stronger
transfer test: an unseen action subset, a held-out grammar family, a second
policy/backbone, or a non-mobile GUI benchmark. Without such evidence, the
claim is best framed as a validated empirical design principle for frozen
mobile GUI policies.

### 3. Offline cached next-action success is narrower than agent success

The metric is appropriate for the controlled question, but it does not show
that a live agent completes more tasks, has better trajectory success, or has
better latency. Grammar candidates can alter future states, and the current
evaluation never executes them. The manuscript acknowledges this, but the
abstract/conclusion should make “offline cached-state next-action selection”
the first-class scope rather than letting “GUI agents” sound end-to-end.

The fixed grammar and evaluator canonicalization also need more detail.
Reviewers will ask how the same ten candidates are mapped across benchmarks,
whether any state-dependent filtering is used, and whether accepted-action
information is used only to score cached candidates rather than to construct
the target bank.

### 4. The compute claim measures draft count, not end-to-end compute

The 18--19% reduction is a reduction in language-model drafts. Ten additional
grammar candidates still incur feature extraction, verifier scoring, memory,
and possibly UI-legality checks. The paper should either measure wall-clock /
GPU time and peak memory or consistently call this “model-draft reduction.”
The same issue applies to the cost of the CEV predictor and the closed-bank
verifier.

### 5. CEV is not clearly the central contribution

CEV is a useful controller, but the paper reports that generic difficulty is
0.14 pp better at one GUIOdyssey budget and that uniform-J can be better at
lower budgets. This is scientifically honest, but it makes CEV look like a
secondary implementation rather than a novel allocation method. The paper
should keep the claim as “raises the cheap closed-bank intercept toward the
full-bank frontier” and move detailed CEV comparisons to a clearly secondary
role, possibly the appendix.

### 6. Reproducibility details are still too compressed

The paper names feature families but not exact embedding sources/dimensions,
normalization, candidate-ID encoding, grammar-mask construction, or the
precise action parser/evaluator mapping. The scripts and frozen artifacts are
helpful, but the anonymized submission should include an artifact link or a
minimal executable recipe. The fresh 200/935 split also needs a precise rule
for how the 200 development episodes were selected and frozen.

### 7. Baseline and related-work positioning could be stronger

The paper compares controlled candidate banks and allocation policies, but not
against a stronger learned verifier, best-of-N/self-consistency baseline, or
existing constrained/action-space completion method. The related-work section
should explicitly position the work against structured prediction, constrained
decoding, selective generation, and GUI action verification rather than only
GUI grounding and generic test-time compute.

## Questions for the authors

1. What is the closed-bank gain when the verifier is trained only on generated
   candidates and then scores the added grammar actions?
2. How much of the gain remains when candidate identity is removed or when the
   verifier is trained on a common candidate population for both conditions?
3. Are the ten grammar actions and their canonical forms fixed before looking
   at any target-episode accepted-action labels? Please give the construction
   and official-matcher recipe.
4. What are wall-clock latency, GPU/CPU cost, and peak memory for generated,
   closed, cheap, CEV, and full configurations?
5. How were the 200 GUIOdyssey development episodes selected, and were they
   fixed before any result or hyperparameter inspection?
6. Does the effect survive a second frozen proposal backbone or a held-out
   grammar family / benchmark?
7. Can the authors report per-action grammar precision/selection frequency and
   a risk-coverage curve for the negative effect on no-target states?

## Recommendation

**Score: 5/10 (borderline reject), confidence 4/5.**

The empirical evidence is substantial and the paper is well written, but the
central support-versus-verifier attribution is not yet airtight, and the
algorithmic novelty/generalization are modest for ICLR. A clean 2x2
frozen-verifier control, more explicit grammar/mask provenance, and one
meaningful transfer test would plausibly move the paper to 6--7/10. Without
those additions, one reviewer could reasonably accept the empirical insight,
but a skeptical reviewer is likely to reject it as a benchmark-specific
candidate augmentation with a confounded main comparison.

## Highest-value revision package

1. Add the 2x2 train/test support-control table and candidate-ID ablation.
2. Report wall-clock/model-cost accounting and rename the current metric to
   model-draft reduction unless end-to-end timing is measured.
3. Add a held-out grammar or second-policy transfer experiment; if compute is
   limited, use a small but genuinely untouched action-family split.
4. Expand the protocol with exact mask/parser/evaluator provenance and the
   development-episode selection rule.
5. Reframe CEV as secondary adaptive allocation and add an explicit ICLR LLM
   usage disclosure if the final submission meets the conference's disclosure
   threshold.
