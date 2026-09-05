# Round 2 Refinement: VERA — Support-Closed and Factorized Counterfactual Verification

## Problem Anchor

- **Objective:** obtain benchmark gains with a sufficiently substantive method
  for an ICLR-level GUI-agent paper.
- **Bottleneck:** memory-conditioned candidates are complementary, but a
  verifier cannot select actions absent from the bank; structured actions may
  also split semantic and grounding evidence across different proposals.
- **Non-goals:** no theorem, simulator, literature-collision search, policy
  backbone update, new retriever, or post-hoc selector stack.
- **Success condition:** realize legal support completion on multiple mobile
  benchmarks and realize typed donor composition on web data, then survive an
  untouched shifted split.

## Evidence State

Primitive grammar closure is already a completed primary result.  A fixed set
of ten legal zero-decoding actions improves one shared verifier over its matched
generated-bank verifier by +4.09 points on GUI-Odyssey, +2.18 on full
AndroidControl High, and +7.37 on MobiBench extra.  All nine seed-wise clustered
intervals are positive.  At the 75% CEV operating point, the method retains
full-compute accuracy with approximately 18--19% fewer model drafts.

On Multimodal-Mind2Web Cross-Task, the general 12-candidate verifier gains 4.58
points over fixed 0.  Six deterministic typed factor bindings raise the bank
oracle from 326 to 353, adding 27 unique support rescues.

The first donor-aware holistic binary realization was stopped: direct argmax
was -2 successes versus its matched generated control, a margin tied, and a
risk ceiling was -1.  It nevertheless recovered 8/27 unique holes, isolating a
scoring-interface problem rather than absence of factor support.

The preregistered replacement, Factorized Action Verification, is now complete
for seeds 17/29/43.  It improves its matched FAV generated-only control by
+7/+7/+5 successes, or +0.47 points on average.  It recovers 19/17/18 of the 27
unique holes.  All directions are positive, while individual clustered
intervals still cross zero.  This authorizes untouched shifted validation, not
a final universality claim.

## Method Thesis

**Close memory-counterfactual GUI action banks under finite legal structure,
then verify candidates according to the factorization of action success while
adaptively allocating only expensive joint-memory drafts.**

This gives the paper one causal chain:

```text
memory interventions -> diverse action evidence
                     -> legal support closure
                     -> structure-aligned verification
                     -> compute-aware selection
```

## Method

### Counterfactual bank

The frozen VLM produces `{A0, AP, AE}` under null, procedural, and episodic
memory interventions.  Nine fixed joint-memory gain conditions form the
optional expensive set `J(x)`.

### Finite legal closure

For mobile actions, `K_primitive` enumerates HOME, RECENT, BACK, COMPLETE,
INCOMPLETE, WAIT, and four scroll directions.  For web actions, `K_factor`
contains exactly six ordered atomic bindings

```text
F_s_to_t = legal_bind(operation_s, value_s, target_t), s != t.
```

Closure is deterministic, canonicalized, deduplicated, legality-masked, and
label independent.  It adds verifier candidates but no model decode.

### Structure-aligned verification

The mobile primitive instantiation uses the completed shared binary success
verifier.  The web factor instantiation uses FAV, trained only on ordinary
generated candidates:

```text
q_gen(A_i)       = p_sem(x,A_i) * p_tgt(x,A_i),
q_factor(F_s->t) = p_sem(x,A_s) * p_tgt(x,A_t).
```

`p_sem` predicts exact operation/value correctness and `p_tgt` predicts target
grounding correctness.  Both use the same frozen state and candidate-local
features.  Factor rows are never training examples.  The primary rule has no
bias, threshold, pair exception, or factor-specific expert.  One argmax selects
among generated and legal factor scores.

### Counterfactual Expansion Value

The cheap mobile bank contains three atomic drafts plus closure.  CEV predicts
whether the nine joint drafts contain success unavailable to the cheap oracle,
using cheap evidence only.  A calibration-fold 75% quantile makes independent
target decisions.  CEV is secondary: it controls inference cost and does not
define closure or factor scoring.

## Contribution Focus

- **Dominant contribution:** support-closed counterfactual verification for
  frozen GUI policies.
- **Structural contribution:** finite grammar closure and typed donor closure as
  two explicit repairs for measured support failures.
- **Scoring contribution:** FAV transfers dense semantic and grounding evidence
  along the donor graph instead of training on sparse OOD conjunction rows.
- **Efficiency contribution:** CEV preserves most closed-bank accuracy while
  reducing expensive joint decoding.

The memory encoders, frozen VLM, retrieval, CLIP descriptors, and evaluator are
not claimed contributions.

## Validation Contract

### Completed

- three mobile benchmarks, three seeds, matched generated/closed verification;
- support oracles and support-hole localization;
- three-benchmark staged accuracy-versus-drafts evaluation;
- Cross-Task 12-bank shared-verifier result;
- stopped direct factor realization with documented rescue/harm;
- frozen FAV raw-product result for three seeds.

### Fresh shifted gate

Cross-Website and Cross-Domain have not been used for FAV design, fitting, or
selector choice.  Generate the frozen `{0,P,E,9xJ}` bank, apply the unchanged six
factor bindings, and evaluate the already frozen raw product rule.  Report
source-trained/frozen and in-split episode-disjoint settings separately if both
are available.  At least one positive matched shifted result is required before
FAV enters the headline claim.

### Required comparisons

- strongest fixed action;
- generated 12-bank holistic verifier;
- FAV generated-only;
- FAV plus factor closure;
- generated and closed-bank oracles;
- unique-hole recovery and non-factor collateral harm;
- mobile generated-only, grammar-closed, cheap, CEV, and full-compute variants.

## Failure Boundaries

- No more Cross-Task factor-selector edits are permitted.
- If both untouched shifted splits are non-positive, FAV is bounded as a
  development result and factor realization leaves the headline; its oracle
  support observation remains true.
- If one shifted split is positive and one negative, report domain dependence
  and identify the applicable action/split regime without changing the scorer.
- If CEV is tied by uniform-J or difficulty, retain it only as a cost controller
  and avoid dominance language.

## Complexity Budget

- one frozen policy and existing memory interventions;
- one finite closure operator per action grammar;
- one shared binary verifier for parameter-free mobile candidates;
- two component outputs for decomposable web actions;
- one secondary CEV gate;
- no additional VLM calls for any closure candidate.

## Problem Anchor Check

Every new component addresses a measured benchmark failure and contributes to
the user's gain-first objective.  The work remains on cached, simulator-free GUI
benchmarks and does not drift into memory architecture, proof, or generic agent
training.

## Simplicity Check

The direct factor classifier, factor margin, risk ceiling, typed override,
action-conditioned prior, and hybrid expansion gate are all excluded.  FAV is
the smallest structural replacement supported by the failure analysis: two
dense component targets and a raw product dictated by the evaluator
factorization.  No further Cross-Task complexity is authorized.

## Immediate handoff

1. Freeze the three-seed FAV report and paired summaries.
2. Build a leakage-safe Cross-Website bank when GPU capacity is released.
3. Apply the exact same factor constructor and FAV formula.
4. Continue corrected official GUI-Odyssey as the independent fresh mobile
   replication.
5. Do not alter the main v5 protocol while these replications run.
