# Round 1 Refinement: VERA — Support-Closed and Factorized Counterfactual Verification

## Problem Anchor

- **Bottom-line objective:** produce a method-level GUI-agent contribution that
  yields benchmark gains and has enough mechanism depth for an ICLR submission.
- **Must-solve bottleneck:** verification cannot select a correct action absent
  from the candidate bank; when operation/value and target evidence occur in
  different memory-conditioned proposals, holistic binary success supervision
  is sparse and mismatched to the synthetic candidate structure.
- **Non-goals:** no theorem contribution, simulator rollout, literature-collision
  search, backbone finetuning, new memory encoder, or repeated post-hoc tuning on
  the Cross-Task OOF result.
- **Constraints:** preserve the frozen VLM and procedural/episodic memories; use
  offline cached benchmarks; keep CEV secondary; retain hypotheses not
  contradicted by evidence while stopping implementations that fail their
  registered empirical gate.
- **Success condition:** retain the already significant multi-benchmark gains of
  primitive closure and make factor closure net-positive in episode-disjoint
  development evaluation, followed by a genuinely untouched shifted-split test.

## Evidence Update Since Round 1

All requested implementation details were completed before evaluation:

1. factor candidates expose operation donor, target donor, both donor
   embeddings, target geometry, canonical action, factor-pair identity, and
   legality;
2. parsing, masking, and deduplication are deterministic and label independent;
3. invalid rows are removed from verifier fitting and cannot be selected;
4. the full five-fold episode-disjoint Cross-Task test and rescue/harm audit ran.

The support premise remains strong: the 12-bank oracle rises from 326 to 353,
adding 27 unique rescues.  The direct shared binary verifier recovers 8/27
unique holes, so factor support is learnable.  However, it moves overall
success from 234 to 232 relative to its same-model generated-only control:
10 beneficial and 12 harmful switches.  A calibration-only factor margin ties
the control at 234; adding a generated-score risk ceiling reaches 233.  The
current binary-success realization is therefore stopped rather than replicated.

## Diagnosis

The failed realization asks one sparse binary label to solve two different
problems:

```text
success(action) = correct_operation_and_value(action)
                  AND correct_target(action).
```

Among the 16,068 generated candidate rows, exact operation/value is observed
12,096 times, correct target 1,318 times, and complete success only 1,112 times.
For a recombined candidate, the operation evidence belongs to one donor and the
target evidence to another.  A holistic classifier sees a synthetic feature
distribution and a rare conjunction label, even though each component has much
denser supervision.  The measured pattern—positive change on factor-applicable
states but negative change elsewhere—is consistent with this interface
mismatch.

This diagnosis motivates a new model class, not another threshold variation.

## Refined Method Thesis

**One-sentence thesis:** Close memory-counterfactual action banks under legal
grammar and typed donor composition, then verify each candidate according to
the factorization of action success so that zero-decoding support completion and
expensive joint-memory exploration share one structured inference procedure.

The paper-level name remains **VERA: Support-Closed Counterfactual
Verification**.  Its two closure operators are deliberately finite:

- parameter-free legal primitive closure for mobile action grammars;
- six ordered operation/value-to-target bindings for web actions.

The new scoring mechanism is **Factorized Action Verification (FAV)**.

## Proposed Method

### 1. Counterfactual proposal bank

For state `x`, the frozen VLM produces atomic actions `A0`, `AP`, and `AE` under
null, procedural-memory, and episodic-memory interventions.  Nine joint-memory
gain settings form the optional expensive set `J(x)`.

### 2. Deterministic support closure

The cheap candidate set is

```text
C_cheap(x) = {A0, AP, AE} union K_primitive(x) union K_factor(x).
```

`K_primitive` enumerates only legal parameter-free actions from the registered
environment grammar.  `K_factor` contains the six fixed ordered bindings

```text
F_s_to_t = legal_bind(operation_s, value_s, target_t),  s != t,
```

for `s,t` in `{0,P,E}`.  Closure is canonicalized, deduplicated, legality-masked,
and independent of labels.  It requires no policy decode.

### 3. Factorized Action Verification

FAV learns two candidate-conditioned functions from generated candidates:

```text
p_sem(x, A_i) = P(operation and value are exactly correct),
p_tgt(x, A_i) = P(target grounding is correct).
```

Both functions use the frozen state context and the same candidate-local
proposal, action, UI, and source features.  Component labels are available only
during verifier training from the offline evaluator; target labels from held-out
episodes are never used for fitting or threshold selection.

For an ordinary generated web action, the structured success score is

```text
q_gen(A_i) = p_sem(x,A_i) * p_tgt(x,A_i).
```

For a factor candidate, donor roles define the score without evaluating it as
an OOD holistic object:

```text
q_factor(F_s_to_t) = p_sem(x,A_s) * p_tgt(x,A_t).
```

Invalid or duplicate factor slots receive negative infinity.  Candidate
selection is one argmax over generated and factor scores.  A single scalar
factor-admission offset may be selected on the disjoint calibration fold; it is
registered once and ablated against raw product scoring.  No learned closure
router, candidate-type expert, or additional target-time model is introduced.

For parameter-free mobile primitives, success has no target slot; the existing
shared success verifier is retained, equivalently treating the absent target
factor as one.  The primary mobile result therefore remains unchanged while
FAV addresses the empirically distinct web factorization.

### 4. Value-gated expensive expansion

CEV observes only the cheap-bank evidence and predicts whether the nine
joint-memory drafts contain a success unavailable to the cheap oracle.  A
calibration quantile determines expansion independently per target state.
Closure candidates are always present and free of model decoding; CEV controls
only `J(x)`.

## Why This Is a Material Change

The stopped model directly predicts sparse complete success for every synthetic
factor candidate and lets those hard negatives alter the generated-candidate
verifier.  FAV instead:

- trains only on in-distribution generated proposals;
- exploits dense component supervision;
- transfers the operation and grounding evidence along explicit donor edges;
- leaves generated-candidate learning unperturbed by synthetic hard negatives;
- makes the closure score structurally match the evaluator conjunction.

This is not an additional margin tweak and does not reuse the failed OOF
predictions to fit a richer post-hoc rule.

## Contribution Focus

- **Dominant contribution:** support-closed counterfactual verification, which
  converts memory interventions from competing policies into a structured
  action bank closed under legal zero-decoding transformations.
- **Novel scoring contribution:** donor-aware Factorized Action Verification for
  compositional closure candidates.
- **Supporting contribution:** Counterfactual Expansion Value for adaptive
  allocation of the nine expensive joint drafts.
- **Reused infrastructure:** frozen VLM, memories, retrieval, CLIP features,
  ExtraTrees model family, and benchmark evaluators.

## Validation Contract

### Development gate: Cross-Task

Cross-Task is now explicitly a development split because it exposed the first
realization failure.  The fixed next comparison is:

1. original binary generated-only verifier;
2. FAV generated-only product score;
3. FAV plus raw six-candidate factor closure;
4. FAV plus one calibration-fold scalar admission offset;
5. oracle factor closure.

All results use five episode-disjoint outer folds.  Report exact successes,
paired episode-clustered intervals, factor selection precision, 27-hole rescue,
and harm on states without a successful factor candidate.  The gate passes only
if a FAV closure variant is net-positive over its matched FAV generated-only
control.  If it fails, no more selector search is allowed on Cross-Task.

### Fresh validation gate

Cross-Website and Cross-Domain remain untouched by FAV development.  Only after
the Cross-Task gate passes will the chosen scoring rule be frozen and candidate
caches generated for those two splits.  The corrected official GUI-Odyssey
generation is an independent fresh-bank mobile test.  No simulator benchmark is
required.

### Preserved primary evidence

Primitive closure has already passed nine benchmark/seed tests: mean gains over
matched generated verifiers are +4.09 points on GUI-Odyssey, +2.18 on full
AndroidControl High, and +7.37 on MobiBench extra, with every clustered interval
positive.  The general 12-bank shared verifier on Cross-Task is +4.58 points
over fixed 0 across three seeds.  R086 cannot erase these results.

## Complexity Budget

- two component outputs for web verification, sharing the same input interface;
- six fixed factor bindings and ten fixed mobile primitives;
- no learned proposal generator or closure router;
- no policy-backbone update;
- no additional VLM decoding for closure;
- CEV remains the only adaptive compute controller.

## Failure Modes and Registered Decisions

- **FAV does not beat matched FAV generated-only:** stop factor realization on
  Cross-Task and keep factor support as unresolved headroom; do not tune more
  gates on that split.
- **FAV helps Cross-Task but not shifted splits:** report domain dependence and
  retain primitive closure plus the general generated-bank verifier as the
  validated method core.
- **Component score is miscalibrated:** the only authorized correction is one
  scalar offset selected inside each calibration fold; no per-pair thresholds.
- **CEV loses full-bank accuracy:** full expansion remains the accuracy endpoint;
  CEV is reported as a compute trade-off rather than forced into the core claim.

## Problem Anchor Check

The refinement still attacks the measured proposal-support bottleneck and the
user's gain-first objective.  It does not drift toward a new memory system,
proof project, simulator evaluation, or generic GUI architecture.  The new
factorized heads exist only because the direct realized experiment identified a
specific operation/target supervision mismatch.

## Simplicity Check

The method has one candidate bank, two finite deterministic closure operators,
one structurally factorized verifier interface, and one secondary compute gate.
The rejected typed override, primitive-specific selector, risk ceiling, and
per-factor experts remain excluded.  Removing FAV would leave the measured web
factor support unrealized; adding more routing machinery is not currently
justified.

## Experiment Handoff

- implement FAV in a separate evaluator without modifying the stopped R086
  result files;
- add unit tests for donor score composition, invalid masks, and fold isolation;
- run seed 17 only for the registered Cross-Task gate;
- proceed to seeds 29/43 and shifted splits only after a positive matched result;
- meanwhile finish the already running three-seed grammar-plus-CEV summaries and
  corrected official Odyssey reconstruction.
