# Research Proposal: VERA — Grammar-Closed Counterfactual Verification for Frozen GUI Policies

## Problem Anchor

- **Bottom-line problem:** “最重要的就是提出一个具备一定新颖性，不要过于简单，然后能在某些 benchmark 上涨点即可。”
- **Must-solve bottleneck:** A verifier cannot recover a correct GUI action if
  the frozen policy's generated candidate bank omits that action.
- **Non-goals:** No theorem, simulator benchmark, policy-backbone finetuning,
  new memory encoder, new retriever, or benchmark-specific selector stack.
- **Constraints:** Reuse the frozen Qwen3-VL policy and existing
  procedural/episodic interventions; operate on cached offline benchmarks; add
  at most one shared verifier and one lightweight compute controller.
- **Success condition:** Convert measured candidate-support holes into
  episode-disjoint realized gains on multiple benchmarks, while retaining an
  inference mode that reduces expensive joint drafts.

## Technical Gap

Memory-conditioned inference produces complementary action proposals, and a
candidate-conditioned verifier can exploit this diversity.  However, selection
quality is irrelevant when every proposal misses a simple legal action.  More
reranking, a larger selector, or extra verifier capacity cannot recover a
candidate outside the bank.  Unstructured resampling can expand the bank, but
it spends another model decode without guaranteeing coverage of basic actions.

VERA treats this as a support problem before treating it as a scoring problem:
apply a finite, outcome-independent closure operator to the generated bank,
then use the same verifier for both generated and closure candidates.

## Method Thesis

**Close a frozen GUI policy's counterfactual candidate bank under the
environment's finite legal action grammar, verify generated and zero-decoding
closure candidates jointly, and generate expensive joint-memory drafts only
when their predicted counterfactual expansion value is high.**

```text
frozen memory interventions -> complementary generated drafts
                            -> finite legal grammar closure
                            -> one shared candidate verifier
                            -> CEV-controlled expensive expansion
```

## Contribution Focus

- **Dominant contribution:** Grammar-Closed Counterfactual Verification, a
  parameter-free support-completion operator integrated with one shared
  candidate verifier for frozen GUI policies.
- **Supporting contribution:** Counterfactual Expansion Value (CEV), which
  allocates only expensive joint-memory drafts while grammar candidates remain
  available at zero decoding cost.
- **Explicit non-contributions:** The frozen VLM, memory encoders, retrieval
  system, feature encoder, classifier family, and benchmark evaluators are
  reused infrastructure.  Typed web factorization is a boundary study, not a
  positive contribution.

## Proposed Method

### 1. Counterfactual candidate bank

For state `x`, the frozen policy produces three atomic drafts under null,
procedural, and episodic conditions:

```text
C_atomic(x) = {A0, AP, AE}.
```

Nine fixed procedural/episodic gain conditions define an optional joint set
`J(x)`.  The complete generated bank is therefore
`C_gen(x) = C_atomic(x) union J(x)`.  These are actual instantiated policy
outputs; no oracle-selected joint teacher is inserted as a candidate.

### 2. Finite legal grammar closure

The mobile closure contains ten fixed parameter-free primitives:

```text
HOME, RECENT, BACK, COMPLETE, INCOMPLETE, WAIT,
SCROLL_UP, SCROLL_DOWN, SCROLL_LEFT, SCROLL_RIGHT.
```

The list and canonicalization rules are fixed before outcomes are inspected.
Candidates are masked by benchmark legality and deduplicated against generated
actions.  The resulting bank is

```text
C_closed(x) = canonicalize(C_gen(x) union C_grammar(x)).
```

Closure is local symbolic construction: it adds no model parameters and no VLM
decode.

### 3. Shared candidate verification

One candidate-conditioned success verifier scores every instantiated
candidate.  Its interface includes state context, proposal semantics, parsed
action syntax, candidate/source identity, visual evidence, and UI geometry.
Generated and grammar candidates use the same feature path and output score;
there is no grammar-specific expert or post-hoc override.

The current realization fits the same sparse ExtraTrees verifier inside each
episode-disjoint training fold.  Candidate masks, canonicalization, and
deduplication are outcome independent.  Selection is a single argmax over the
legal candidates available for the state.

The load-bearing comparison retrains the same verifier family on the generated
bank and the grammar-closed bank under identical folds, features, and seeds.
This isolates the value of support completion from general verifier quality.

### 4. Counterfactual Expansion Value

The cheap inference bank contains the three atomic VLM drafts plus all grammar
candidates.  CEV sees only cheap-bank evidence and predicts whether the nine
joint drafts contain a success unavailable to the cheap oracle.  Its target is

```text
y_CEV(x) = 1[oracle(C_atomic(x) union C_grammar(x)) = 0
             and oracle(J(x)) = 1].
```

A threshold fixed from a disjoint calibration fold at the 75% operating point
makes an independent expansion decision for each state.  If expansion is
chosen, the nine joint drafts are generated and appended; otherwise inference
ends with the cheap closed bank.  The same verifier selects from whichever
candidates were actually instantiated.

CEV is a cost controller.  It does not define closure and is not claimed to be
a universal pointwise-best allocator.

## Training and Inference Protocol

### Training

1. Freeze the VLM, memory encoders, retriever, and candidate-generation rules.
2. Materialize candidate banks and exact benchmark outcomes on source episodes.
3. Split by complete episodes; never split states from one episode across
   fitting, calibration, and evaluation.
4. Fit one shared candidate verifier on legal candidate rows in the training
   episodes.
5. Fit CEV from cheap-bank features and the expansion-value label, then freeze
   its operating threshold on the calibration episodes.

### Inference

1. Generate `{A0, AP, AE}`.
2. Append the legal ten-action grammar locally at zero decode cost.
3. Run CEV on the cheap bank.
4. Generate the nine joint drafts only when CEV requests expansion.
5. Score all materialized candidates with the shared verifier and execute the
   legal argmax.

No target outcome, oracle label, target-specific expert, or online simulator is
used at inference.

## Evidence

### Matched support-closure realization

| Benchmark | States | Generated support | Closed support | Matched realized gain |
|---|---:|---:|---:|---:|
| GUI-Odyssey | 3,635 | 54.83% | 75.08% | +4.09 pp |
| AndroidControl High | 7,708 | 55.10% | 70.77% | +2.18 pp |
| MobiBench extra | 2,387 | 54.00% | 67.36% | +7.37 pp |

Every one of the nine benchmark/seed paired episode-clustered intervals is
strictly positive.  The disjoint MobiBench block contains no HOME targets, so
the largest gain cannot be explained by repairing the historical Odyssey HOME
prompt omission alone.

### Accuracy/compute realization

| Benchmark | CEV success | Mean model drafts | Draft reduction vs full |
|---|---:|---:|---:|
| GUI-Odyssey | 49.31% | 9.82 | 18.20% |
| AndroidControl High | 52.56% | 9.79 | 18.46% |
| MobiBench extra | 50.66% | 9.71 | 19.07% |

At the frozen 75% point, CEV is statistically tied with full-compute closed
verification on all three benchmarks and improves the cheap closed bank in all
nine seed runs.

### External verifier control and negative boundary

A holistic 12-bank verifier trained only on Cross-Task reaches 16.39% on the
fresh Cross-Website split, versus the strongest fixed candidate at 12.46%:
`+3.93 pp`, with all three seed-wise intervals positive.  This supports the
shared candidate-verification backbone outside the mobile grammar, but it is
not evidence that mobile grammar closure transfers to web actions.

A separate typed factor closure adds 28 Cross-Website oracle successes, but its
frozen donor-product scorer changes matched realized success by `-1/+1/-1`
states and fails its preregistered transfer gate.  This branch is stopped.  It
establishes an informative limit: support creation is necessary but does not
by itself guarantee shift-stable selection.

## Claim-Driven Validation

### Claim 1: Finite legal closure fixes a real candidate-support bottleneck

- **Comparison:** generated-only versus grammar-closed verification with the
  same verifier family, folds, features, and seeds.
- **Metrics:** support oracle, exact step success, benefit/harm, recovered
  support holes, and paired episode-clustered intervals.
- **Status:** passed on all three mobile benchmarks and all nine seed runs.

### Claim 2: Zero-cost closure composes with compute-aware expansion

- **Comparison:** cheap closed bank, CEV expansion, random/uniform/uncertainty
  allocators, and full-compute closed bank.
- **Metrics:** success versus model drafts and normalized accuracy--drafts area.
- **Status:** passed at the frozen 75% operating point; CEV saves 18--19% of
  drafts while retaining statistically tied full-compute accuracy.

### Claim 3: The gain is support-driven rather than a generic reranker effect

- **Comparison:** grammar-applicable/support-hole states versus all other
  states, plus matched generated-bank verifier controls.
- **Metrics:** localization of paired gains and collateral changes.
- **Status:** passed; gains concentrate on genuine support holes, with small
  changes outside the grammar-applicable subsets.

## Failure Boundaries

- The method does not claim to cover legal actions outside the fixed grammar.
- It is an offline, simulator-free method for frozen policies; online rollout
  and task-completion claims are excluded.
- Universal source-only transfer is not claimed.
- CEV is a compute controller, not a universal winner over every allocation
  heuristic at every budget.
- FAV is not in the title, abstract claim, or positive contribution list, and
  no target repair or additional factor-selector search is proposed.
- Corrected official GUI-Odyssey reconstruction is an external robustness
  replication already in flight, not a prerequisite for the core result.

## Paper Position

VERA-v5 is a focused inference-time method: repair candidate support with a
finite legal closure, use one verifier rather than a selector stack, and spend
extra frozen-policy decodes only where expansion value warrants them.  The
method is frozen at this version for paper writing.
