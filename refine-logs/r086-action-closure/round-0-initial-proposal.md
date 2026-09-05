# Research Proposal: VERA — Action-Closed Counterfactual Verification for GUI Agents

## Problem Anchor

- **Bottom-line problem:** “最重要的就是提出一个具备一定新颖性，不要过于简单，然后能在某些 benchmark 上涨点即可。”
- **Must-solve bottleneck:** A verifier cannot recover the correct GUI action when
  the generated counterfactual bank omits it, and a single generated action may
  contain the correct operation but the wrong target while another contains the
  correct target but the wrong operation.
- **Non-goals:** No theorem or proof contribution; no literature-collision search
  in this phase; no simulator-dependent benchmark; no end-to-end retraining of
  the GUI backbone; no new memory encoder, retriever, or memory-writing system.
- **Constraints:** Preserve the frozen Qwen3-VL proposal backbone and the existing
  procedural/episodic memory sources; work on cached offline GUI benchmarks;
  retain every hypothesis not contradicted by current evidence; add at most one
  shared verifier and one lightweight expansion-value gate.
- **Success condition:** The method must convert action-support headroom into
  episode-disjoint realized gains on multiple benchmarks, including a non-mobile
  benchmark, while retaining a compute-aware inference mode that saves expensive
  joint decodes.

## Technical Gap

Existing VERA evidence separates two failure points. First, a generated bank can
contain a correct action but a source router can still choose the wrong source;
the shared candidate-conditioned verifier fixes much of this selection failure.
Second, every generated action can be wrong because a legal primitive is absent
or because action factors are fragmented across proposals. No stronger verifier
can solve this support failure.

The mobile evidence already validates the first support repair: appending a
fixed ten-action legal primitive grammar to the 12 generated candidates raises
strict episode-disjoint OOF success over the matched generated-bank verifier by
4.09 points on GUI-Odyssey, 2.18 points on full AndroidControl High, and 7.37
points on MobiBench extra, with every seed-wise paired interval positive.

The web audit exposes a distinct factor-fragmentation bottleneck. On the 1,339
Multimodal-Mind2Web Cross-Task states, the 12-bank oracle is 326. Recombining the
operation/value slot from one atomic counterfactual with the target coordinate
from another raises the oracle to 353 using only six ordered atomic-source
pairs. This adds 27 zero-decoding rescues, approximately 2.02 points, beyond the
already positive full generated bank.

Two routes are plausible:

- **Route A — Primitive-only closure:** retain the ten fixed mobile primitives.
  It is minimal and strongly positive, but its mechanism looks platform-specific
  and does not explain fragmented operation/grounding evidence on the web.
- **Route B — Unified action closure:** define one legal closure operator with
  two cases: enumerate parameter-free grammar primitives and recombine typed
  operation/value and target slots across atomic counterfactuals. This retains
  Route A exactly, adds only six web candidates, and turns the contribution into
  a general support-completion mechanism.

Route B is selected. It is the smallest extension that addresses the newly
observed web failure without adding another learned module.

## Method Thesis

- **One-sentence thesis:** Close a structured bank of memory-counterfactual GUI
  actions under the environment action grammar and cross-proposal slot
  recombination, then use one candidate-conditioned success verifier to select
  jointly among generated and zero-decoding closure candidates.
- **Why this is the smallest adequate intervention:** It changes only the
  candidate set and reuses the same verifier; there is no new proposer, memory
  architecture, expert router, or second selector.
- **Why this route is timely:** It casts GUI memory interventions as structured
  test-time scaling and attacks proposal support directly instead of spending
  more decoding compute on unstructured repeated sampling.

## Contribution Focus

- **Dominant contribution:** Action-Closed Counterfactual Verification, a typed
  closure of memory-conditioned candidate actions that repairs both missing
  legal primitives and fragmented action factors before shared verification.
- **Supporting contribution:** Counterfactual Expansion Value allocates only the
  nine expensive joint-memory drafts; closure candidates remain available at
  zero model-decoding cost.
- **Explicit non-contributions:** The procedural and episodic encoders, frozen
  VLM, retrieval system, classifier family, and benchmark evaluators are reused.
  Candidate-Prior Transport is a shift safeguard, not a headline contribution.

## Proposed Method

### Complexity Budget

- **Frozen / reused:** Qwen3-VL proposal backbone; null, procedural, and episodic
  memory interventions; nine joint gain conditions; CLIP proposal/state
  features; benchmark action parsers and evaluators.
- **New trainable components:** one shared candidate success verifier and one
  binary Counterfactual Expansion Value gate.
- **Explicitly excluded:** primitive-specific gate, typed override, independent
  per-source verifiers, new visual crop network, end-to-end policy finetuning,
  and a learned closure generator. The typed override is excluded because its
  first MobiBench replication is significantly negative.

### System Overview

```text
state x
  -> three atomic memory interventions {0, P, E}
  -> atomic actions A0, AP, AE
  -> zero-decoding action closure K(A0, AP, AE, environment grammar)
       - legal parameter-free primitives
       - six ordered operation/value-target recombinations
  -> CEV decides whether to generate nine expensive joint-memory actions J
  -> shared candidate verifier scores atomic + closure + available J actions
  -> highest verified legal action
```

### Core Mechanism: Typed Action Closure

Let `C_gen(x)` contain the generated actions. Each parsed action is represented
as typed slots

```text
a = (operator, target, value, auxiliary arguments).
```

The closure is

```text
K(x) = K_primitive(environment grammar)
       union K_factor(A0, AP, AE).
```

`K_primitive` enumerates the fixed legal zero-parameter mobile actions HOME,
RECENT, BACK, COMPLETE, INCOMPLETE, WAIT, and four SCROLL directions. These are
independent of the target label and require no VLM call.

`K_factor` uses the six ordered source pairs `(s,t), s != t` from `{0,P,E}`:

```text
F_s_to_t = legal_bind(operator_s, value_s, target_t).
```

For Mind2Web, this binds CLICK/TYPE/SELECT semantics and text value from source
`s` to the coordinate or backend target from source `t`. Illegal or unparsed
bindings are masked. The closure is deterministic, has a fixed schema, and
never consults success labels. The same principle extends to mobile TYPE/TAP
arguments when those slots are present; parameter-free actions remain covered
by `K_primitive`.

Every closure candidate receives the same proposal embedding, action syntax,
UI geometry, state interaction, and candidate identity representation as a
generated candidate. One shared verifier estimates

```text
q_phi(x, a) = probability that candidate action a succeeds at state x.
```

It is trained from cached step-success labels on source-episode-disjoint folds
and selects `argmax_a q_phi(x,a)` at inference. Closure candidates are not
routed through a separate head.

### Supporting Mechanism: Value-Gated Joint Expansion

The cheap bank contains `{A0, AP, AE} union K(x)`. The nine joint-memory actions
are expensive because each requires another policy decode. A binary CEV gate is
trained only from cheap-bank scores, proposal agreement, action syntax, and UI
features to predict whether the joint oracle contains success unavailable to
the cheap oracle. A calibration-only threshold controls the target expansion
rate. At inference, closure is always present; CEV changes only whether all nine
joint drafts are generated.

### Representation Design

The verifier input concatenates frozen state context with candidate-local:

- CLIP proposal embedding and proposal-by-instruction/image interactions;
- typed action one-hot and bounded arguments;
- target/UI geometry;
- generated-source, primitive, or factor-pair identity.

The factor identity records the operation donor and target donor, while the
proposal and geometry encode the realized recombination. Hand-designed
cross-candidate disagreement is omitted in the frozen primary because prior
cross-benchmark evidence did not support it consistently.

### Training Recipe

1. Freeze the proposal backbone and memory sources.
2. Materialize atomic and joint generated actions per logged state.
3. Apply deterministic action closure without reading outcome labels.
4. Score every candidate with the benchmark evaluator to create binary success
   supervision.
5. Train one balanced shared verifier inside episode-disjoint folds.
6. Train CEV on source folds using J-only oracle rescue as its binary target;
   select its inference threshold on a disjoint calibration fold.

No policy gradients, theorem loss, or backbone update are required.

### Inference Path

1. Decode the three atomic actions in parallel.
2. Construct and deduplicate the legal closure candidates locally.
3. Score the cheap bank and compute CEV from cheap evidence.
4. If CEV clears its calibrated threshold, decode the nine joint actions.
5. Score the exposed candidates with the same verifier and execute the maximum.

With full expansion the method uses 12 model drafts, exactly matching existing
VERA. Under 75% expansion it averages 9.75 drafts; grammar and factor closure do
not increase model decodes.

### Failure Modes and Diagnostics

- **No factor is correct anywhere:** detect by closed-bank oracle; no selector
  can recover it, so this remains proposal-generation headroom.
- **Closure adds distractors:** compare generated-only and closed selection on
  states without a closure target; the accepted method requires concentrated
  rescue and limited non-closure harm.
- **Arbitrary recombination is illegal:** enforce typed binding rules and mask
  invalid pairs before scoring.
- **CEV misses J rescue:** report rescue recall and regret to oracle expansion;
  full expansion remains the accuracy endpoint.
- **Domain prior shift:** retain the already calibrated shift-triggered prior
  correction as a safeguard, without making it another contribution.

### Novelty and Elegance Argument

The method is not “add more candidates.” It defines a small, typed closure over
intervention-generated actions that targets a measured support failure: one
proposal may know what operation/value to perform while another grounds the
right target. Fixed primitives and factor bindings are two instances of the
same action-space completion operator. Because the same shared verifier scores
all candidates and the same CEV gate controls only expensive joint decoding,
the paper retains one dominant mechanism instead of accumulating routers.

Per the project constraint, this phase does not weaken or remove the proposal
because of unverified literature overlap. Novelty is judged here by mechanism
specificity and empirical behavior; collision checking is deferred.

## Claim-Driven Validation Sketch

### Claim 1: Action closure repairs support holes and improves realized success

- **Minimal experiment:** three-seed episode-disjoint generated-bank versus
  closed-bank OOF on Odyssey, full AndroidControl High, MobiBench extra, and
  Multimodal-Mind2Web Cross-Task.
- **Baselines / ablations:** generated 12-bank, primitive-only closure,
  factor-only closure, full closure, and strongest fixed candidate.
- **Metric:** strict step success and paired episode-clustered delta.
- **Required evidence:** positive realized closure gain on the registered mobile
  benchmarks and positive factor-closure gain on Mind2Web.

### Claim 2: Closure and adaptive expansion improve the accuracy-compute frontier

- **Minimal experiment:** 0/25/50/75/100% joint expansion with closure always
  available.
- **Baselines / ablations:** random expansion, score uncertainty, predicted
  cheap failure, uniform J subsets, CEV, and oracle expansion.
- **Metric:** success versus model drafts/state and normalized area under the
  frontier.
- **Required evidence:** closure shifts the zero-cost intercept upward and CEV
  retains most full-bank accuracy with fewer joint decodes.

## Experiment Handoff Inputs

- **Must-prove claims:** fixed and factorized closure create genuine support;
  one verifier realizes part of it; adaptive J decoding preserves a favorable
  accuracy-cost frontier.
- **Must-run ablations:** generated only, primitive only, factor only, full
  closure, atomic-only verifier, full J bank, and compute-matched gates.
- **Critical datasets / metrics:** Odyssey, AndroidControl High, MobiBench extra,
  Mind2Web Cross-Task; exact step success, support oracle, paired delta, drafts.
- **Highest-risk assumptions:** factor candidates can be distinguished reliably
  from distractors; factorized gains survive beyond oracle analysis; corrected
  fresh Odyssey generation retains closure value.

## Compute and Timeline Estimate

- **Factor-closure pilot:** CPU/one light GPU preprocessing plus three lightweight
  OOF verifier seeds; less than one day.
- **Staged closure frontier:** cached-feature CPU experiments; less than one day
  for three benchmarks and three seeds.
- **Fresh proposal generation:** dominated by the already running official
  Odyssey reconstruction; no simulator is required.
