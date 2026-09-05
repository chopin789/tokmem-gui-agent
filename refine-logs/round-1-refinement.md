# Round 1 Refinement

## Problem Anchor

- **Bottom-line problem:** Build a GUI-agent memory method that selects and
  composes abstract procedural knowledge and concrete episodic evidence by their
  effect on the current action, so complementary memory improves grounding
  without uncontrolled negative transfer.
- **Must-solve bottleneck:** Existing retrieval and fixed fusion optimize
  semantic relevance or representation quality but do not identify whether a
  memory intervention changes the current action correctly. This relevance–utility
  gap makes stale, near-miss, or mutually conflicting memories harmful.
- **Non-goals:** This project is not trying to invent another trajectory
  compressor, prove episodic memory useless, maximize context length, replace the
  GUI backbone, or present a benchmark-only paper.
- **Constraints:** Reuse the Qwen3-VL-4B policy, the trained Bank-12 source, the
  CoMEM-style episodic encoder/retriever, and existing trajectory assets. Add at
  most one new trainable controller plus source readouts. Preserve a focused
  ICLR-level method contribution.
- **Success condition:** Under matched data and compute, the learned controller
  must outperform every individual memory source and fixed fusion, reduce
  negative-transfer frequency relative to naive fusion, use episodic evidence
  on cases where it has positive counterfactual utility, abstain when all memory
  is harmful, and retain the pattern on in-domain and shifted long-horizon GUI
  tasks.

## Anchor Check

- **Original bottleneck:** similarity/relevance does not identify the causal
  action effect of a memory intervention.
- **Why the revision still solves it:** all source decisions are now supervised
  by paired intervention preferences on the same state, and both abstention and
  composition execute actions that were explicitly represented during target
  generation.
- **Suggestions rejected as drift:** no new retriever, compressor, working-memory
  stack, memory graph, or analysis-only reframing is introduced.

## Simplicity Check

- **Dominant contribution:** intervention-supervised source arbitration with an
  explicit no-memory action.
- **Components removed/merged:** raw utility regression is no longer the primary
  objective; full variance prediction is replaced by held-out selective
  calibration; synthetic conflict generation is secondary to natural conflict
  mining.
- **Unnecessary complexity rejected:** no second composition network is added.
  The same arbiter predicts source preference and two block gains.
- **Smallest adequate route:** all memory representations and the policy remain
  frozen; only one small controller learns decisions that the existing system
  lacks.

## Changes Made

### 1. Policy-conditional ordinal intervention utility

- **Reviewer said:** the scalar `J_s` is scale- and policy-dependent.
- **Action:** primary supervision is now a lexicographic outcome ordering and
  Bradley–Terry pairwise preference. Helpful/neutral/harmful labels relative to
  null provide abstention supervision. Any scalar value is auxiliary only.
- **Reasoning:** within-state comparisons require no cross-metric linear scale
  and correctly define utility as conditional on a versioned frozen policy.

### 2. Closed learnable composition

- **Reviewer said:** `PE` was a fixed-concat candidate.
- **Action:** the arbiter outputs procedural and episodic block gains. On natural
  disagreement states, a small fixed gain lattice is evaluated under the frozen
  policy to create an oracle composition target. The same continuous gated
  injection is used during training and inference.
- **Reasoning:** composition becomes a learned intervention without adding a
  second network or changing the memory encoders.

### 3. Hard stagewise version protocol

- **Reviewer said:** moving sources would invalidate cached utilities.
- **Action:** source/backbone/index hashes are frozen before target generation;
  any upstream change invalidates the cache. Arbiter training never changes an
  upstream source.
- **Reasoning:** the potential outcomes and learned policy refer to an identical,
  reproducible intervention environment.

## Revised Proposal

# Research Proposal: CUMA — Counterfactual Utility-Guided Memory Arbitration for GUI Agents

## Problem Anchor

- **Bottom-line problem:** Build a GUI-agent memory method that selects and
  composes abstract procedural knowledge and concrete episodic evidence by their
  effect on the current action, so complementary memory improves grounding
  without uncontrolled negative transfer.
- **Must-solve bottleneck:** Existing retrieval and fixed fusion optimize
  semantic relevance or representation quality but do not identify whether a
  memory intervention changes the current action correctly. This relevance–utility
  gap makes stale, near-miss, or mutually conflicting memories harmful.
- **Non-goals:** This project is not trying to invent another trajectory
  compressor, prove episodic memory useless, maximize context length, replace the
  GUI backbone, or present a benchmark-only paper.
- **Constraints:** Reuse the Qwen3-VL-4B policy, the trained Bank-12 source, the
  CoMEM-style episodic encoder/retriever, and existing trajectory assets. Add at
  most one new trainable controller plus source readouts. Preserve a focused
  ICLR-level method contribution.
- **Success condition:** Under matched data and compute, the learned controller
  must outperform every individual memory source and fixed fusion, reduce
  negative-transfer frequency relative to naive fusion, use episodic evidence
  on cases where it has positive counterfactual utility, abstain when all memory
  is harmful, and retain the pattern on in-domain and shifted long-horizon GUI
  tasks.

## Retained Hypotheses

- **H1:** Factorized ACT/ROLE codes are a reusable low-capacity procedural prior.
- **H2:** Retrieved trajectories contain complementary state-specific evidence.
- **H3:** Naive fusion fails because relevance and utility diverge and sources can
  conflict, not because episodic evidence lacks value.
- **H4:** Intervention-supervised arbitration can select, compose, or reject
  memory under distribution shift.

## Technical Gap

CoMEM addresses continuous episodic compression. Mem-W addresses latent
experiential/working representation. MementoGUI addresses online memory lifecycle
control. FocusMem addresses state-conditioned readout and trust within latent
memory. None of these definitions supplies the method studied here: observing
the same frozen GUI policy on the same state under a set of already materialized,
heterogeneous memory interventions and supervising a source-level decision with
their pairwise action effects, including an explicit no-memory action.

A relevance gate remains insufficient: similarity cannot determine whether a
near-miss episode changes grounding correctly, whether an abstract procedure
should override episode-specific evidence, or whether both should be rejected.
The missing mechanism is a policy-conditional intervention arbiter.

## Method Thesis

**A GUI policy should choose memory from paired potential outcomes of memory
interventions rather than relevance labels, and should execute joint memory only
through a composition action whose gains were calibrated on the same frozen
policy.**

This is the smallest adequate intervention because the memory encoders, index,
and policy already exist. Foundation-model log probabilities and executable GUI
actions allow intervention preferences to be generated without manual
memory-use annotation.

## Contribution Focus

- **Dominant contribution:** CUMA, a source-level arbiter distilled from a paired
  intervention matrix over fixed heterogeneous sources and no memory.
- **Supporting mechanism:** a two-gain composition action calibrated from a
  compact gain lattice on naturally conflicting states.
- **Non-contributions:** memory writing, retrieval, compression, Bank-12,
  Q-Former, and VLM representation learning are reused.

## Proposed Method

### Fixed Intervention Environment

Let `pi_v` be a versioned frozen GUI policy, `P_v` the Bank-12 procedural source,
`E_v` the retriever/compressor and index, and `C_v` the injection implementation.
The tuple `V=(pi_v,P_v,E_v,C_v)` is hashed into every target shard. CUMA uses four
corner interventions:

```text
I_0(x)  = pi_v(x)
I_P(x)  = pi_v(x, P_v(x))
I_E(x)  = pi_v(x, E_v(x))
I_PE(x) = pi_v(x, C_v(P_v(x), E_v(x); 1, 1)).
```

No parameter in `V` changes after the intervention cache is generated. Changing
any member invalidates all cached labels and descriptors.

### Policy-Conditional Outcome Ordering

For source `s`, record the outcome tuple

```text
O_s = (task_or_step_success,
       action_type_correct,
       grounding_correct,
       z_scored_gold_action_log_margin,
       -normalized_inference_cost).
```

Available task/step correctness fields are compared first; later fields break
ties. The log margin is standardized within benchmark and action family. This
lexicographic order yields pairwise labels `r_st in {-1,0,+1}` for every source
pair and ordinal labels `c_s in {harmful, neutral, helpful}` relative to `I_0`.
Utility is explicitly the potential outcome of a source under version `V`, not
an intrinsic property claimed to transfer unchanged after the policy changes.

### Natural Conflict Mining and Composition Lattice

The four corners identify states where P and E disagree in action family,
grounding target, or preference sign. Only on this natural-conflict/calibration
subset, evaluate the compact lattice

```text
G = {(a_P, a_E) : a_P,a_E in {0, 0.5, 1}}.
C(P,E;a_P,a_E) = [a_P * LN(P); a_E * LN(E)],
```

with fixed segment/type embeddings and attention masks. The best lattice point
under the same outcome order is `a*`. The joint-synergy label is positive when a
non-single joint point strictly beats `I_0`, `I_P`, and `I_E`. The lattice adds
at most nine cached forward passes only to conflict states and turns composition
into a measured action rather than an assumed benefit.

### CUMA Controller

The only new trainable module is a compact set transformer over four candidate
descriptors. It receives only inference-time quantities:

- current-state pooled representation;
- Bank ACT/ROLE posterior, margin, entropy, and token embeddings;
- episodic retrieval scores/spread, domain/age metadata, and pooled latent tokens;
- pairwise action-family disagreement and source confidence mismatch.

It produces:

- ordinal source scores `u_hat_s` for `{0,P,E,PE}`;
- helpful/neutral/harmful logits relative to null;
- composition gains `(a_hat_P,a_hat_E)` in `[0,1]^2`;
- a synergy logit used to decide whether the joint branch is eligible.

### Training Loss

For all non-tied source pairs, use Bradley–Terry preference learning:

```text
L_pair = mean_(s,t) softplus(-r_st * (u_hat_s-u_hat_t)).
```

Use ordinal cross-entropy `L_sign` for harmful/neutral/helpful labels. On the
natural-conflict subset, distill the best lattice gains and synergy decision:

```text
L_gate = SmoothL1(a_hat, a*)
L_syn  = BCE(synergy_hat, synergy*)
```

To close interpolation between lattice points, execute the predicted continuous
gains through the frozen policy and apply gold action loss only on conflict
states:

```text
L_comp = CE(pi_v(y | x, C(P,E;a_hat_P,a_hat_E)), y).
L = L_pair + lambda_s L_sign + lambda_g L_gate
             + lambda_y L_syn + lambda_c L_comp.
```

Gradients pass through the frozen policy to the gains/controller but never
update `V`. Thus the object optimized during training is exactly the gated joint
injection used at inference.

### Selective Inference

Abstention is learned as selective prediction, not an uncertainty heuristic.
On a held-out calibration fold, choose a helpful-probability/margin threshold
that minimizes empirical negative-transfer risk at a declared coverage. At test
time:

1. score the four actions;
2. if no non-null action passes the calibrated helpful threshold, use `I_0`;
3. if `PE` wins and synergy is positive, execute
   `C(P,E;a_hat_P,a_hat_E)`;
4. otherwise execute the best eligible single source.

The controller never observes gold outcomes at inference.

### Stagewise Training Protocol

1. **Source freeze:** select and hash policy, Bank-12, episodic encoder/index,
   injection code, dataset split, and evaluation parser.
2. **Intervention cache:** generate four corner outcomes/descriptors out of fold;
   mine natural conflicts and generate their 3x3 composition lattices.
3. **Arbiter distillation:** train only CUMA with pairwise, sign, gate, synergy,
   and frozen-policy composition losses.
4. **Selective calibration:** set abstention threshold on a disjoint held-out
   fold; freeze it before test.
5. **Evaluation:** no source, parser, or policy changes are allowed. Any upstream
   change starts a new version and regenerates stages 2–4.

### Why This Is Not FocusMem or MementoGUI

- FocusMem learns block-level content/readout/trust inside latent memory using
  downstream supervision. CUMA compares policy outcomes of fixed heterogeneous
  sources and no memory, then distills a source intervention decision.
- MementoGUI controls online memory writing, selection, compression, and
  retrieval. CUMA leaves the memory lifecycle fixed and arbitrates already
  materialized source actions.
- Mem-W learns memory-native representations. CUMA does not learn a new memory
  representation.

The distinctive object is the paired potential-outcome matrix, not a gate
architecture.

### Failure Handling

- **All memories harmful:** calibrated abstention selects no memory.
- **No oracle headroom:** this falsifies the method precondition and is exposed
  before controller training, rather than hidden by aggregate averages.
- **Noisy ties:** pairwise ties are excluded from Bradley–Terry and retained as
  neutral ordinal supervision.
- **Sparse synergy:** balanced sampling retains joint-positive states; H2/H4 are
  evaluated through coverage and utility, not assumed from frequency alone.
- **Version drift:** hash mismatch rejects stale caches.

## Claim-Driven Validation

### Claim 1: Intervention supervision yields safer and stronger source arbitration than relevance/trust supervision

- Compare CUMA with no memory, Bank-12, CoMEM, full concat, similarity routing,
  and the identical controller trained by relevance or action CE only.
- Report task/step success, negative-transfer rate, source-choice regret to the
  per-state oracle, and risk–coverage with paired bootstrap intervals.
- Decisive result: lower regret and negative transfer at equal/higher task
  success, attributable to pairwise intervention labels at fixed capacity.

### Claim 2: Procedural and episodic evidence has distinct positive utility, and calibrated joint injection captures complementary states

- First report oracle headroom over `{0,P,E,PE}` and the gain lattice.
- Measure positive-utility coverage for P and E, synergy coverage, performance
  conditional on source, and OOD source-choice calibration.
- Decisive result: both sources uniquely win on nontrivial subsets, joint lattice
  points win on a measurable subset, and CUMA recovers those decisions.

### Claim 3: The full training–inference closure is necessary

- Ablate pairwise labels, explicit null, gain lattice, continuous composition
  loss, and versioned cache discipline while holding capacity fixed.
- Decisive result: pairwise labels reduce oracle regret; null reduces negative
  transfer; calibrated gains beat fixed concat on conflict states.

## Experiment Handoff Inputs

- **Gate before full training:** compute oracle headroom and source-win coverage
  from aligned corner predictions.
- **Core datasets:** AndroidControl-v2 plus GUI-Odyssey and one online
  long-horizon benchmark.
- **Core metrics:** task success, Step-SR, negative transfer, source-choice
  regret, risk–coverage, calibration error, source coverage, synergy coverage,
  latency, and parameters.
- **Statistical protocol:** 3–5 seeds, paired bootstrap/McNemar where applicable,
  template/episode/app-disjoint retrieval indices, and versioned artifacts.
- **Primary risks to test, not downplay:** offline preference/online return
  alignment; episodic unique-win coverage; synergy mass; OOD calibration.

## Compute and Timeline

- Four corner passes per example are cacheable and parallelizable.
- The 3x3 gain lattice is restricted to natural conflict/calibration states.
- CUMA training is small; frozen-policy composition forwards and online
  evaluation dominate compute.
- Expected implementation order: aligned intervention cache → oracle headroom →
  pairwise controller → gain composition → selective calibration → online/OOD.

