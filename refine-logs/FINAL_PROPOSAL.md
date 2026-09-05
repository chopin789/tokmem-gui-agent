# CUMA: Counterfactual Utility-Guided Memory Arbitration for GUI Agents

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

- **H1 — Procedural abstraction:** ACT/ROLE codes provide a reusable,
  low-capacity control prior.
- **H2 — Episodic complementarity:** retrieved trajectories provide
  state-specific information unavailable in the procedural abstraction.
- **H3 — Relevance–utility gap:** naive fusion fails because semantic relevance
  does not identify beneficial action influence and sources can conflict.
- **H4 — Selective composition:** paired interventions can supervise a controller
  that selects, composes, or rejects memory under shift.

### Evidence status after the 2,000-state gate

H2 and the mechanism component of H4 remain supported: E contributes 55 unique
oracle successes and state-conditioned J contributes another 36 under the
frozen executor. The stronger implementation claim in H4 is not supported by
the current learner. Across three OOF seeds, its learned E/J switches are net
harmful relative to P; changing the calibration reference does not repair the
failure. This is a positive mechanism proposal with a falsified first
realization, not a completed ICLR method result. Controller iteration is frozen
on this cache to prevent test-guided redesign.

## Technical Gap and Thesis

CoMEM contributes continuous episodic compression; Mem-W contributes
memory-native latent representation; MementoGUI controls the online memory
lifecycle; FocusMem performs state-conditioned block readout and trust inside
latent memory. CMI already establishes intervention-effect scoring for selecting
individual text memories, and FluxMem already trains a best-structure classifier
from offline downstream rewards. CUMA therefore does not claim that
utility-aware selection alone is new. It addresses the remaining action-level
object: **how can exhaustive potential outcomes over heterogeneous,
representation-incompatible GUI memory interventions be distilled into a
gold-free controller that rejects harmful sources and learns a same-object joint
composition rather than only choosing a fixed structure?**

The method thesis is:

> Distill the paired potential outcomes of null, procedural, episodic, and
> calibrated joint interventions into one selective controller; execute memory
> only when its policy-conditional helpfulness exceeds a held-out risk threshold.

The novelty is the supervision and decision object, not another encoder or a
renamed attention gate.

## Method

### 1. Frozen intervention environment

Freeze and hash the tuple

```text
V = (policy pi_v, procedural source P_v, episodic source E_v,
     trajectory index R_v, composition implementation C_v, evaluator Q_v).
```

For state `x`, three atomic actions are directly executable:

```text
I_0(x) = pi_v(x)
I_P(x) = pi_v(x, P_v(x))
I_E(x) = pi_v(x, E_v(x)).
```

No part of `V` changes after outcomes are cached. Every shard and calibration
artifact stores `hash(V)`; a mismatch forces complete regeneration.

Here *counterfactual* has an operational, policy-conditional meaning: the
alternative memory arms for the same logged state are all materialized under a
controlled frozen executor. CUMA does not claim population-level causal effects
across policies, users, or environments, and it requires no untestable causal
identification assumption for these cached branch outcomes.

### 2. Calibrated joint teacher

Joint memory is a single semantic object `J`, not the full-gain corner. Define a
small joint-only gain lattice

```text
A = {0.25, 0.5, 1.0} x {0.25, 0.5, 1.0}
C(P,E;a_P,a_E) = [a_P gamma_P (LN(P)+t_P) ;
                  a_E gamma_E (LN(E)+t_E)],
```

where `t_P,t_E` are fixed versioned type embeddings and `gamma_P,gamma_E` are
frozen RMS calibrations that restore each normalized block to its atomic-source
reference scale. Evaluate all nine joint points under the same frozen policy
and choose

```text
a*(x) = lexicographic_argmax_(a in A) O(C(P,E;a))
I_J*(x) = pi_v(x, C(P,E;a*(x))).
```

Thus the offline teacher source set is exactly `{I_0,I_P,I_E,I_J*}`. The
deployed source is `I_Jhat`, instantiated by the controller's current gain
prediction; it is never silently assigned the outcome of `I_J*`. The full-gain
concat is only one teacher candidate and never has a separate source identity.
A joint-synergy label records whether `I_J*` beats all three atomic actions; it
is auxiliary supervision and analysis, not a second inference gate.

### 3. Policy-conditional ordinal outcomes

For each source `s in {0,P,E,J}`, record

```text
O_s = (task_or_step_success,
       action_type_correct,
       grounding_correct,
       standardized_gold_action_log_margin,
       negative_normalized_cost).
```

Compare tuples lexicographically, producing pairwise preferences
`r_st in {-1,0,+1}` and reference-relative labels
`c_s in {harmful,neutral,helpful}`. The validated primary uses null as the
safety reference; a procedural-default reference is a registered calibration
ablation. Task success dominates all proxies; action type/grounding and
standardized margin only break ties. This avoids a tuned cross-metric scalar
and explicitly defines utility as conditional on `V`.

### 4. One controller, one joint identity

CUMA first materializes the three atomic policy drafts in parallel, then receives
three inference-time descriptors `[d_0,d_P,d_E]`:

- pooled current state;
- ACT/ROLE posterior, margin, entropy, and Bank token summary;
- retrieval similarities/spread, episode metadata, pooled episodic latents;
- each draft's proposed action, parse status, bounded action arguments, and
  truncated policy text embedding;
- cross-source action-family and coordinate disagreement.

A small set-attention layer contextualizes the three descriptors. From the P/E
states, the same controller predicts gains `(a_hat_P,a_hat_E)` constrained to
`[0.25,1]^2`. It constructs the joint state

```text
h_J = MLP(h_P,h_E,h_P-h_E,h_P*h_E,a_hat_P,a_hat_E)
```

and only then applies shared utility/sign heads to `[h_0,h_P,h_E,h_J]`. Hence
`u_hat_J` denotes the calibrated joint that the predicted gains instantiate; it
cannot silently denote `PE(1,1)`.

### 5. Training

For non-tied pairs:

```text
L_pair = mean softplus(-r_st (u_hat_s-u_hat_t)).
```

For every training forward pass, quantize `a_hat` to its cached lattice point
and replace the J outcome by that **realized** branch before constructing
`r_st` and `c_s`. The oracle point `a*` supervises only the gain head. This
dynamic target closes the scored/executed identity even before gain prediction
is accurate. Additional supervision is

```text
L_sign = CE(c_hat_s,c_s)
L_gain = SmoothL1(a_hat,a*)
L_syn  = BCE(synergy_hat, synergy*)             # auxiliary
L_exec = CE(pi_v(y|x,C(P,E;a_hat)),y).
L = L_pair + lambda_s L_sign + lambda_g L_gain
             + lambda_y L_syn + lambda_e L_exec.
```

When enabled, `L_exec` sends gradients through the frozen policy to the
controller gains, but updates neither source nor policy. The current cached
primary uses the exact realized-lattice outcome as its executable surrogate and
reports `L_exec` as a pending closure ablation rather than claiming it was run.
In either form, the action scored as `J` and the action executed at test time
use `a_hat` from the same forward pass.

### 6. Selective calibration and inference

On a held-out fold, fit helpful-probability and utility-margin thresholds that
maximize non-null coverage under a declared negative-transfer risk. Persist the
thresholds with `hash(V)` and a calibration-split hash.

At inference:

1. generate the `0/P/E` atomic drafts in parallel and construct their
   policy-conditional descriptors;
2. predict joint gains and scores for `[0,P,E,J]`;
3. reject every non-null action below calibrated helpfulness/margin thresholds;
4. choose the highest eligible score, falling back to `0`;
5. if an atomic source wins, return its already materialized draft; if `J` wins,
   execute `C(P,E;a_hat)` from that same forward pass.

No gold label, outcome, lattice search, or future state is used at inference.

With a strong deployment default, the same calibration can instead control the
risk of switching away from P and retain P whenever no alternative clears the
budget. This is evaluated as a reference-relative ablation, not substituted for
the validated null-relative primary after looking at test labels.

### 7. Stagewise protocol

1. Freeze/hash `V` and task-disjoint folds.
2. Cache atomic outcomes, nine joint outcomes, `a*`, descriptors, pairwise and
   ordinal labels.
3. Train CUMA only; `V` remains frozen.
4. Fit and freeze the versioned selective calibration artifact.
5. Evaluate without upstream changes. Any change to `V` restarts stages 2–4.

### 8. Complexity and scope

The backbone, Bank-12, retriever, compressor, index, and injection code are
reused. CUMA is the only new trainable module. Target creation uses 12 cached
interventions per training state (three atomic plus nine joint), parallelized
offline. There is no online lattice search. Exact CUMA performs three parallel
atomic drafts, one controller pass, and only when `J` wins one additional joint
policy call. A deployment ablation replaces full atomic drafts with fixed-prefix
policy readouts; this is an explicit accuracy/latency comparison, not silently
assumed equivalence.

## Novelty Boundary

- **Versus FocusMem:** source-level paired potential outcomes and null-relative
  arbitration, rather than block-level trust/readout within latent memory.
- **Versus MementoGUI:** fixed memory sources and intervention choice, rather
  than online writing/compression/retrieval control.
- **Versus Mem-W:** no new memory representation or memory-native backbone.
- **Versus CoMEM:** episodic compression is a reused source, not the contribution.
- **Versus CMI:** offline-to-online distillation without gold task scoring,
  heterogeneous action interventions, and learned joint composition rather than
  online selection among individual text memories.
- **Versus FluxMem:** paired ordinal source supervision, explicit null-relative
  harm control, and continuous P/E composition rather than CE prediction of the
  best fixed memory structure.
- **Versus RUMS/CICL:** correctness-grounded GUI actions and executable joint
  source control rather than response-information gain or judge-based evidence
  card ranking.

## Claim-Driven Validation

### Claim 1 — Utility supervision improves both performance and safety

Compare CUMA against 0, P, E, full concat, similarity routing, and the identical
controller trained with relevance labels or end-task CE only. Report task/step
success, negative-transfer rate, oracle source regret, risk–coverage, calibration
error, latency, and paired confidence intervals. The decisive result is lower
regret/negative transfer at equal or higher success.

### Claim 2 — Procedural and episodic evidence are complementary

Before controller training, report the oracle headroom and unique-win coverage
of P, E, and J*. Then report CUMA recovery of those decisions on in-domain and
shifted tasks. The decisive result is nontrivial unique positive utility for both
P and E and measurable joint synergy captured by J.

### Claim 3 — Same-object joint calibration is necessary

At fixed controller capacity, ablate pairwise supervision, null action, lattice
teacher, gain distillation, `L_exec`, and versioned calibration. Compare J against
fixed `(1,1)` concat. The decisive result is that calibrated J reduces conflict
errors and the complete closure outperforms a generic gate.

## Experiment Handoff

- **First gate:** aligned oracle-headroom computation over `{0,P,E,J*}`.
- **Benchmarks:** AndroidControl-v2, GUI-Odyssey, and an online long-horizon GUI
  environment.
- **Statistics:** 3–5 seeds, paired bootstrap/McNemar, task/template/app-disjoint
  retrieval bank, exact artifact hashes.
- **Hypotheses to validate, not pre-emptively weaken:** episodic unique-win
  coverage, joint synergy mass, offline/online preference alignment, OOD
  calibration.

## Compute and Timeline

Intervention generation dominates cost but is embarrassingly parallel and
cacheable. Controller training is lightweight; no source retraining occurs.
Implementation order is versioned cache → oracle headroom → CUMA training →
selective calibration → long-horizon/OOD evaluation.
