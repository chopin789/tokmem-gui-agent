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
- **H3:** The observed failure of naive fusion is a utility-estimation and
  conflict-resolution failure, not evidence that episodic information lacks
  value.
- **H4:** Counterfactual source supervision can teach a controller to select,
  compose, or reject memory under distribution shift.

## Technical Gap

CoMEM compresses retrieved trajectories into continuous prefix tokens; Bank-12
learns compact ACT/ROLE codes; recent latent-memory systems add state-conditioned
readout or trust gating. These mechanisms answer what to store and how to inject
it, but they generally train memory through the final action loss or relevance
labels. They do not supervise the controller with the observed difference
between the same policy acting on the same state under alternative memory
interventions.

Naive concatenation is insufficient because source relevance is not source
utility. A semantically similar trajectory may recommend a wrong control in the
current layout; a correct procedural prior may conflict with episode-specific
evidence; both memories may be worse than using none. The smallest adequate
intervention is therefore not another encoder. It is a utility-calibrated source
controller with an explicit abstention option.

Two routes were considered:

- **Route A — Relevance/trust gate:** predict weights from the current state and
  memory embeddings. This is simple but too close to existing latent-memory
  gates and lacks direct supervision for negative transfer.
- **Route B — Counterfactual utility arbitration:** expose the same training
  state to each memory source, measure the action advantage, and distill these
  source utilities into a small controller. This gives a sharper technical claim
  and a distinct training signal. Route B is selected.

## Method Thesis

- **One-sentence thesis:** A GUI agent should route memory by the measured
  counterfactual action utility of each source—not semantic similarity—and
  should compose memories only when their joint intervention outperforms either
  source and no memory.
- **Why this is the smallest adequate intervention:** The procedural and
  episodic encoders already exist; only their utility decision is missing.
- **Why timely:** Foundation-model policies make source-conditioned rollouts and
  log-likelihood probes available as supervision, allowing the controller to
  learn from interventions without human memory-use labels.

## Contribution Focus

- **Dominant contribution:** Counterfactual Utility-Guided Memory Arbitration
  (CUMA), a controller trained from paired memory interventions over the source
  set `{none, procedural, episodic, procedural+episodic}`.
- **Supporting contribution:** A controlled memory-conflict curriculum that
  creates relevant, stale, near-miss, shuffled, and cross-source-conflict
  episodes to identify negative transfer and train abstention.
- **Explicit non-contributions:** Bank-12, trajectory retrieval, Q-Former
  compression, and the VLM backbone are reused components, not novelty claims.

## Proposed Method

### Complexity Budget

- **Frozen/reused:** Qwen3-VL-4B backbone, Bank-12 embeddings and routing
  interface, trajectory index, and CoMEM-style episodic compressor after source
  calibration.
- **New trainable component:** one set-valued utility controller `g_phi` with a
  shared source scorer, cross-source interaction layer, utility/uncertainty
  heads, and a null-memory candidate.
- **Intentionally excluded:** a new retriever, a new Q-Former, a memory graph,
  an additional planner LLM, and end-to-end backbone tuning.

### System Overview

```text
current state x = instruction + screenshot + action history
             |
             +--> null candidate m_0
             +--> Bank-12 procedural candidate m_P
             +--> retrieved/compressed episodic candidate m_E
             +--> composed candidate m_PE
                         |
     source descriptors + state descriptor + pairwise conflict features
                         |
                  CUMA controller g_phi
             predicted utility and uncertainty
                         |
             choose argmax source if utility > delta
                  otherwise choose null
                         |
       inject only selected memory into frozen GUI policy
                         |
                      action
```

### Counterfactual Utility Targets

For a training state `x` with target action `y`, run the same frozen/calibrated
policy under each intervention `s` in `S={0,P,E,PE}`. Define a task-aligned score

```text
J_s = w_exact * exact_success_s
    + w_type  * action_type_success_s
    + w_coord * grounding_success_s
    + w_ll    * normalized_log_p_s(y)
    - w_cost  * inference_cost_s.
```

The counterfactual advantage is `A_s = J_s - J_0`, with `A_0=0`. Targets are
generated out-of-fold so the utility controller cannot memorize advantages from
the same fold used to calibrate a source. Online trajectories may replace the
offline score with task return while keeping the same interface.

### Source Representation and Conflict

Each candidate becomes a descriptor token:

- null: learned null embedding and current-state representation;
- procedural: ACT/ROLE posterior, entropy, margin, selected Bank-12 embeddings,
  and state representation;
- episodic: retrieval similarities and spread, memory age/domain metadata,
  pooled continuous tokens, and state representation;
- composition: pooled P/E descriptors plus disagreement features.

The controller is permutation-aware over source tokens. Pairwise features expose
action-family disagreement, source confidence mismatch, and retrieval ambiguity.
These are inputs to utility prediction, not hand-coded routing rules.

### Training Objective

The controller predicts utility `u_hat_s`, uncertainty `sigma_s`, and a source
distribution `q_phi(s|x,M)`. Training uses:

```text
q*_s = softmax(J_s / tau)
L_rank = KL(q* || q_phi)
L_value = mean_s Huber(u_hat_s, A_s)
L_risk = sum_s q_phi(s) * max(0, -A_s + margin_s)
L = L_rank + lambda_v L_value + lambda_r L_risk.
```

`L_risk` makes selecting a harmful memory more expensive than abstaining. The
controller is trained on natural memories plus intervention variants: shuffled,
stale, near-miss, and adversarially retrieved episodes. No artificial variant is
labeled harmful by construction; its label comes from measured `A_s`.

### Inference

The existing sources construct `m_P` and `m_E`. The small controller scores all
four candidates. It selects `argmax u_hat_s` only when the lower confidence bound
`u_hat_s - kappa*sigma_s` exceeds the abstention threshold; otherwise it selects
null. The chosen source alone is injected into the frozen policy. The `PE`
candidate is therefore used only when composition has learned positive joint
utility.

### Why This Is Not a Generic Gate

A relevance gate is trained indirectly by action loss or with relevant/irrelevant
labels. CUMA's supervision is the paired outcome of source interventions on the
same state. It predicts *advantage over no memory*, includes composition as a
separate counterfactual action, and calibrates abstention through measured
negative transfer. The novelty resides in the target and decision semantics,
not in renaming an attention layer.

### Failure Modes and Diagnostics

- **No source has positive utility:** select null; report coverage and risk.
- **Procedural/episodic conflict:** use the learned joint descriptor and utility
  uncertainty; do not concatenate by default.
- **Utility labels are noisy:** combine exact action indicators with normalized
  likelihood, use repeated seeds/rollouts, and report label stability.
- **Policy improvement changes utility:** refresh counterfactual targets after a
  source checkpoint changes; keep controller/source version hashes.
- **Controller collapses to one source:** balance by utility strata rather than
  source identity and measure per-source oracle headroom.

### Novelty and Elegance Argument

CUMA does not compete with CoMEM or Bank-12 as a new representation. It turns
them into interventions and learns which intervention helps. It differs from
latent trust gates by using observed cross-source action advantages, a no-memory
baseline, and composition utility. One controller directly solves the failure
point revealed by naive fusion while leaving the expensive memory encoders and
policy unchanged.

## Claim-Driven Validation Sketch

### Claim 1: Counterfactual utility routing prevents harmful memory use while preserving useful episodic and procedural gains

- **Minimal experiment:** On AndroidControl and a task-success GUI benchmark,
  compare CUMA with null, Bank-12, CoMEM, fixed concat, similarity routing, and a
  same-capacity relevance gate using identical source checkpoints.
- **Metrics:** task/step success, negative-transfer rate relative to null,
  selective risk–coverage, source-choice regret against the per-example oracle,
  and bootstrap confidence intervals.
- **Expected evidence:** CUMA lowers negative transfer and oracle regret while
  outperforming every fixed source and ordinary gate.

### Claim 2: Procedural and episodic memories are complementary, and composition is beneficial exactly on positive-interaction states

- **Minimal experiment:** Full paired intervention matrix over
  `{0,P,E,PE}` under natural, stale, near-miss, and OOD retrieval conditions.
- **Metrics:** fraction with `A_P>0`, `A_E>0`, and super-additive/joint utility;
  accuracy conditional on selected source; utility calibration; transfer across
  apps/tasks.
- **Expected evidence:** distinct subsets benefit from P and E, a measurable
  subset benefits most from PE, and CUMA learns those partitions rather than
  defaulting to one source.

### Claim 3: The counterfactual target, rather than controller capacity, causes the gain

- **Minimal experiment:** Keep architecture and parameters fixed while replacing
  intervention utility targets with semantic relevance labels, end-task CE only,
  or heuristic similarity thresholds.
- **Metric:** negative-transfer rate and oracle regret at matched coverage.
- **Expected evidence:** direct utility supervision dominates alternate labels,
  establishing the mechanism rather than merely adding a router.

## Experiment Handoff Inputs

- **Must-prove claims:** CUMA beats every fixed source; useful episodic states
  exist; composition has positive utility on a nontrivial subset; abstention
  reduces negative transfer; gains come from counterfactual targets.
- **Must-run ablations:** null/P/E/PE, random and oracle source choice,
  relevance-gate target, removal of uncertainty, removal of conflict variants,
  parameter-matched router.
- **Critical data/metrics:** AndroidControl-v2, GUI-Odyssey, one online
  long-horizon benchmark; task success, Step-SR, negative transfer, oracle regret,
  calibration, latency, and source coverage.
- **Highest-risk assumptions:** offline action metrics approximate task utility;
  episodic positive-utility coverage is large enough; source utility transfers
  across policy and benchmark shifts.

## Compute and Timeline Estimate

- Counterfactual target generation: four source-conditioned passes per example,
  parallelizable and cacheable; approximately 4x one evaluation sweep.
- Controller training: less than one H100-day after descriptors/targets are
  cached.
- Source calibration and multi-seed online evaluation dominate compute.
- Implementation sequence: target cache and oracle analysis, controller, conflict
  curriculum, then long-horizon evaluation.

