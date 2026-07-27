# Repair Policy Learning for GUI Agents

**Date**: 2026-04-03
**Status**: refined proposal draft

## Problem Anchor
- **Bottom-line problem**: GUI agents will make mistakes under distribution shift; the missing capability is not only avoiding bad actions but recovering from already-entered mistake states without hidden rollback.
- **Must-solve bottleneck**: Current GUI recovery is dominated by backtracking, restart, or text reflection. These either discard progress, depend on checkpoint infrastructure, or do not learn a dedicated policy from mistake states.
- **Non-goals**: Replacing the base GUI agent, solving general safe RL, proving all mistakes are recoverable, or claiming forward recovery always beats backtracking.
- **Constraints**: Frozen base proposer, same GUI action space as the base agent, no out-of-band checkpoint restore at test time, benchmark-compatible training/evaluation.
- **Success condition**: From recoverable mistake states, a learned forward repair policy materially improves conditional task completion over frozen continuation, backtracking, and reflection/retry while preserving more pre-mistake progress.

## Technical Gap
Avoidance and guardrail work mainly estimates whether the next action is dangerous. Backtracking work rewinds to earlier checkpoints and re-executes. Reflection work uses language feedback across retries, not a dedicated policy trained for single-episode forward recovery. The missing object is a **goal-conditioned repair policy** that maps `(mistake state, original goal)` to a forward action sequence in the same GUI environment.

## Problem Formulation
We model GUI control as a partially observed MDP with state `s_t`, observation `o_t` (screenshot, accessibility tree, recent actions), goal `g`, and action `a_t` in the GUI action space.

- `pi_0(a | o_t, g, h_t)`: frozen base agent
- `pi_R(a | o_t, g, h_t)`: repair policy
- `q_phi(z | o_t, g, h_t)`: triage detector over `z in {nominal, repairable, irrecoverable}`

Let `V_pi(s, g)` denote success probability under policy `pi` with remaining budget. A state is:

- **nominal** if `V_pi0(s, g) >= tau_nom`
- **repairable mistake** if `V_pi0(s, g) < tau_fail` and `V_oracle(s, g) >= tau_rep`
- **irrecoverable** if `V_oracle(s, g) < tau_rep`

where `V_oracle` is estimated offline using a stronger search-based teacher on cloned environments.

The repair objective is:

`max_theta E_(s,g)~D_rep [ Success(pi_R from s under goal g within B steps) ]`

subject to:

- no environment reset or hidden checkpoint restore at test time
- repair uses the same action space as the base agent
- repair is only invoked on states classified as `repairable`

The online policy is:

- if `q_phi(repairable | o_t, g, h_t) > gamma_r`, act with `pi_R`
- else if `q_phi(irrecoverable | o_t, g, h_t) > gamma_i`, abstain / escalate
- else act with `pi_0`

## Method Thesis
A frozen GUI agent can be made substantially more robust by adding a small, separately trained **forward repair policy** plus a **repairability detector**, both trained from automatically mined mistake states and oracle-generated recovery demonstrations.

## Contribution Focus
- **Dominant contribution**: learning a dedicated forward repair policy for GUI agents from automatically induced mistake states
- **Supporting contribution**: an automated pipeline for mining and labeling repairable GUI mistake states for training and evaluation
- **Explicit non-contributions**: new base agent architecture, environment-specific symbolic planners, checkpoint-based rollback systems

## Proposed Method

### Complexity Budget
- **Frozen / reused backbone**: existing GUI proposer `pi_0`
- **New trainable components**: triage detector `q_phi`, repair policy `pi_R`
- **Tempting additions intentionally not used**: RL fine-tuning of the full agent, learned world model at inference, hidden rollback infrastructure

### System Overview
1. Run a frozen base GUI agent on benchmark tasks.
2. Automatically branch from nominal and failed prefixes using perturbation actions and weak-agent actions.
3. On each branched state, estimate `V_pi0` by continuing with the frozen base agent and `V_oracle` by search with a stronger teacher on environment clones.
4. Label states as nominal / repairable / irrecoverable.
5. For repairable states, keep successful forward recovery trajectories from the oracle as demonstrations.
6. Train `q_phi` on triage labels and `pi_R` on recovery demonstrations.
7. At test time, let `q_phi` decide whether to stay nominal, invoke repair, or abstain.

### Mistake-State Mining
Repair data must not rely on manual annotation.

We build mistake states from three automated sources:

1. **Alternative-action branching**: at each step in a successful or partially successful trajectory, execute top-k non-chosen actions from the base agent, same-type distractor actions, and common GUI confusions such as wrong button, wrong field, wrong tab, premature submit, or navigation detour.
2. **Weak-agent rollouts**: collect natural error states from smaller or earlier-checkpoint agents.
3. **Hindsight recovery prefixes**: when a stronger agent naturally self-recovers later in a trajectory, treat the post-mistake segment as a repair trajectory.

We keep a branched state only if it satisfies a **differential solvability filter**:

- frozen continuation from that state usually fails
- the teacher can still finish from that state using only ordinary GUI actions

This is the critical anti-leakage filter: it removes states where no recovery exists and states where the base agent did not actually need repair.

### Recovery Demonstrations
Use a stronger model as a teacher, but force it to produce **forward** recoveries in the same action space.

Teacher construction:

- frontier GUI/VLM agent or stronger closed model
- beam / best-of-N search on cloned environments
- task evaluator or programmatic success checker as acceptance signal
- optional progress heuristic to prefer trajectories that preserve existing progress

For each repairable state, keep:

- one or more successful recovery trajectories
- the shortest successful trajectory
- hard negatives from failed or unnecessarily long branches

This gives both positive demonstrations and preference data.

### Repair Policy
`pi_R(a | o_t, g, h_t)` shares the observation interface with the base agent but is trained only on repair states.

Recommended training recipe:

1. **Stage 1: SFT**
   behavior clone successful recovery trajectories
2. **Stage 2: preference refinement**
   apply DPO / pairwise ranking between successful oracle actions and failed or wasteful alternatives at the same repair state
3. **Stage 3: online DAGGER refresh**
   deploy `pi_0 + q_phi + pi_R`, collect failed repair attempts, and relabel them with the teacher

I would not make RL the center of the paper. It adds variance and muddies the claim. SFT plus preference refinement is the smallest adequate route.

### Triage Detector
The detector should answer **which regime am I in?**, not just **was the last action wrong?**

Train `q_phi` as a three-way classifier:

- `nominal`: base continuation succeeds
- `repairable`: base continuation fails, oracle succeeds
- `irrecoverable`: even oracle fails or side effects make safe completion impossible

Inputs:

- current screenshot / accessibility tree
- original goal
- recent action history
- optionally base-agent uncertainty or verifier score

Inference rule:

- invoke `pi_R` only when `P(repairable)` exceeds threshold
- hand back to `pi_0` once the detector returns to `nominal`
- abstain or escalate when `P(irrecoverable)` is high

This triage framing is cleaner than a binary “mistake detector” because it directly separates recoverable mistakes from dead ends.

### Integration with Existing Agents
Keep the base proposer frozen.

- Normal execution: `pi_0`
- Detected repairable state: switch to `pi_R` for up to `K` steps or until detector says `nominal`
- Detected irrecoverable state: stop, ask user, or trigger a benchmark-safe fallback

This makes the paper broadly compatible with existing agents and isolates the gain to the repair module.

## Hardest Technical Problems

### 1. Defining repairable mistakes without annotation leakage
If “mistake state” means any failed state, the task is ill-posed. If it means only synthetic one-click perturbations, it is too easy.

**Solution**:
- label states by base-vs-oracle differential solvability
- mix synthetic perturbations and natural weak-agent mistakes
- stratify by error depth and semantic type

### 2. Obtaining scalable recovery demonstrations in sparse-reward GUI tasks
A naive teacher will fail too often, and hand annotation will not scale.

**Solution**:
- use environment cloning plus search with a stronger model
- exploit benchmark evaluators for acceptance
- mine natural self-recoveries and refresh with DAGGER

### 3. Triggering repair at the right time
A bad trigger can destroy the paper: too sensitive wastes budget, too conservative misses the repair window.

**Solution**:
- triage over nominal / repairable / irrecoverable
- calibrate thresholds on held-out tasks
- use hysteresis and capped repair horizon `K`
- report trigger precision, recall, and takeover latency

## Novelty Positioning
- **vs. Recovery RL**: that line learns safety-oriented recovery zones and policies in RL control problems. Your setting is multimodal GUI control, goal-conditioned forward repair after task mistakes, and imitation/distillation rather than reward-maximizing safe RL.
- **vs. RACER**: closest conceptual precedent. But RACER is robotic manipulation with language-guided supervision, not GUI agents, not triage over repairability, and not evaluated on GUI benchmarks.
- **vs. Reflexion / Self-Refine**: those adapt behavior through text feedback or retries, not a dedicated learned repair policy executed inside the same episode.
- **vs. BEAP-Agent / BacktrackAgent**: these recover by rewinding. Your thesis is that forward recovery can preserve progress when rollback is unavailable or expensive.

## Fatal Risks
1. If the benchmark rarely enters recoverable mistake states, the effect will look small and detector-dominated.
2. If training mistakes are too synthetic, reviewers will call the setup unrealistic.
3. If the strongest baseline is “same teacher data, just mixed into more SFT for the base policy,” and that matches your result, the specialization story weakens.

The idea is not fatally flawed, but the paper can absolutely fail on evaluation design if you do not isolate these risks.
