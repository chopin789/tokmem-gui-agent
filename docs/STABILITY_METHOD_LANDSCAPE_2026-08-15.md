# Stability-Aware Memory Intervention: Method Landscape

Snapshot date: 2026-08-15.

## Empirical trigger

The historical one-shot J lattice and a current exact-grid execution disagree sharply, while two current executions agree on success for 98.15% of 324 state-gain pairs. Cached historical predictions still score correctly. This creates a method question that is different from ordinary retrieval uncertainty:

> For a fixed state and memory intervention, what policy should be learned when the intervention's action outcome is a distribution induced by otherwise task-irrelevant execution nuisance?

The observation does not disprove that composition can help. It disproves treating the historical one-shot J label as a stable target.

## Three neighboring literatures

### 1. Memory utility and routing

| Work | Relevant contribution | Boundary for a new method |
|---|---|---|
| [CMI](https://arxiv.org/abs/2605.17641) | No/with/perturbed-memory interventions and causal-usefulness scoring | Intervention utility is prior art; it does not model replicated executor-conditioned outcome distributions. |
| [CICL](https://arxiv.org/abs/2606.08151) | Decision-aware context uplift, necessity, negative-transfer risk | Decision-aware selection is prior art; it uses ranks/judges rather than replicated GUI potential outcomes. |
| [RUMS](https://arxiv.org/abs/2604.14473) | Response-distribution utility and an empty-set option | Response awareness is prior art; the utility is predictive entropy rather than execution-stable correctness. |
| [FluxMem](https://arxiv.org/abs/2602.14038) | Evaluate candidate memory structures and learn the best structure | Best-arm classification is prior art and is exactly the lossy target to avoid. |
| [MemRouter](https://arxiv.org/abs/2605.00356) | Lightweight learned write-side memory admission | Efficient routing is prior art; it does not estimate treatment-outcome distributions. |
| [BoundaryRouter](https://arxiv.org/abs/2605.07180) | Routes by retrieved early behavioral experience | Experience-based routing is prior art; no within-treatment nuisance replication. |
| [RSCB-MC](https://arxiv.org/abs/2604.27283) | Risk-sensitive contextual-bandit memory control with abstention | Merely adding risk or abstention to a memory controller is not enough. |
| [FocusMem](https://arxiv.org/abs/2608.04530), [MementoGUI](https://arxiv.org/abs/2605.18652) | Trust gating and adaptive memory for GUI agents | Broad learned GUI memory control is occupied. |

### 2. Robust and distributional offline policy learning

| Work | Relevant contribution | Boundary for a new method |
|---|---|---|
| [Si et al., ICML 2020](https://proceedings.mlr.press/v119/si20a.html) | Distributionally robust policy learning under covariate shift | Generic DRO over logged bandit data is prior art. |
| [Yang et al., AISTATS 2023](https://proceedings.mlr.press/v206/yang23f.html) | Conservative conditional reward distributions in offline policy gradients | A conservative reward head alone is not novel. |
| [Sakhi et al., ICML 2023](https://proceedings.mlr.press/v202/sakhi23a.html) | PAC-Bayesian confidence improvement over a logging policy | Generic confidence-bound policy learning is occupied. |
| [Gabbianelli et al., ALT 2024](https://proceedings.mlr.press/v237/gabbianelli24a.html) | Asymmetric tail control for importance-weighted offline learning | Lower-tail estimation by itself is insufficient. |
| [Ryu et al., COLT 2025](https://proceedings.mlr.press/v291/ryu25a.html) | Variance-adaptive betting bounds and freezing | Variance-adaptive selection is established. |
| [Robust Policy Learning under Concept Drifts](https://openreview.net/forum?id=TbRFc2HPoN) | Conditional-outcome shift with doubly robust evaluation | Treating runtime as ordinary concept drift risks a generic rebranding. |
| [Policy Learning with Distributional Welfare](https://arxiv.org/abs/2311.15878) | Welfare functionals of joint potential-outcome distributions | Distributional welfare is established outside agents. |
| [Wasserstein Policy Learning for Distributional Outcomes](https://arxiv.org/abs/2606.19117) | Policy learning when each potential outcome is distribution-valued | “Outcomes are distributions” is not independently novel. |

### 3. Deterministic model execution

| Work | Relevant contribution | Boundary for a new method |
|---|---|---|
| [LLM-42](https://arxiv.org/abs/2601.17768) | Verified-speculation inference with fixed-shape replay to guarantee deterministic tokens | Eliminating runtime nondeterminism is a systems contribution and does not decide which memory intervention is beneficial. |
| [Deterministic Inference across Tensor Parallel Sizes](https://arxiv.org/abs/2511.17826) | Bitwise reproducibility across tensor-parallel configurations | Cross-configuration determinism is occupied; a learning method must use rather than merely remove variability. |

## The unoccupied intersection

No verified work in this search jointly does all of the following:

1. treats heterogeneous memory choices as controlled interventions on one frozen multimodal action policy;
2. repeats the same state-intervention pair across explicitly registered execution environments;
3. separates a stable memory effect from executor-sensitive action bifurcation;
4. learns a single deployment policy whose supervision is a nuisance-indexed potential-outcome distribution;
5. spends replication adaptively where the identity of the beneficial intervention is unresolved.

This is a narrower and more defensible novelty target than “robust memory routing.”

## Candidate method primitives

### A. Nuisance-Indexed Potential Outcome Set

For state `x`, memory arm `m`, and registered execution condition `z`, record `Y(x,m,z)` and an action-equivalence basin `B(x,m,z)`. The target is not an average reward scalar but the empirical potential-outcome set across `z`.

### B. Stable Advantage

Compare each arm to no memory within the same nuisance block:

`A(x,m,z) = Y(x,m,z) - Y(x,0,z)`.

Paired blocking removes nuisance effects shared with the null arm. A stable intervention requires a positive lower functional of `A`, not merely a positive marginal mean.

### C. Action-Bifurcation Penalty

Two arms with equal success frequency differ if one yields a single consistent correct basin and the other flips among incompatible actions. Penalize conditional basin entropy or disagreement only when it changes task-equivalent action basins.

### D. Adaptive Counterfactual Replication

Allocate new executor replicas to state-arm pairs whose confidence intervals can still change the optimal stable arm. This connects data acquisition to the final policy decision rather than uniformly multiplying inference cost.

## Candidate families before external review

| Candidate | Core | Novelty risk | Empirical gate |
|---|---|---|---|
| **SCOPE**: Stable Counterfactual Outcome Policy Estimation | paired nuisance-blocked advantages + basin-aware lower utility + adaptive replication | Could collapse to robust bandit if basin and paired nuisance structure do no work | Some E/J arms retain positive blocked lower utility; SCOPE beats mean/best-arm labels on held-out nuisance conditions |
| **BASIN**: Bifurcation-Aware Stable Intervention Network | predict action-basin distribution, then choose intervention maximizing probability mass on stable correct basins | Distributional classifier may look incremental | Basin entropy predicts transfer failure beyond success variance |
| **INTERSECT**: Cross-Environment Intervention Intersection | choose only arms with positive advantage across learned nuisance environments | Risk of being group DRO with memory names | Learned nuisance groups must transfer to unseen executor conditions |
| **RACE**: Replication-Adaptive Counterfactual Estimation | sequentially acquire replicas until arm identity is certified | May be viewed as data-efficiency companion rather than main method | Same decisions and performance with substantially fewer executor calls |
| **VETO**: Null-Anchored Stability Certificate | gate memory only when a paired lower bound beats null | Too close to confidence-aware abstention | Needs a nontrivial representation/basin result to survive novelty review |

## Current ranking prior to external ideation

1. **SCOPE**, provided it integrates paired null blocking, task-equivalent action basins, and decision-adaptive replication into one objective.
2. **BASIN**, if basin instability has independent predictive value.
3. **RACE**, likely as a necessary subroutine of SCOPE rather than a standalone paper.
4. **INTERSECT**, only if nuisance environments can be inferred rather than hand-declared.
5. **VETO**, useful baseline but currently too close to existing risk-sensitive routing.

## Non-negotiable falsification contract

- Pin software, kernel, batching, device, and sharding metadata before collecting a successor dataset.
- Use paired null and treatment executions in the same nuisance block.
- Reserve unseen nuisance blocks and unseen GUI states for prospective evaluation.
- Do not reuse the historical one-shot J lattice as a training label.
- If no E/J arm has a positive registered lower-tail advantage on the first replicated subset, the heterogeneous-composition branch stops; the general stability-learning question may continue on other intervention arms only if independently supported.
