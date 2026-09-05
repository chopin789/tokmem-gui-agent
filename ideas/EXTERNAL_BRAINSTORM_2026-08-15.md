# External GPT-5.4 xhigh Idea Review

## Executive verdict

The live ICLR object is to learn a GUI memory-intervention policy from replicated controlled outcomes, where the target is stable exact-success gain under executor nuisance rather than a one-shot winner label. The winning family is SCOPE: conservative replicated utility, action-bifurcation structure, and adaptive replication.

Explicitly reject continuous distillation from the old J lattice, generic DRO/risk-sensitive memory routing, and benchmark-only or determinism-only pivots.

## Candidate set

| Rank | Idea | Principle | Novelty | Feasibility | Evidence leverage | ICLR potential | Principal threat |
|---:|---|---|---:|---:|---:|---:|---|
| 1 | **SCOPE** | choose interventions by conservative replicated advantage | 8 | 8 | 9 | 8 | Counterfactual Search Routing + RSCB-MC + distributional policy learning |
| 2 | **BASIN** | penalize interventions that bifurcate into incompatible task-level action basins | 7 | 8 | 8 | 7 | trust gating plus structured classification |
| 3 | **PAIR-DIFF** | learn replica-invariant treatment-minus-baseline effect representations | 8 | 6 | 7 | 7 | invariant/counterfactual representation learning |
| 4 | **RACE** | acquire replicas only while stable-arm identity is unresolved | 6 | 9 | 7 | 6 | best-arm identification; likely a component rather than headline |
| 5 | **MOTIF** | replace raw J gains with repeat-stable composition motifs | 7 | 5 | 6 | 6 | bespoke discretized fusion |
| 6 | **INTERSECT** | require positive advantage across inferred nuisance groups | 6 | 7 | 6 | 6 | group DRO and distributional welfare |
| 7 | **SWITCH** | infer nuisance mode and condition memory routing on it | 6 | 5 | 5 | 5 | concept drift / MoE; runtime metadata may be uninformative |
| 8 | **CERT** | authorize E/J only with a positive replicated certificate over safe arms | 5 | 9 | 8 | 5 | RSCB-MC and CMI |
| 9 | **ORBIT** | stochastic-dominance tournament over replicated arms | 5 | 8 | 6 | 5 | pairwise ranking may be only better CE |
| 10 | **CONSENSUS** | distill only replica-consensus arm/action targets | 4 | 7 | 7 | 4 | weakened MOSAIC/self-consistency |

## Required minimal pilots

- **SCOPE:** 64 states, `{0,P,E,3–4 J}` arms, two nuisance blocks and two replicas; compare conservative policy to mean winner and best-arm CE on held-out nuisance blocks.
- **BASIN:** test whether basin entropy predicts held-out failure beyond mean success and success variance.
- **PAIR-DIFF:** test whether same-arm effect replicas cluster and improve low-data arm ranking over raw descriptors.
- **RACE:** replay adaptive versus uniform sampling and require at least 30% fewer executor calls at the same stable-arm decisions.

## Recommended integrated method

### SCOPE-BR: Stable Counterfactual Outcome Policy with Basin Regularization and Adaptive Replication

1. **Paired conservative utility:** estimate arm utility from replicated treatment-minus-baseline outcomes inside matched nuisance blocks.
2. **Basin stability regularization:** penalize interventions whose replicas scatter across incompatible canonical action basins.
3. **Adaptive replication:** allocate executor calls only where stable-arm identity remains unresolved; this is a data acquisition subroutine, not the deployment policy.

Do not add a continuous dose surface, a verifier, a runtime-mode MoE, or a broad robustness benchmark unless an independent pilot compels it.

## Success criteria

### Pilot

- At least 8–10 states have an E or J arm with positive conservative gain over P on held-out nuisance blocks.
- These gains survive the basin-stability requirement.
- SCOPE-BR visibly beats both mean-success labels and conservative utility without basin regularization.

### Paper

- On prospectively pinned unseen GUI states and nuisance blocks, exact success beats fixed P with a 95% confidence interval excluding zero.
- Selected E/J arms are net positive relative to P; the result cannot come only from `P -> 0` safety switches.
- The full method beats best-arm classification, conservative utility without the basin term, and an RSCB-style certificate controller.
- Adaptive replication materially cuts calls or is demoted.

## Stop criteria

- Fewer than roughly five states show positive conservative E/J gain over P in the first replicated subset.
- Basin instability adds no held-out predictive value and its ablation does not hurt policy performance.
- Adaptive replication does not reduce stable-arm uncertainty or executor budget.
- Non-procedural choices remain net negative and aggregate gain still comes from `P -> 0`.

## Likely preemptors

The closest collision is a combination rather than one exact paper: Counterfactual Search Routing for paired intervention labels, RSCB-MC for risk-sensitive abstention-aware memory control, Wasserstein policy learning for distribution-valued outcomes, CMI for causal memory usefulness, FocusMem/MementoGUI for frozen-GUI memory control, ATMem/STR-GRPO for contrasted memory rollouts, and FluxMem for offline arm evaluation plus selector training.

The contribution must therefore stay on the joint object: **matched replicated memory effects plus task-action bifurcation under executor nuisance**.
