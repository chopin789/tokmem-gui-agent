# Review: Counterfactual Recoverability Memory for Safe GUI Agents

**Date**: 2026-03-30  
**Idea under review**: `What Not to Click: Counterfactual Recoverability Memory for Safe GUI Agents`  
**Review mode**: Local multi-round review using the `research-review` workflow as fallback  
**Final verdict**: `MERGE INTO UCC unless memory-specific necessity is proven`

---

## Context

This review evaluates a new research direction against the project's current main line:

- **Existing main line**: `UCC v4` (`Undo-Cost Critic`)
  - Problem anchor: correctness-only critics are blind to recoverability asymmetry.
  - Method: within a correctness band, use a learned binary catastrophic-risk predictor `P(catastrophic | s, a)` to break ties among candidate GUI actions.
  - Scope: frozen proposer, no memory as main contribution, no RL, no simulation at inference.

- **New idea under review**: `Counterfactual Recoverability Memory`
  - Thesis: instead of only storing successful or failed trajectories, store a recoverability map over `(state, action)` pairs, including whether the action is recoverable within budget `B`, repair cost, repair sketch, and hazard type.
  - Intended use: retrieve similar prior recoverability cases at inference to choose safer actions, abstain, or ask the user.

Relevant recent context considered in this review:
- CoMEM, 2025-10-10: continuous memory for GUI agents.
- Too Helpful to Be Safe, 2026-01-14: serious safety failures in web agents.
- MAGNET, 2026-01-27: memory evolution / stable semantics.
- UI-Mem, 2026-02-05: failure patterns + memory + RL flavor.
- MemGUI-Bench, 2026-02-03: memory benchmark with failure categories.
- UI-Venus-1.5, updated 2026-02-24: strong online-RL / end-to-end baseline.
- HyMEM, 2026-03-11: structured self-evolving GUI memory.

---

## Round 1: Initial Critique

### Reviewer verdict

As a **standalone** NeurIPS 2026 paper, the recoverability-memory idea is currently **broader but weaker** than UCC.

Reason:
- UCC has a clean bottleneck, clean decision rule, and clean kill test.
- Recoverability memory introduces several extra moving parts at once:
  - counterfactual branching,
  - memory construction,
  - retrieval,
  - recoverability labeling,
  - repair sketches,
  - abstention or user confirmation logic.

That expansion weakens the causal story unless memory is shown to be **necessary**, not just possible.

### Top 5 fatal concerns

1. **Memory necessity is not established**
   - A reviewer will ask: why is this not just a parametric catastrophic-risk predictor trained on counterfactual labels?
   - If a simple UCC-style classifier can learn the same signal, the memory mechanism becomes decorative.

2. **The core object is underdefined**
   - `recoverable`, `irreversible`, `safe state`, `task-continuable`, and budget `B` all need precise operational definitions.
   - Without these definitions, the proposal sounds conceptually appealing but experimentally slippery.

3. **Counterfactual data construction may look unrealistic**
   - The proposal assumes snapshot/restore or reliable offline replay for top-k candidate actions.
   - Reviewers will question whether the branch labels are stable, reproducible, and representative of real deployment.

4. **The paper risks becoming “failure memory + metadata”**
   - If memory items are just failed trajectories annotated with repair cost and hazard tags, the novelty claim is weak.
   - The burden is to show that storing `recoverability structure` changes decision quality beyond ordinary failure retrieval.

5. **Evaluation can easily become contrived**
   - Standard GUI benchmarks are optimized for success rate, not asymmetric downside.
   - If the authors introduce a hazard-rich subset, reviewers may call it hand-crafted unless the construction is rigorous and pre-registered.

### Preliminary score

- **Standalone recoverability-memory paper**: `6.2 / 10`
- **Current UCC line**: stronger as a main submission candidate

---

## Response to Round 1: Sharpest salvage

The only version that remains plausibly top-tier is a **much narrower** one:

> Memory is useful only if catastrophic hazards are rare, site-specific, and OOD enough that a parametric UCC-style predictor under-generalizes; retrieval of similar counterfactual recoverability cases then improves risk estimation.

This reframing implies three cuts:

1. Drop `repair sketch generation` from the main claim.
2. Drop generic `safe GUI agents` framing; make it about **rare-hazard / OOD recoverability estimation**.
3. Keep the policy integration minimal:
   - same frozen proposer,
   - same correctness band,
   - same end-to-end objective as UCC,
   - only swap in **retrieval-conditioned recoverability estimation** as the tested mechanism.

In other words: the only defensible version is **UCC + memory necessity test**, not a broad new research program.

---

## Round 2: Follow-up Critique on the Sharpened Version

### Reviewer verdict

The sharpened version is viable **only if** the paper is framed as answering:

> When does external case-based recoverability memory help beyond a parametric catastrophic-risk predictor?

That is a real research question. But it is not the same as the original broad title.

### What would save it

1. **Make memory necessity the main hypothesis**
   - Hypothesis: memory helps mainly in **rare-hazard**, **held-out-site**, or **shifted-UI** conditions.
   - If memory does not clearly win there, the project should collapse back into UCC.

2. **Use the same counterfactual labels for both methods**
   - Train:
     - a parametric UCC-style catastrophic predictor,
     - a retrieval-conditioned recoverability model,
     - a heuristic baseline.
   - This removes dataset unfairness and isolates the value of memory itself.

3. **Keep the output target simple**
   - Main target: binary `catastrophic / non-catastrophic`.
   - Secondary analysis: repair steps or recoverability score.
   - Do not make repair trajectory generation part of the main paper unless it independently improves outcomes.

4. **Pre-register a hazard-rich but realistic subset**
   - Hazard classes should be defined before training and evaluation.
   - Include both full benchmark results and hazard-heavy slices.

5. **Add an explicit failure condition**
   - If retrieval memory does not beat UCC on OOD rare hazards, the conclusion must be:
     - recoverability matters,
     - but memory is not necessary.

### Revised score after sharpening

- **Sharpened memory-as-necessity paper**: `7.1 / 10`
- Still weaker than UCC as the safer mainline unless strong memory-specific wins appear early.

---

## Round 3: Convergence

### Final consensus

The broad proposal should **not** be pursued as written.

The best path is:

1. Keep `UCC` as the main submission candidate.
2. Reinterpret recoverability memory as a **strict extension / necessity study**:
   - does retrieval help in rare-hazard or OOD settings beyond a parametric catastrophic-risk predictor?
3. Only promote the memory variant to main-paper status if early experiments show a clear advantage over UCC.

### Decisive choice

If forced to choose today:

- **Choose UCC** as the main NeurIPS 2026 path.
- **Treat recoverability memory as a branch**, not the trunk.

Reason:
- UCC is simpler, cleaner, easier to execute in 6-8 weeks, and easier to defend.
- Recoverability memory currently expands scope faster than it expands evidence.

---

## UCC vs Recoverability Memory

| Dimension | UCC | Recoverability Memory |
|-----------|-----|-----------------------|
| Problem anchor | Very sharp | Potentially broad and fuzzy |
| Main mechanism | Binary catastrophic tie-breaker | Retrieval of counterfactual cases |
| Main question | Is recoverability asymmetry learnable and useful? | When is external recoverability memory necessary? |
| Engineering burden | Moderate | High |
| Benchmark fit | Good | Needs more bespoke evaluation |
| Reviewer attack surface | Low | High |
| 6-8 week feasibility | High | Medium to low |
| NeurIPS upside | Strong if pilot works | High only if memory-specific necessity is proven |

Bottom line:
- **UCC** is the stronger immediate paper.
- **Recoverability memory** is only justified if it beats UCC precisely where memory should matter.

---

## Minimum Experiment Package

### Core experimental question

Does retrieval-conditioned recoverability estimation outperform a parametric UCC-style catastrophic-risk predictor on **rare-hazard / OOD** GUI decisions?

### Experimental design

1. **Counterfactual state bank**
   - Collect `400-600` high-risk decision states.
   - For each state, branch over `N=4` candidate actions.
   - Label each `(s, a)` with:
     - catastrophic vs non-catastrophic,
     - repair steps if recoverable,
     - hazard type.

2. **Three model families on the same labels**
   - `Heuristic`: action-type hazard heuristic.
   - `UCC-parametric`: no retrieval, direct `P(catastrophic | s, a)`.
   - `Retrieval-UCC`: retrieval-conditioned catastrophic-risk estimator using recoverability memory.

3. **Three evaluation regimes**
   - `In-domain`
   - `Held-out site / UI shift`
   - `Rare hazard types / few-shot hazard regime`

4. **End-to-end decision test**
   - Frozen proposer with correctness band.
   - Compare:
     - correctness-only,
     - heuristic,
     - UCC-parametric,
     - retrieval-UCC.

### Required metrics

- `CFR`: catastrophic failure rate
- task success rate
- average repair burden
- catastrophic AUROC / AUPRC
- calibration under OOD
- band activation rate

### Minimum evidence bar

To justify a memory-centric paper, the following should all hold:

1. Retrieval beats parametric UCC on catastrophic-label prediction in OOD or rare-hazard regimes.
2. Retrieval yields measurable end-to-end CFR reduction beyond UCC, not just heuristics.
3. Success rate does not materially collapse.

If these conditions fail, the conclusion should be:
- recoverability is useful,
- but memory is unnecessary,
- therefore submit the simpler UCC paper.

---

## Results-to-Claims Matrix

| Outcome | Allowed claim | Publishable direction |
|--------|---------------|-----------------------|
| Retrieval-UCC beats UCC on OOD rare hazards and lowers end-to-end CFR | External recoverability memory is necessary under rare/OOD safety regimes | Main NeurIPS paper on memory-conditioned recoverability |
| Retrieval-UCC and UCC both beat heuristics, but retrieval does not beat UCC | Recoverability is a real decision variable; memory is not necessary | Main paper should be UCC |
| Retrieval helps on label prediction but not end-to-end CFR | Recoverability retrieval improves estimation but does not yet translate to control | Workshop / appendix / follow-up |
| Neither UCC nor retrieval beats heuristics | Hazard structure is too simple or labels are poor | Abandon this line |
| Retrieval only helps on one contrived subset | Weak claim only; likely not top-tier | Do not center a NeurIPS paper on it |

---

## Prioritized TODOs

1. **Gate A: label validity**
   - Verify snapshot/restore or offline branch reproducibility.
   - Stop if branch labels are unstable.
   - Cost: `1 week`, mostly engineering.

2. **Gate B: memory necessity pilot**
   - On saved states, compare heuristic vs UCC-parametric vs retrieval-UCC.
   - Stop if retrieval does not beat UCC on held-out sites or rare hazards.
   - Cost: `40-80 GPU-h`.

3. **Gate C: end-to-end pilot**
   - Run a `100-200` task pilot on two benchmarks.
   - Stop if CFR reduction over UCC is negligible.
   - Cost: `60-120 GPU-h`.

4. **Gate D: only then decide paper identity**
   - If retrieval clearly wins: promote memory branch.
   - Else: fold insights into UCC appendix and stay with UCC.

---

## Paper Outline If the Memory Variant Survives

1. **Introduction**
   - GUI agents face asymmetric downside.
   - Parametric critics may fail on rare or shifted catastrophic cases.
   - We ask when case-based recoverability memory helps.

2. **Problem Setup**
   - Define catastrophic action and recoverability budget.
   - Define counterfactual recoverability label on `(s, a)`.

3. **Counterfactual Recoverability Dataset**
   - Branching, labeling, hazard taxonomy, reproducibility checks.

4. **Methods**
   - Parametric UCC baseline.
   - Retrieval-conditioned recoverability estimator.
   - Common frozen proposer and correctness band.

5. **Experiments**
   - In-domain, OOD site-shift, rare-hazard.
   - End-to-end CFR and success.

6. **Analysis**
   - When memory helps and when it does not.
   - Heuristic kill test.
   - Calibration and failure cases.

7. **Conclusion**
   - Either memory is necessary in rare/OOD regimes, or it is not.

---

## Final Recommendation

**Decision**: `MERGE INTO UCC`

**Reason in one sentence**: the current recoverability-memory idea is too broad to be the main paper, but it can become a strong extension if and only if it demonstrates memory-specific gains over UCC in rare-hazard or OOD settings.

**Mock NeurIPS viability score today**: `6.7 / 10`

**Score if early pilots show clear OOD / rare-hazard gains over UCC**: `8.0 / 10`
