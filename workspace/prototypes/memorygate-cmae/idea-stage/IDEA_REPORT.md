# Research Idea Report

**Direction**: Memory write/organize/forget as a learnable RL action for long-horizon GUI agents — end-to-end optimize "what to remember, how to store, when to forget" jointly with the GUI action policy.
**Generated**: 2026-04-28
**Final status (post Phase 4-4.5)**: Idea 1 selected and refined; named contribution is **CMAE (Counterfactual Memory Advantage Estimation)**. Target venue **EMNLP 2026 main** via ARR May cycle (deadline 2026-05-25 AoE; 27 days). 4×H800 budget. See:
  - Final proposal: `refine-logs/FINAL_PROPOSAL.md`
  - Experiment plan: `refine-logs/EXPERIMENT_PLAN.md`
  - Execution tracker: `refine-logs/EXPERIMENT_TRACKER.md`
  - Pipeline summary: `refine-logs/PIPELINE_SUMMARY.md`

Anchor-RL (Idea 3) was de-prioritized: reviewer judged ceiling too low for a main-conference paper. MemoryFlux (Idea 2, 5-op + DCPO-V) was deferred to v2. Idea 5 (CMR) was renamed CMAE and folded into Idea 1 as the named algorithmic contribution.

**Pipeline phase**: 5 (final report compiled; pilot pending in Week 2).
**Ideas evaluated**: 14 generated → 10 survived filtering → 0 piloted → 1 committed (Idea 1 + CMAE) + 7 documented.

---

## Executive Summary

The structural opening is precise: **memory-as-RL-action is solved for text/QA (MemAct, Memory-R1, Mem-α, AgeMem), and GUI agents have memory modules but every existing GUI memory module is rule-based, post-hoc, or supervised — none are RL-trained end-to-end with the action policy.** AndroTMem (Mar 2026) explicitly states their anchored memory uses "a unified rule-based protocol"; UI-TARS-2 leaves memory updates outside the action space; Auto-scaling Continuous Memory uses LoRA-supervised Q-Former. We recommend a single program with three closely related ideas (MemoryFlux, MemoryGate, Anchor-RL) and a shared evaluation protocol on MemGUI-Bench + AndroTMem-Bench + OSWorld memory subset.

**Our recommendation**: implement **Idea 1 (MemoryGate-RL)** as the cleanest, lowest-risk first paper, then layer on **Idea 5 (Counterfactual Memory Reward)** as the technical contribution that turns it into a strong NeurIPS/ICLR submission.

---

## Landscape Recap (from idea-stage/LIT_SUMMARY.md)

Three pillars matter:
- **Pillar A (text-only memory-as-action with RL)**: MemAct prunes context with `prune_context` tool + DCPO; Memory-R1 has ADD/UPDATE/DELETE/NOOP via PPO/GRPO; Mem-α has insert/update/delete with composite reward; AgeMem unifies LTM+STM with five ops and step-wise GRPO. All text-only, evaluated on QA / ALFWorld / SciWorld.
- **Pillar B (GUI agent memory, non-RL)**: UI-TARS-2 has working+episodic memory but heuristic summarization; MGA is rule-based append-only; MAGNET does offline workflow clustering; AndroTMem produces anchored states via rule protocol; Auto-scaling Continuous Memory uses LoRA-supervised Q-Former; HAR shapes reasoning but no explicit memory action.
- **Pillar C (HRL + option discovery)**: MIRA has memory graph as side-channel; LDSC uses LLM-guided subgoals; ComputerAgent has hierarchical RL with extended meta-actions but no memory ops.

Free technical scaffolds we can inherit:
- **DCPO** (MemAct) for handling KV-cache trajectory fractures under context edits. Needs adaptation to multimodal token streams.
- **Step-wise GRPO** (AgeMem) for sparse-reward credit assignment on memory ops.
- **AndroTMem-Bench** (1,069 tasks, 50 apps, 32.1 avg steps) and **MemGUI-Bench** (128 tasks, 26 apps, 89.8% memory-challenging, SOTA pass@1 = 32.8%) as evaluation playgrounds with massive headroom.

---

## Recommended Ideas (ranked)

### 🏆 Idea 1: MemoryGate-RL — Learned Slot Gating over a Q-Former Memory — RECOMMENDED

- **Hypothesis**: An RL-trained gating policy that decides *what* to write into a fixed-budget continuous-embedding memory (Q-Former slots) will outperform supervised LoRA fine-tuning (Auto-scaling Continuous Memory) and rule-based anchoring (AndroTMem) on long-horizon GUI tasks under a hard token budget.
- **Action space**: At each agent step, in addition to the GUI action `aᵗ` (click, type, swipe), the policy emits a memory action `mᵗ ∈ {NOOP, WRITE(slot_k, span), EVICT(slot_k), KEEP_ALL}`, where `span` is a typed selector over (i) recent screenshot tokens, (ii) reasoning trace tokens, or (iii) action-grounding tokens. Memory state = K continuous slots produced by Q-Former encoding the selected span.
- **Training signal**: Joint RL with Group Relative Policy Optimization (GRPO). Reward = task success − λ·context_length, with λ tuned to enforce a strict token budget. Auxiliary reward: counterfactual usage (Idea 5) to solve sparse credit on memory writes.
- **Backbone**: Qwen2.5-VL-7B with LoRA on the Q-Former and adapter heads for memory action logits. Estimated: 16 GPUs × 3-4 days for cold start; cheap enough to be a single-paper experiment.
- **Differentiator**:
  - vs Auto-scaling Continuous Memory: their Q-Former is **supervised on 1,500 samples**; ours has an **RL-trained gating policy** that decides slot writes online.
  - vs AndroTMem ASM: their anchors are **rule-based, post-hoc**; ours are **policy-time decisions**.
  - vs AgeMem: AgeMem is **text-only**; we're **multimodal screenshot tasks** with image-token-aware action design.
  - vs MemAct: MemAct has **one operation (prune)** on text trajectories; we have **typed multimodal write/evict** under a **fixed-budget** constraint.
- **Evaluation**: AndroTMem-Bench (TCR ↑ vs ASM 5–30% gain target); MemGUI-Bench cross-spatial subset (target: beat M3A 32.8% → 40%+); OSWorld memory-heavy subset (manually curated).
- **Reviewer's likely objection**: "Just RL on top of an existing architecture." Counter: novelty is in the *typed multimodal action space* and the *budget-constrained reward design*; ablations on action-type granularity and λ-budget tradeoff curves are paper-worthy on their own.
- **Risk**: MEDIUM. Reward shaping for memory ops is non-trivial; mitigation = combine with Idea 5 (CMR).
- **Effort**: ~3 months for full paper.
- **Pilot status**: needs manual pilot (no GPU configured here).

### 🥈 Idea 2: MemoryFlux — Five-Op Multimodal Memory Action Space + DCPO-V — RECOMMENDED

- **Hypothesis**: Porting AgeMem's five-op (store / retrieve / update / summarize / discard) into a multimodal action space, with image-aware operands and a multimodal-adapted DCPO-V to handle KV-cache fractures on screenshot streams, beats UI-TARS-2-style heuristic working+episodic memory on cross-app tasks.
- **Action space**: Five typed ops, each with multimodal operands:
  - `store(text=…, crop=bbox|None, tags=…)`
  - `retrieve(query=…, top_k=…)`
  - `update(memo_id, …)`
  - `summarize(step_range, modality=text|visual_collage)`
  - `discard(memo_id|step_range)`

  Operands can target: free-text, cropped UI regions, element name lists, or step-range references. Each op is emitted as a structured tool call interleaved with GUI actions.
- **Training signal**: GRPO with composite reward (Mem-α style): `r = α·success + β·tool_success + γ·compression − δ·hallucinated_recall`. **DCPO-V** = MemAct's DCPO extended to handle multimodal trajectory fractures: when memory edits invalidate prefix, image-token KV-cache is recomputed selectively per visual segment; trajectory-level advantages applied per segment with binary token masking.
- **Differentiator**:
  - vs AgeMem (Jan 2026): we operate on **GUI screenshots, not text**, with **multimodal operands**, and DCPO-V handles the KV-fracture under image-token edits — a non-trivial extension AgeMem doesn't address.
  - vs MemAct (Oct 2025): we have **five typed ops**, not just `prune_context`, and operands are multimodal.
  - Closes the gap between Pillar A (text RL memory) and Pillar B (GUI memory, non-RL).
- **Evaluation**: Same suite as Idea 1, plus an ablation isolating each op's contribution (drop one op at a time).
- **Reviewer's likely objection**: "Just AgeMem with images." Counter: DCPO-V is a real engineering contribution (image-token KV-cache invalidation under context edits is a problem AgeMem doesn't face); the typed-multimodal-operand design is non-trivial.
- **Risk**: MEDIUM. KV-cache management with image tokens is fiddly; need careful eng. Mitigation = land Idea 1 first as cleaner baseline.
- **Effort**: ~4 months.
- **Pilot status**: needs manual pilot.

### 🥉 Idea 3: Anchor-RL — Learned Anchoring on AndroTMem-Bench — RECOMMENDED

- **Hypothesis**: AndroTMem's Anchored State Memory uses a *rule-based protocol* to decide which states to anchor. An RL-trained anchoring policy — emitting `anchor(state, encoding)` at policy time — will improve TCR by another 5–15% on top of their reported 5–30% gain.
- **Action space**: Single op `anchor(content, type ∈ {state-snapshot, sub-goal, decision-point})`. Plus `revisit(anchor_id)`.
- **Training signal**: Sparse task reward; auxiliary reward = downstream attention entropy concentration on anchors (predictive coding).
- **Differentiator**: Direct attack on AndroTMem's main weakness — their own paper concedes the rule-based protocol. We provide the learned upgrade. Strongest "obvious gap that the prior paper left open" pitch.
- **Evaluation**: AndroTMem-Bench primary (their own benchmark — leverages their evaluation infrastructure). Compare ASM (rule) vs ASM-RL (learned) head-to-head with same backbone.
- **Reviewer's likely objection**: "Narrow contribution; just RL on AndroTMem." Counter: the learned anchoring decision exposes substantive design questions (when to anchor, what to encode at the anchor, anchor-revisit policy) that AndroTMem doesn't surface.
- **Risk**: LOW. Tight scope, clear baseline, public benchmark. Most likely to produce a clean positive paper.
- **Effort**: ~2 months. Best as a focused workshop or short conference submission, or as a strong ablation chapter in Idea 1's paper.
- **Pilot status**: needs manual pilot.

---

## Backup / Companion Ideas (rank 4–8)

### Idea 4: Skill-RL — Online Procedural-Skill Crystallization

- **Thesis**: Agent emits `crystallize(start_step, end_step, name, parameter_schema)` action. Crystallized skills enter procedural memory as callable subroutines; future episodes can `invoke(skill, args)`. RL reward includes future skill-reuse bonus + downstream task success.
- **Differentiator**: MAGNET clusters skills offline; we discover them online via RL. Strong novelty if reuse rate is positive.
- **Risk**: HIGH. Reuse signal is sparse; convergence likely difficult.
- **Companion**: combines naturally with Idea 1; could be a v2 paper.

### Idea 5: Counterfactual Memory Reward (CMR) — Auxiliary Signal for Memory Ops

- **Thesis**: For each memory write decision at step *t*, run a short rollout with vs. without that memory entry, measure performance delta on the downstream sub-task, and use this delta as an auxiliary reward for the memory write action. Solves credit assignment when task reward is 50+ steps away.
- **Differentiator**: AgeMem uses step-wise GRPO; we add an *explicit counterfactual signal* targeted at memory ops specifically. Novel reward-design contribution.
- **Risk**: MEDIUM. Counterfactual rollouts double inference cost during training; mitigation = sample subset of writes.
- **Status**: **Should be folded into Idea 1 or 2 as the technical contribution that turns "good engineering" into "publishable methodology."**

### Idea 6: Hierarchical Memory Options (HMO) — Option-Critic for Memory + GUI Actions

- **Thesis**: High-level controller emits memory options (write/forget/consolidate); low-level GUI policy emits clicks/typing. Termination is option-based (Sutton style). Inspired by Option-Critic.
- **Differentiator**: Principled hierarchy separating semantic (memory) from grounded (UI) actions. ComputerAgent does HRL but no memory.
- **Risk**: MEDIUM-HIGH. Option-Critic notoriously hard to train; mitigation = warm-start from supervised demonstrations.
- **Status**: Backup; consider as a v2 paper after Idea 1 lands.

### Idea 7: Cross-App Memory Transfer (XAM) — Curriculum-Engineered Memory

- **Thesis**: Train on a curriculum where tasks explicitly require carrying information across apps (e.g., copy from Calendar → search in Maps → paste into Email). Memory action space includes `tag(memo_id, scope=app|cross-app|cross-task)`. Evaluated on MemGUI-Bench's cross-spatial subset specifically.
- **Differentiator**: Cross-app generalization is rarely an explicit training signal; usually an emergent property. We make it the central objective.
- **Risk**: LOW-MEDIUM. Clean experimental story, but possibly overlapping with concurrent work.
- **Status**: Strong as a *follow-up paper* using Idea 1's architecture.

### Idea 8: Forget-First Memory — Inverted Default for Safety + Efficiency

- **Thesis**: Default behavior is *forget*; the policy must emit an explicit `KEEP(content)` to retain. Forces sparser, more deliberate memory. Provides a natural safety margin (less inadvertent retention of sensitive data on screen).
- **Differentiator**: Inverts the standard formulation. Connects to safety/privacy concerns flagged in agent-memory survey papers.
- **Risk**: MEDIUM. Could underfit (over-forget) without careful curriculum.
- **Status**: Companion ablation to Idea 1.

---

## Eliminated Ideas

| Idea | Reason eliminated |
|---|---|
| MemAct-GUI (direct port of `prune_context` to multimodal) | Subsumed by Idea 2 (MemoryFlux); pure port is too "apply X to Y." |
| Memory Auctioneer (bid-based memory budget) | Reward design too speculative; no clear signal for value estimates. |
| Self-Generated Memory Schemas | Schema invention is fascinating but extremely high training instability; not paper-ready in 2-4 months. |
| Memory-Conditioned World Model | World model adds entire training stack; out-of-budget for one paper. |
| Two-Channel Action Space (Click + Memo) | Equivalent to Idea 1 in expressive power; redundant. |
| Token-Adaptive Compression Action | Concrete but narrow; better as an ablation in Idea 1 (the WRITE op's `summarize` modality). |

---

## Pilot Experiment Results

**SKIPPED — no GPU configured in this environment.** All ideas require manual pilot before scale-up.

Suggested pilot protocol (for when GPUs are available):
1. **Idea 1 (MemoryGate-RL)** — single seed, AndroTMem-Bench dev split (~100 tasks), Qwen2.5-VL-7B + LoRA, 4-slot Q-Former, 2-day run on 8×A100. **Success metric**: ≥3% TCR improvement vs. no-memory baseline; ≥1% over ASM rule-baseline at matched token budget. **GPU-hour estimate**: ~80 GPU-hours.
2. **Idea 3 (Anchor-RL)** — same setup but only the anchor action; smallest viable pilot. **GPU-hour estimate**: ~40 GPU-hours.
3. **Idea 2 (MemoryFlux)** — wait until Idea 1 lands; this is the v2 with full multi-op space. **GPU-hour estimate**: ~150 GPU-hours.

---

## Suggested Execution Order

1. **Implement Idea 1 (MemoryGate-RL) + Idea 5 (CMR)** as the unified core paper:
   - Idea 1 = system architecture + RL training pipeline.
   - Idea 5 = key methodological contribution that distinguishes it from "RL on existing arch."
   - Target venue: NeurIPS / ICLR.
2. **Run Idea 3 (Anchor-RL) as the head-to-head ablation against AndroTMem ASM** in the same paper (or as a separate workshop submission to plant the flag fast).
3. **If the core paper succeeds**, follow with Idea 2 (MemoryFlux) as the multi-op extension with DCPO-V — bigger paper, second venue.
4. **Idea 7 (XAM)** is the natural application paper — generalization to cross-app tasks.
5. Ideas 4 (Skill-RL), 6 (HMO), 8 (Forget-First) remain as v3 / specialized contributions.

## Next Steps in This Pipeline

- ✅ Phase 1 (literature survey) → idea-stage/LIT_SUMMARY.md
- ✅ Phase 2 (idea generation + filtering) → this file
- ⏭️ Phase 3 (deep novelty check) on Ideas 1, 2, 3
- ⏭️ Phase 4 (external critical review) on top idea (Idea 1 + 5 combined)
- ⏭️ Phase 4.5 (research-refine + experiment-plan) to produce FINAL_PROPOSAL.md
- ⏭️ Phase 5 (final IDEA_REPORT.md compilation)

After Phase 4.5 → /run-experiment → /auto-review-loop → submission.
