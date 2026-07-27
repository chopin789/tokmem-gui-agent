# Final Proposal — MemoryGate-CMAE

**Date**: 2026-04-28
**Target venue**: EMNLP 2026 main, ARR May cycle (deadline 2026-05-25 AoE)
**Compute**: 4 × H800 (single node)
**Verdict**: READY (commit; no further refinement rounds before pilot)

---

## Problem Anchor (do not drift)

> **In long-horizon multimodal GUI agents, the policy must interleave grounded UI actions (clicks, types, swipes) with internal memory-management decisions (write, evict). Standard policy gradients blur the credit between these two action types, and the GUI domain makes this worse: each screenshot consumes 1-3k tokens, so memory must be written and evicted aggressively, but the consequences of a memory edit only manifest tens of steps later when the agent must recall information across UI states or apps. The technical question is: how do we train a memory-action policy whose decisions are driven by their own causal effect on future task success, rather than by the noise of correlated GUI actions?**

This anchor stays fixed for 27 days. **Anything that does not directly serve "isolating the causal contribution of a single memory write to downstream task success" is out of scope.**

## Method Thesis (one sentence, EMNLP-flavored)

> We treat memory operations (`WRITE`, `EVICT`) as a typed, language-mediated action vocabulary that the agent's multimodal LM emits jointly with grounded UI actions, and we train this joint policy with **Counterfactual Memory Advantage Estimation (CMAE)** — a branch-coupled estimator that isolates the per-write memory advantage from the noise of interleaved UI-action gradients.

Notice the framing: "language-mediated action vocabulary" + "multimodal LM" + "joint policy" — these are EMNLP keywords. The contribution is a **credit-assignment estimator for typed memory operations in multimodal long-horizon agentic LMs**, not "RL for GUI agents."

## Dominant Contribution: CMAE

### Definition

For a trajectory τ where the policy π emits at step *t* a memory action `mₜ = WRITE(slot_k, span)`:

1. **Save the joint state** `sₜ` (UI screenshot, conversation context, memory bank pre-write).
2. **Branch A (factual)**: continue rollout from `sₜ` with the write applied; return `R_A` (downstream reward).
3. **Branch B (counterfactual, sham)**: continue rollout from `sₜ` with the write *replaced by NOOP* (or randomly-targeted EVICT, to control compute); return `R_B`.
4. **Common-Random-Number coupling**: branches A and B share the same UI environment seed and use the same random number stream for any subsequent stochastic policy decisions, except where the memory state itself causes divergence.
5. **CMAE advantage**: `Â_CMAE(mₜ) = R_A − R_B`. Add to GRPO advantage for the memory action only (UI-action advantages are unchanged).

### Why this is non-trivial

- **Branch coupling reduces variance**. Without CRN, naive `(R_A − R_B)` has variance dominated by independent rollout noise. CRN coupling cancels common stochasticity, leaving only the marginal effect of the write itself. (Analog: pathwise vs. score-function gradient estimators.)
- **State-saved branching is GUI-specific**. Text-only RL papers (MemAct, AgeMem, Memory-R1, Mem-α, MemPO) cannot easily replay branches because the environment is the LM's own context. In GUI agents, the environment is an external Android emulator with a deterministic-given-seed reset semantics — making branch replay actually feasible.
- **Targeted credit**. Standard GRPO advantages are computed from full-trajectory returns and applied to all tokens equally. CMAE targets the memory-action token advantage specifically, leaving UI-action gradients untouched.

### Theorem-lite (informal, appendix)

**Proposition (informal)**: Under (a) deterministic environment given (state, seed), (b) shared CRN coupling between branches, and (c) bounded reward, the CMAE estimator `Â_CMAE(mₜ) = R_A − R_B` is unbiased for the marginal contribution of the write at step *t*, and has variance bounded by `2·Var(R | sₜ, write toggled)` — strictly less than the variance of independent counterfactual rollouts when the action streams share substantial common randomness.

We will not present a formal theorem in the main text. The appendix will give a one-page derivation under stated assumptions and an empirical variance comparison against an "uncoupled" CMAE variant.

## Architecture

### Backbone and Memory Encoder
- **Policy LM**: Qwen3-VL-4B-Instruct (local: `/gfs/space/private/xb/gui-agent/workspace/models/Qwen3-VL-4B-Instruct`) with LoRA adapters (rank 16) on attention and MLP projections.
  - Text hidden 2560, 36 layers, 32 heads (8 KV heads, GQA).
  - Vision encoder out_hidden 2560, depth 24, patch 16.
  - **max_position_embeddings = 262144** — long context is essentially free; we can keep richer history and more memory slots than originally planned.
- **Memory bank**: K = 8 continuous slots (each = LM hidden size 2560). Slots initialized to zero. *Optional ablation*: K=16 because the long context budget allows it.
- **Memory encoder**: a small Q-Former (4 transformer blocks, 12 heads) takes the span tokens (recent screenshot tokens, reasoning tokens, or action-grounding tokens — selected by the WRITE op) and produces a single slot vector.
- **Memory injection**: at each step, the K slot vectors are prepended to the context as 8 "memory tokens" via a linear projection layer. Slots persist across steps until written/evicted.

### Action Space (typed, structured)

The policy outputs at each step a **structured action token sequence**:
```
<ui_action> {primitive, args} </ui_action>
<mem_action> {NOOP | WRITE(k, span) | EVICT(k)} </mem_action>
```
where:
- `primitive ∈ {click, long_press, type, swipe, key, wait, done}` (AndroTMem-Bench standard)
- `span ∈ {screenshot:last, reasoning:last, action:last, none}` — selectors over the last step's content streams.
- `k ∈ {0, ..., 7}`.

Both action tokens are predicted autoregressively from the LM head; structured decoding ensures syntactic validity.

### Why 8 slots, fixed?
- Matches CoMEM's design (their fixed-budget supervised baseline).
- Forces the policy to make hard EVICT decisions — without scarcity, the WRITE/EVICT distinction is degenerate.
- Keeps comparison clean: same K across all four arms.

## Training Objective

**Reward**:
- *Task success*: 1 if the trajectory completes the task (per AndroTMem-Bench checker), 0 otherwise.
- *Length penalty*: `−λ · effective_context_tokens`, where effective_context_tokens = base_prompt + history (truncated/summarized) + memory_slots + current_screenshot. λ = 1e-4 (≈ 1 point per 10k tokens).
- *No tool-success / hallucination terms in v1* (intentionally minimal — adding them is out-of-anchor).

**Algorithm**: GRPO with group size G = 4. Per memory-action token, the advantage is the sum of:
- Standard GRPO advantage from the trajectory return.
- λ_CMAE · CMAE advantage (computed only for WRITE steps; NOOP and EVICT use standard GRPO).
- We set λ_CMAE = 1.0 in v1 (tunable; simple ablation).

**Initialization**: SFT warm-start on 2k AndroTMem-Bench demonstrations annotated with rule-based memory actions (anchors-as-WRITE, NOOP elsewhere). 1 epoch on 4×H800.

**RL training**: GRPO from the SFT checkpoint, ~30k env steps (max 32 steps per episode → ~1k episodes per arm, group size 4 → ~250 GRPO updates). Per update: ~30s on 4×H800 with vLLM-accelerated rollouts. ~2 hours per arm in pilot, ~1 day per arm in main run.

## Explicitly Rejected Complexity (under anchor)

These are intentionally cut to fit 27 days and to keep the contribution sharp:

| Cut | Why |
|---|---|
| Five-op action space (AgeMem-style: store/retrieve/update/summarize/discard) | Two ops (WRITE/EVICT) suffice for the credit-assignment claim. Five ops dilute the contribution. |
| DCPO-V (multimodal extension of MemAct's DCPO) | Real engineering, but adds 2-3 weeks. We avoid it by using SFT warm-start + light RL fine-tune (no severe trajectory fractures). |
| Staleness-aware memory validity predictor | Secondary; adds another module. Out of scope for v1; mention as future work. |
| Skill crystallization, hierarchical options, schemas | All v2+ ideas. |
| OSWorld memory subset, third benchmark | AndroTMem-Bench + MemGUI-Bench OOD transfer is sufficient. |
| Larger backbone scaling curves | One model size only (Qwen3-VL-4B). Scaling not load-bearing for the credit-assignment claim. |
| Memory-budget scaling sweep | If time, one ablation only (K=4 vs K=8 vs K=16). |
| Formal theorem with full proof | Theorem-lite informal proposition + variance ablation. |

## Risk Map

| Risk | Likelihood | Mitigation |
|---|---|---|
| Qwen3-VL-4B too slow on 4×H800 (unlikely with 4B + GQA) | Low | Day-3 throughput benchmark; if surprisingly slow, reduce max_steps_per_episode from 32 to 24. |
| AndroTMem-Bench data access | High (dataset/code release status uncertain as of 2026-04-28) | Confirm with user how to obtain (HF / GitHub / direct). If unavailable, use AndroidWorld + a custom memory-critical subset filtered for cross-screen dependencies. |
| Qwen3-VL-4B fewer GUI-tuned demos than Qwen2.5-VL-7B | Medium | SFT warm-start partly compensates; if SFT loss diverges, augment with public AndroidWorld demonstrations. |
| Pilot Yellow (gap 2-5 pts) | High | Pre-committed: narrow paper to "supervised vs RL on 8-slot continuous memory; modest but causal gain"; salvage as Findings-level. |
| Pilot Red (< 2 pts) | Medium | Pivot to ARR August cycle with extended scope OR ARR May cycle as benchmark/diagnostic paper (use the slot-drop protocol itself as the contribution). |
| ARR commitment binding to EMNLP 2026 | Low | Re-confirm with user before submission; option to commit to AACL instead if stronger fit. |
| Concurrent CoMEM v2 with RL gating | Medium | Daily arxiv watch; if scooped between Days 14-25, pivot framing to "CMAE for any continuous-memory architecture" and treat their work as confirming our core direction. |

## EMNLP-flavored framing for the paper

**Updated post-IDEA_DEEPER.md (4/28).** The framing is no longer "first multimodal RL memory paper" — it is **"multimodal note-taking under bandwidth limits, with causal credit-assignment for what to write."** This connects naturally to dialogue state tracking, structured summarization, instruction-following, and grounded language understanding — all core EMNLP topics.

Section structure (target: 8-page main + appendix):

1. **Introduction** — long-horizon multimodal language understanding by GUI agents; the bandwidth bottleneck (each screenshot 1-3k tokens); note-taking framing; credit-assignment problem; CMAE.
2. **Related Work** —
   - Long-horizon multimodal language agents (UI-TARS-2, Mobile-Agent-v3.5, AndroTMem)
   - Structured memory in language agents (CoMEM continuous, A-MEM Zettelkasten, MemAct prune, AgeMem 5-op)
   - Dialogue state tracking and structured prediction over discourse (TripPy, SOM-DST, schema-guided DST)
   - Credit assignment in language agents (MemPO, CCPO, HCAPO)
   - Note-taking and long-context summarization (Reflexion, MIRIX, episodic compression)
3. **Memory-Augmented Multimodal Language Agent** — formulation as language-mediated typed action emission; Q-Former memory bank as latent discourse state; bandwidth-limited regime.
4. **CMAE: Counterfactual Memory Advantage Estimation** — definition, branch coupling, theorem-lite (informal proposition + empirical companion), integration with GRPO.
5. **Experiments** —
   - 5.1 Killer 4-way result (C1)
   - 5.2 Causal specificity via slot-drop variants (C1')
   - 5.3 Sham-CMAE ablation (C2)
   - 5.4 Compute-matched control (C3)
   - 5.5 Token-budget frontier vs full-replay (C3')
   - 5.6 Phenomenon-tagged language understanding analysis (C4)
6. **Analysis** — what the policy learns to write; verbalized slot inspection; branch-coupling validity diagnostic.
7. **Limitations** — explicit:
   - WRITE interface is restricted to last-step spans (limits multi-step note synthesis)
   - EVICT credit assignment uses standard GRPO (CMAE is WRITE-focused)
   - CMAE depends on environment replay determinism; we measure CRN coupling decay rate
   - SFT warm-start used rule-based anchors; we report KL between learned and rule-based WRITE distributions to address "did you just distill the heuristic?"
   - Single backbone (Qwen3-VL-4B); scaling not addressed
8. **Conclusion**.

**Vocabulary policy** (apply in title-and-abstract pass, D24-D25):
- Prefer: "multimodal language agent", "structured memory actions", "note-taking under bandwidth limits", "discourse state across UI screens", "long-horizon multimodal understanding", "deferred reference resolution", "phenomenon-level analysis"
- Demote: "RL", "policy network", "GRPO", "DRL", "tool use" — keep these in §3-§4 method, NOT in title/abstract/intro framing.

**Title sketches (to evaluate at D25)**:
- "Note-Taking under Bandwidth Limits: Counterfactual Credit Assignment for Multimodal GUI Agents"
- "Discourse State Editing across UI Screens: A Memory-Action Vocabulary for Long-Horizon Multimodal Language Agents"
- "What's Worth Remembering? Causal Credit Assignment for Memory Actions in Multimodal Agents"

## Open Questions Locked

| Question | Decision |
|---|---|
| Backbone | **Qwen3-VL-4B-Instruct** (local). 4B params, 262K context, bf16. No fallback needed. |
| Memory slots | K = 8, fixed budget |
| Memory action space | {NOOP, WRITE(k, span), EVICT(k)} — minimal |
| Span types | {screenshot:last, reasoning:last, action:last, none} |
| RL algorithm | GRPO, group size 4 |
| Reward | task_success − 1e-4 · context_tokens (+ CMAE auxiliary) |
| Init | SFT warm-start from rule-based demos, 1 epoch |
| Primary benchmark | AndroTMem-Bench dev memory-critical subset |
| OOD test | MemGUI-Bench cross-spatial subset (if time) |
| Submission target | EMNLP 2026 main, ARR May cycle, 5/25 AoE |

**Locked. No further design changes before the pilot. Drift triggers a paper-level rethink, not a quiet edit.**
