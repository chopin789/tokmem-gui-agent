# Novelty Check Report — MemoryGate-RL (+ CMR + Anchor-RL + MemoryFlux)

**Date**: 2026-04-28
**Coverage**: Top-3 ideas from `idea-stage/IDEA_REPORT.md`

## Proposed Methods (recap)

- **Idea 1 — MemoryGate-RL**: RL-trained gating policy over fixed-budget continuous Q-Former memory slots, jointly emitted with GUI action, on multimodal long-horizon GUI tasks. GRPO + token-budget reward.
- **Idea 5 — Counterfactual Memory Reward (CMR)**: auxiliary signal computed by per-write counterfactual rollouts (with vs. without the candidate memory entry).
- **Idea 3 — Anchor-RL**: replace AndroTMem's rule-based anchoring with an RL-trained anchor-decision policy on AndroTMem-Bench.
- **Idea 2 — MemoryFlux**: five-op typed multimodal memory action space (store/retrieve/update/summarize/discard) with DCPO-V (multimodal extension of MemAct's DCPO).

## Core Claims and Per-Claim Novelty

| # | Claim | Novelty | Closest prior | Delta |
|---|---|---|---|---|
| C1 | RL-trained explicit memory write/evict actions | LOW (well-explored axis) | AgeMem, MemAct, Memory-R1, Mem-α, MemPO | All four are **text-only**; we're multimodal GUI |
| C2 | Multimodal Q-Former-encoded continuous memory under fixed token budget | LOW-MEDIUM | CoMEM / Auto-scaling Continuous Memory (2510.09038) | They use **supervised LoRA**; we use **RL-trained gating policy** for write/evict |
| C3 | Memory ops jointly emitted with GUI clicks/typing in a single multimodal policy | **HIGH** | UI-TARS-2 (memory outside action space, heuristic); HAR (no explicit memory ops); Mobile-Agent-v3.5 (heuristic memory) | First time *typed* memory ops appear in the GUI action space |
| C4 | DCPO-V — multimodal extension of MemAct's DCPO for image-token KV-cache invalidation | **HIGH** | MemAct (text-only DCPO) | Image-token segments + selective KV recomputation is a new engineering problem |
| C5 | Counterfactual memory reward via with/without rollouts | MEDIUM | CCPO (multi-agent collaboration), HCAPO (hindsight Q), C3 (causal), MemPO (P[answer\|memory] surrogate) | Explicit per-memory-write rollout is distinct from agent-level CCPO and from MemPO's likelihood surrogate; **but the credit-assignment niche is becoming crowded** |
| C6 | Learned anchoring on AndroTMem-Bench | **HIGH** (within scope of Anchor-RL) | AndroTMem (rule-based ASM) | They explicitly leave RL anchoring open |

## Closest Prior Work — Full Comparison Matrix

| Paper | RL on memory? | Multimodal / GUI? | Joint with action policy? | Fixed-budget continuous slots? | Date |
|---|---|---|---|---|---|
| **MemAct** (2510.12635) | ✅ DCPO | ❌ text | ✅ (single op) | ❌ | Oct 2025 |
| **Memory-R1** (2508.19828) | ✅ PPO/GRPO | ❌ text QA | ❌ (two-agent split) | ❌ | Aug 2025 |
| **Mem-α** (2509.25911) | ✅ GRPO | ❌ text | ✅ | ❌ | Sep 2025 |
| **AgeMem** (2601.01885) | ✅ 3-stage GRPO | ❌ text | ✅ | ❌ | Jan 2026 |
| **MemPO** (2603.00680) | ✅ GRPO + cond-prob | ❌ text QA | ✅ (implicit) | ❌ | Mar 2026 |
| **MemRL** (2601.03192) | ⚠️ non-parametric (Q on memory entries, frozen LLM) | ❌ text | ❌ | ❌ | Jan 2026 |
| **MIRIX** (2507.07957) | ❌ prompt-driven | ✅ ScreenshotVQA | ❌ orchestration | ❌ | Jul 2025 |
| **CoMEM / Auto-scaling Continuous Memory** (2510.09038) | ❌ LoRA supervised | ✅ GUI | ⚠️ memory as encoder, not action | ✅ 8 fixed embeddings | Oct 2025 |
| **AndroTMem** (2603.18429) | ❌ rule-based | ✅ Android GUI | ❌ post-hoc anchors | ❌ | Mar 2026 |
| **MGA** (2510.24168) | ❌ rule-based | ✅ GUI | ❌ append-only | ❌ | Oct 2025 |
| **MAGNET** (2601.19199) | ❌ offline clustering | ✅ mobile GUI | ❌ | ❌ | Jan 2026 |
| **HAR** (2511.09127) | ✅ GRPO + MAR | ✅ GUI | ⚠️ implicit reasoning, no explicit ops | ❌ | Nov 2025 |
| **Mobile-Agent-v3.5** (2602.16855) | ✅ MRPO | ✅ GUI | ⚠️ heuristic memory, no explicit ops | ❌ | 2026 |
| **UI-TARS-2** (2509.02544) | ✅ action policy only | ✅ GUI | ❌ memory not in action space | ❌ | Sep 2025 |
| **MARC / SCORE** (2510.07915 / 2603.26365) | ✅ C-GRPO / surprise-RL | ✅ video, not GUI | ❌ | partial | 2025-2026 |

**Critical observation**: No paper combines **all four** axes (RL memory ops + multimodal/GUI + joint with action policy + fixed-budget continuous slots). The closest single competitor is CoMEM, which has axes 2-4 but lacks RL on the writes.

## Concurrent-Work Threats (last 6 months)

1. **AgeMem extending to multimodal/GUI** — likely; the same authors could plausibly produce a v2 in Q2-Q3 2026. Mitigation: be first on GUI domain with action-space contribution.
2. **CoMEM v2 with RL gating** — most direct preemption risk. The CoMEM team has the codebase, dataset (CoMEM-agent-memory-trajectories on HuggingFace), and motivation. Mitigation: contact authors / cite carefully; lead with the RL methodology contribution rather than the architecture.
3. **AndroTMem v2 with learned anchoring** — natural follow-up. Mitigation: Anchor-RL (Idea 3) lands fast (target: workshop submission within 2-3 months) to plant the flag.
4. **UI-TARS-3** — ByteDance has resources and an explicit memory-in-end-to-end-learning hook in v2. Hard to compete on scale; differentiate on action-space design + smaller-model accessibility (Qwen2.5-VL-7B).
5. **Counterfactual credit-assignment papers (CCPO, HCAPO, C3, MemPO conditional probability)** — Mar 2026 saw 3+ concurrent works. CMR's niche is *per-memory-write counterfactual rollouts*, distinct from multi-agent-level and hindsight reformulations, but reviewer scrutiny will be intense. Mitigation: position CMR as the *memory-specialized* counterfactual reward, with experiments comparing against a hindsight baseline.

## Overall Novelty Assessment

| Idea | Novelty score | Recommendation | Risk |
|---|---|---|---|
| **Idea 1 (MemoryGate-RL)** | **8/10** | PROCEED | CoMEM v2 / AgeMem multimodal preempt risk |
| **Idea 5 (CMR)** | **6/10** | PROCEED but FOLD into Idea 1 | Crowded credit-assignment niche; needs sharp differentiator |
| **Idea 3 (Anchor-RL)** | **7.5/10** | PROCEED FAST (workshop track) | AndroTMem v2 likely follow-up |
| **Idea 2 (MemoryFlux + DCPO-V)** | **7/10** | DEFER as v2 paper after Idea 1 lands | DCPO-V is engineering-heavy; hold for v2 |

## Suggested Positioning

- **Lead claim**: "First end-to-end RL-trained memory action policy for multimodal long-horizon GUI agents." This precisely captures the gap (axes C1∩C3 in the multimodal regime).
- **Key technical contribution**: not the *memory ops* (already explored in text), and not the *Q-Former memory* (already in CoMEM), but the *joint policy training* and the *typed multimodal action space + token-budget reward design + counterfactual memory reward auxiliary signal*.
- **Headline experiment**: head-to-head against (a) CoMEM-supervised, (b) AndroTMem ASM rule-based, (c) UI-TARS-2 heuristic memory, on AndroTMem-Bench + MemGUI-Bench, at matched token budget.
- **Strong negative result still publishable**: if RL gating doesn't beat supervised CoMEM at matched compute/data, that itself is a useful finding given the recent enthusiasm for RL memory training.

## Verdict

**PROCEED.** The four-axis intersection is structurally unoccupied as of 2026-04-28. The biggest risks are (a) CoMEM v2 with RL gating as direct preemption, (b) reviewer pushback that "RL on memory is not new" — both mitigated by leading with multimodal joint-action-space contribution and running Anchor-RL fast as a head-to-head with AndroTMem.

**Key actions before paper submission**:
1. Watch arXiv weekly for "GUI memory" + RL combinations (especially from CoMEM, AgeMem, AndroTMem authors).
2. Run Anchor-RL pilot first (smallest, fastest, hardest to scoop).
3. Make sure the CMR ablation includes a hindsight baseline (HCAPO-style).

Sources:
- [MemPO](https://arxiv.org/abs/2603.00680)
- [MIRIX](https://arxiv.org/abs/2507.07957)
- [MemRL](https://arxiv.org/abs/2601.03192)
- [CCPO](https://arxiv.org/abs/2603.21563)
- [HCAPO / Hindsight Credit Assignment](https://arxiv.org/abs/2603.08754)
- [C3](https://arxiv.org/abs/2603.06859)
- [MARC](https://arxiv.org/abs/2510.07915)
- [SCORE / Dynamic Token Compression via RL](https://arxiv.org/abs/2603.26365)
- [CoMEM-Agent (GitHub)](https://github.com/WenyiWU0111/CoMEM-Agent)
- [Auto-scaling Continuous Memory for GUI Agent](https://arxiv.org/abs/2510.09038)
