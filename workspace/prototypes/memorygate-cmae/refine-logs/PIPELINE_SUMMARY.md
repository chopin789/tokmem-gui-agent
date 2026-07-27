# Pipeline Summary — MemoryGate-CMAE

**Problem**: In long-horizon multimodal GUI agents, the policy must interleave grounded UI actions with internal memory-management decisions; standard policy gradients blur the credit between the two action types, making it impossible to learn what the agent should remember from the noise of correlated UI actions.

**Final Method Thesis**: We treat memory operations as a typed, language-mediated action vocabulary that the agent's multimodal LM emits jointly with grounded UI actions, and train this joint policy with **Counterfactual Memory Advantage Estimation (CMAE)** — a branch-coupled estimator that isolates the per-write memory advantage from interleaved UI-action gradient noise.

**Final Verdict**: READY — commit to plan; lock until D12 pilot decision.

**Date**: 2026-04-28
**Target venue**: EMNLP 2026 main (ARR May cycle, 2026-05-25 AoE).
**Compute**: 4 × H800 × 27 days ≈ 2,600 GPU-hr.

---

## Final Deliverables

- Proposal: `refine-logs/FINAL_PROPOSAL.md`
- Review summary: `refine-logs/REVIEW_SUMMARY.md`
- Refinement report: `refine-logs/REFINEMENT_REPORT.md`
- Experiment plan: `refine-logs/EXPERIMENT_PLAN.md`
- Experiment tracker: `refine-logs/EXPERIMENT_TRACKER.md`
- Idea-stage docs: `idea-stage/{LIT_SUMMARY,NOVELTY_CHECK,IDEA_REPORT,REVIEW_REPORT}.md`

## Contribution Snapshot

- **Dominant contribution**: CMAE — branch-coupled counterfactual advantage estimator for typed memory-write actions in interleaved multimodal GUI agent policies; supplied with an informal variance-bound proposition.
- **Optional supporting contributions**: empirical demonstration that two-op (WRITE/EVICT) typed memory action space outperforms supervised continuous memory under fixed token budget; OOD transfer from AndroTMem-Bench to MemGUI-Bench cross-spatial subset.
- **Explicitly rejected complexity**: five-op action space, DCPO-V, staleness-aware memory validity, hierarchical options, skill crystallization, third benchmark, scaling curves, formal theorem.

## Must-Prove Claims

1. **C1** — RL+CMAE > CoMEM-supervised by ≥ 5 abs pts on AndroTMem-Bench memory-critical eval; AND slot-drop causes ≥ 6 pts loss.
2. **C2** — RL+CMAE > RL-no-CMAE by ≥ 3 abs pts; AND CMAE > sham > extra-rollout-baseline.
3. **C3** — Compute-matched: RL-no-CMAE with matched extra rollouts ≤ RL+CMAE − 2 pts.

## First Runs to Launch (Days 1-3)

1. **Day 1** — Working dir setup; AndroTMem-Bench harness checkout; Qwen3-VL-4B-Instruct inference smoke test (local at `/gfs/space/private/xb/gui-agent/workspace/models/Qwen3-VL-4B-Instruct`).
2. **Day 2** — Q-Former scaffold; LoRA wiring; structured action decoder.
3. **Day 3** — Throughput benchmark: 4×H800 with Qwen3-VL-4B + LoRA + rollout, multimodal context. Confirm pilot can fit D6-D11 window.

## Main Risks

- **Risk**: Qwen3-VL-4B unexpectedly slow on 4×H800 (low likelihood — 4B with GQA should be fast).
  **Mitigation**: Day-3 throughput benchmark; reduce max_steps_per_episode if needed.

- **Risk**: AndroTMem-Bench harness setup harder than expected (paper Mar 2026; tooling may be incomplete).
  **Mitigation**: Start D1; descope to custom Android automation traces by D3 if blocked.

- **Risk**: Pilot Yellow (gap 2-5 pts).
  **Mitigation**: Pre-committed narrowing — drop method claim, keep diagnostic Findings-level paper. See claims-to-results matrix in `EXPERIMENT_PLAN.md`.

- **Risk**: Concurrent CoMEM-v2 RL paper between D14-D25.
  **Mitigation**: Daily arxiv watch; on appearance, pivot framing to "CMAE for any continuous-memory architecture" and treat as confirming our direction.

## Next Action

→ Begin Phase 1 infrastructure: open `EXPERIMENT_TRACKER.md` and start checking off Day 1 items.

→ Recommended: invoke `/run-experiment` to deploy the Day 1-3 setup pipeline (or do it manually, with continuous tracker updates).

---

## What This Pipeline Decided (one-glance recap)

| Question | Answer |
|---|---|
| Target venue + deadline | EMNLP 2026 main, ARR May cycle, 5/25 AoE — 27 days |
| Compute | 4 × H800 (single node) |
| Idea | MemoryGate + CMAE (not Anchor-RL, not MemoryFlux) |
| Backbone | **Qwen3-VL-4B-Instruct** (local, 4B, 262K context) |
| Action space | NOOP / WRITE / EVICT (not 5-op AgeMem) |
| Memory | 8 fixed Q-Former slots |
| Training | SFT warm-start + GRPO + CMAE on WRITE |
| Benchmark | AndroTMem-Bench primary; MemGUI-Bench OOD if time |
| Killer experiment | 4-way + slot-drop + sham-CMAE |
| Pre-decided pivots | green / yellow / red on D12 |
| Don't do | DCPO-V, staleness module, third benchmark, scaling curves, formal theorem |

The plan is pre-committed. The next 13 days (through D14 pilot decision) are pure execution. After D14, we adapt based on pilot signal per the claims-to-results matrix, no improvisation.
