# Review Summary

**Problem:** Heterogeneous GUI memories can be individually useful yet harmful
under fixed fusion because semantic relevance is not action utility.

**Initial approach:** Route among no memory, Bank-12 procedural codes, CoMEM
episodic latents, and their composition using counterfactual outcomes.

**Date:** 2026-08-14  
**Rounds:** 3 / 5  
**Final score:** 9.1 / 10  
**Final verdict:** READY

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

## Round-by-Round Resolution Log

| Round | Main concern | Resolution | Status |
|---|---|---|---|
| 1 | Hand-weighted scalar utility; fixed-concat `PE`; moving targets | Lexicographic Bradley–Terry labels, gain lattice, hard freeze/cache protocol | Partial |
| 2 | `PE(1,1)` label differed from gain-conditioned inference joint | Replaced with calibrated source `J`; J representation now depends on executed gains | Solved |
| 3 | Verify same-object closure and implementation | Versioned calibration, public API cleanup, joint-teacher implementation and tests | READY |

## Overall Evolution

- The method became a single, concrete intervention arbiter instead of a broad
  hybrid-memory system.
- Primary supervision became within-state ordinal preference, removing arbitrary
  cross-metric weighting.
- Composition became a calibrated joint action with one identity across teacher,
  score, optimization, and inference.
- Artifact hashing and held-out selective calibration made the training/test
  contract explicit.
- The work stayed ambitious: H1–H4 were retained as validation commitments, not
  weakened because experiments remain to be run.

## Final Status

- Anchor: preserved.
- Focus: tight, one dominant contribution.
- Modernity: appropriately frontier-aware.
- Strongest aspect: paired potential-outcome supervision over `{0,P,E,J}` with
  explicit null and same-object joint calibration.
- Remaining risk: empirical oracle headroom, episodic unique-win coverage,
  synergy mass, and offline/online alignment must now be established.

