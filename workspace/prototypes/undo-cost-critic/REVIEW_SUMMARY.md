# Review Summary

**Problem**: GUI agents' correctness-only critics are blind to recoverability asymmetry
**Date**: 2026-03-26
**Rounds**: 3 / 5
**Final Score**: 8.4 / 10
**Final Verdict**: READY
**Codex Thread**: 019d2943-8398-7cc3-802e-d1dfe65115f2

## Problem Anchor
GUI agents select actions using correctness-only critics blind to asymmetric downside: two actions with identical P(wrong) can require 1 step or 15+ steps to repair. No existing inference-time method prices this asymmetry.

## Round-by-Round Resolution Log

| Round | Main Reviewer Concerns | What This Round Changed | Solved? | Remaining Risk |
|-------|-------------------------|------------------------|---------|----------------|
| 1 | Scoring rule ad hoc (q×(1+λB)); double-counting correctness; scope too broad (hazard memory, OOD, safety framing) | Switched to direct downside D(a,s); added τ-band correctness filter; removed hazard memory from main text; narrowed to 3 validation blocks | Partial | Math/training target still misaligned |
| 2 | D(a,s) vs P(catastrophic) mismatch; masked loss on correct actions creates different target than stated math; "expected repair cost" claim vs binary classifier | Dropped "expected repair cost" main claim; unified to P(catastrophic|a,s) binary classifier; train on ALL candidates with label 0/1; pairwise ranking loss | Partial | Still one detail: lock CFR definition |
| 3 | Final alignment: Lock CFR definition; add band activation rate to Week 1 gate | Added band activation rate check; locked binary catastrophic label definition | Yes | Empirical: does it fire often enough? |

## Overall Evolution
- **v1→v2**: Removed ad hoc multiplicative formula, added correctness band, narrowed scope
- **v2→v3**: Aligned math and training target (both binary P(catastrophic)), removed masking
- **v3→v4**: Final cleanup, locked all definitions, ready for implementation

## Final Status
- Anchor: **preserved** (never drifted from recoverability asymmetry)
- Focus: **tight** (one predictor, one decision rule, one headline metric)
- Modernity: **appropriately frontier-aware** (frozen FM agent, inference-time reranking)
- Strongest part: Clean problem anchor + minimal mechanism + honest kill test
- Remaining weakness: Empirical — relies on sufficient catastrophic-risk variance and heuristic underperformance
