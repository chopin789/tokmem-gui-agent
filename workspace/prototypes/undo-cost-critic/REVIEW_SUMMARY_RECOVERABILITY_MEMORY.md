# Review Summary: Recoverability Memory vs UCC

**Date**: 2026-03-30  
**Idea**: `What Not to Click: Counterfactual Recoverability Memory for Safe GUI Agents`  
**Verdict**: `MERGE INTO UCC unless memory-specific necessity is proven`

## Bottom Line

The new idea is interesting but currently weaker than `UCC` as a main NeurIPS 2026 submission path.

Why:
- UCC has a sharper bottleneck and cleaner evaluation story.
- Recoverability memory introduces extra machinery without yet proving that memory is necessary.

## Main blockers

1. Memory necessity is unproven versus a simple UCC-style catastrophic predictor.
2. Recoverability concepts are underdefined.
3. Counterfactual branching may be hard to validate.
4. The idea risks collapsing into failure memory plus metadata.
5. Benchmark evaluation could look contrived without a rigorous hazard subset.

## What would justify the memory branch

Only one result pattern really saves it:
- retrieval-conditioned recoverability estimation beats parametric UCC on **rare-hazard / OOD** decisions,
- and that gain translates to lower end-to-end catastrophic failure rate.

## Recommended path

1. Keep `UCC` as the main paper path.
2. Run a small saved-state pilot comparing:
   - heuristic
   - UCC-parametric
   - retrieval-conditioned UCC
3. Promote memory only if it clearly wins where memory should matter.

## Decision rule

- If retrieval beats UCC on OOD rare hazards: consider a memory-centered paper.
- If retrieval does not beat UCC: keep memory as appendix or follow-up, and submit UCC.
