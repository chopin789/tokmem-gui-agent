# Refinement Report

**Problem:** Turn failed fixed fusion into a strong source-level GUI memory method.  
**Initial approach:** Bank-12 procedural source plus CoMEM episodic source.  
**Date:** 2026-08-14  
**Rounds:** 3 / 5  
**Final score:** 9.1 / 10  
**Final verdict:** READY

## Output Files

- Review summary: `refine-logs/REVIEW_SUMMARY.md`
- Final proposal: `refine-logs/FINAL_PROPOSAL.md`
- Score history: `refine-logs/score-history.md`
- Round reviews/refinements: `refine-logs/round-*.md`

## Method Evolution Highlights

1. Replaced semantic relevance and weighted scalar targets with policy-conditional
   lexicographic pairwise intervention preferences.
2. Replaced ambiguous `PE` concat with calibrated joint intervention `J`, whose
   teacher gains, score, action loss, and inference execution share one identity.
3. Added explicit no-memory selective prediction, source/version hashing, and a
   versioned held-out risk–coverage calibration artifact.

## Pushback and Drift Log

| Pressure | Response | Outcome |
|---|---|---|
| Treat weak naive CoMEM fusion as evidence against episodic complementarity | Kept H2/H3; interpreted result as evidence against uncontrolled fusion | Preserved ambition |
| Return to retriever/compressor engineering | Reused both sources and isolated missing arbitration mechanism | Clean novelty boundary |
| Shrink into analysis-only paper | Converted the observed failure into intervention-supervised method | Method paper retained |
| Add a second composition network | Built `J` inside the same controller | Complexity budget preserved |

## Remaining Empirical Obligations

- Establish oracle headroom before full training.
- Show unique positive-utility coverage for P and E and measurable J synergy.
- Beat matched relevance-gate, fixed fusion, source-only, and no-memory baselines.
- Validate long-horizon task success, OOD calibration, negative transfer, and
  source-choice regret with multiple seeds and leakage-safe retrieval banks.

## Raw Reviewer Responses

See `round-1-review.md`, `round-2-review.md`, and `round-3-review.md`.

## Next Step

Generate the aligned `{0,P,E,J}` intervention cache and run the oracle-headroom
gate before spending compute on full controller training.

