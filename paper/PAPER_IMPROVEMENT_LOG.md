# Paper improvement log

## Round 1 — ICLR-style review and revision

Reviewer: `/root/paper_draft_review` (secondary Codex reviewer)  
Initial score: **5/10, borderline reject; confidence 4/5**

The review identified the main attribution risk: the generated and closed banks
were each paired with a separately fitted candidate-conditioned verifier, so a
headline difference could combine candidate support, training rows, and
candidate identity. It also requested exact evaluator provenance, a clean
separation of the fresh held-out and OOF protocols, and a restrained role for
CEV. The review noted that the manuscript's tone and concentrated scope
discussion were already appropriate.

### Experiments added

1. `cross_bank_2x2_fresh935.json`: a frozen 2×2 control crossing each
   dev-200-trained verifier with generated and closed candidates on the fresh
   935-episode complement. The generated-trained verifier changes from 43.87%
   to 43.69% when grammar rows are appended; the closed-trained verifier gains
   4.50 points when the closed bank is exposed. Retraining changes generated-bank
   accuracy by only 0.16 points.
2. `cross_bank_2x2_identity_masked_fresh935.json`: a stricter common-schema
   replication that removes disagreement, source-identity, and primitive-identity
   columns before refitting both verifiers. It gives a 4.43-point closed-bank
   effect, a 0.13-point generated-trained effect, and a 4.30-point
   difference-in-differences interaction; the closed-bank effect is positive in
   all three seed-wise intervals.

### Writing and protocol fixes

- Reframed the main intervention as closed-bank training plus candidate
  exposure, rather than claiming a frozen-score isolation of support alone.
- Replaced the implementation-inaccurate deduplication/“official matcher”
  description with the actual append-and-retain grammar serialization and an
  explicit evaluator mapping table.
- Made the fresh held-out complement and episode-disjoint OOF roles explicit;
  labeled AndroidControl/MobiBench effectiveness rows as OOF.
- Kept CEV secondary and called its savings model-draft reduction, not total
  compute reduction.
- Preserved the requested academic voice: direct claims, no progress-report
  narration, and one concentrated scope paragraph instead of repeated
  limitations.

## Round 2

The common-schema control and the second revision are complete; the second
reviewer pass scored the manuscript **6/10 (Weak Accept; confidence 4/5)**.
The reviewer judged the attribution substantially strengthened and the paper
plausibly acceptable as an empirical design-principle paper for frozen mobile
GUI policies. The final fixes put the identity-masked result in the main
results paragraph, identify the ordinary 2x2 table as the truncation/padding
control, and use exact normalized evaluator wording. Remaining suggestions are
non-blocking: a stronger algorithmic transfer baseline, more positioning
citations, and potentially moving the full CEV frontier to the appendix.
