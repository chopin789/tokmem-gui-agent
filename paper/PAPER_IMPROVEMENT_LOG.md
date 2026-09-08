# Paper improvement log

## Round 3 — ICLR-style review (Claude, 2026-09-07)

Reviewer: Claude (local, no external model), calibrated against three
ICLR 2025 Oral/Spotlight references re-downloaded to
`literature/iclr_method_refs/` (Snell test-time compute; UGround; OS-Atlas).

**Score at round start: 6/10 (weak accept), confidence 4/5.**

### Weaknesses identified (priority order)

- **W1 — No external positioning block.** Every number in the paper is an
  internal matched comparison. A reviewer cannot anchor 48.53% against the
  published state of the art on the same underlying datasets. UGround and
  OS-Atlas both put published baselines in every results table with explicit
  input/protocol columns; OS-Atlas Table 5 reports step-SR on GUI-Odyssey
  (SeeClick 53.92, Qwen2-VL-7B 60.23, OS-Atlas-7B 61.98) and
  AndroidControl-High (59.11 / 69.72 / 71.17) under its own re-split and
  matcher. The paper needs a clearly-caveated context table plus one honest
  paragraph on where frozen-policy verification sits relative to SFT agents.
- **W2 — References too thin (10 entries).** Missing: verifier line (Cobbe
  2021; Lightman ICLR 2024; self-consistency ICLR 2023), repeated-sampling
  coverage (Large Language Monkeys), grammar-constrained decoding (PICARD;
  Geng 2023), GUI agent context (SeeAct, Set-of-Mark, Mind2Web, AitW,
  AndroidWorld), agent memory (Reflexion, Voyager/ExpeL). Round 2 reviewer
  already asked for "more positioning citations".
- **W3 — Limitations not a visible unit.** Scope constraints are scattered in
  one Discussion paragraph. ICLR reviewers expect an explicit limitations
  treatment: offline next-action vs end-to-end, one policy family, one
  verifier family (ExtraTrees), mobile-specific grammar, the −0.85 pp
  boundary, dependence on cached benchmark evaluators.
- **W4 — Grammar design rationale missing.** Why exactly these ten actions?
  The selection principle (parameter-free, benchmark-normalizable, fixed
  serialization) is implicit in the appendix but never stated as a design
  rule in §3.3; a reviewer will ask what happens on other platforms and why
  closure should not grow.
- **W5 — Frozen policy identity never stated.** The policy family
  (Qwen3-VL with memory-conditioned prompting, per
  `docs/VERA_METHOD_REPORT_2026-08-15.md`) does not appear anywhere in the
  paper. Reviewers will ask; it also matters for the single-backbone
  limitation.
- **W6 — Conclusion 12 lines, no future-work signal.**
- **W7 — Local artifacts absent.** The result JSONs live on the original
  8×H100 machine; experiments that need candidate banks cannot be re-run
  here. Round 3 therefore adds analysis/positioning/writing work; no new
  bank-level numbers are fabricated.

### Round 3 revision plan

1. External context table + positioning paragraph (W1).
2. Related-work expansion + verified bib entries (W2).
3. Explicit limitations paragraph block in Discussion (W3).
4. Grammar design-principle sentences in §3.3 (W4).
5. Policy identity sentence in §4 protocol + appendix (W5).
6. Conclusion expansion (W6).
7. Recompile with tectonic; check 9-page main-text budget.

### Round 3 result (all seven applied)

The round-3 revision applied all seven items and recompiled with `tectonic`;
the PDF builds cleanly at 13 pages — main text 1–9 (exactly at the ICLR
9-page limit before references), references 10–11, appendix 12–13. All 22
bibliography entries are now cited and resolve with no undefined-reference
warnings.

1. **External positioning table** — a new `sec:external-positioning` block in
   §5 places three published agents (GPT-4o, OS-Atlas-4B/7B, SeeClick) beside
   our generated and closed-bank rows on the same underlying datasets, with an
   explicit "not comparable in-evaluator" caveat and the claim that we do not
   compete for the SFT leaderboard.
2. **Related work expanded** — new/intensified paragraphs for GUI grounding &
   action selection (Set-of-Mark, SeeAct, Mind2Web), memory (Reflexion),
   verifier/test-time-compute (Cobbe, self-consistency, Lightman, Monkeys),
   and constrained decoding (PICARD, grammar decoding). Bibliography grew
   10 → 22 entries, each key verified against a real record.
3. **Limitations** — explicit `\subsection{Limitations}` in §6 covering frozen
   policy family, one verifier, mobile-specific grammar, the −0.85 pp boundary,
   and next-action-not-end-to-end scope; plus a CEV non-dominance caveat.
4. **Grammar design rule** — §3.3 now states the two-property inclusion rule
   (parameter-free + benchmark-normalizable serialization), why element
   actions are excluded, and that transferring to web/desktop is a
   grammar-substitution change.
5. **Policy identity** — §4 states the frozen Qwen3-VL policy family and the
   single-family rationale for isolating candidate support from capacity.
6. **Conclusion expanded** to two paragraphs with a forward-looking sentence.
7. **Recompile clean.**

### Self-score after round 3 (Claude as ICLR reviewer)

| Criterion | Round 2 | Round 3 |
|---|---:|---:|
| Problem / method clarity | 6 | 7 |
| Empirical validity | 7 | 7 |
| Positioning vs published work | 4 | 6 |
| Limitations / honesty | 5 | 7 |
| Citation breadth | 4 | 6 |
| Venue readiness (as-is) | 6 | 6.5 |
| **Overall** | **6.0 (weak accept)** | **6.5 (weak accept, leaning accept)** |

**Remaining blocker to a clear accept:** a single policy/backbone family
(Qwen3-VL). A reviewer will ask whether closure survives a different proposal
distribution. That is the one improvement that needs fresh GPU experiments on
the 8×H100 machine, not writing. All writing/positioning items round-2
reviewers requested are now addressed.

### Round 3 addendum — full allocation frontier appendix (planned by Claude, executed by Codex)

Claude planned the edit; Codex (gpt-5.3-codex-spark via MCP; gpt-6-astra and
gpt-5.6-sol were at capacity) executed it under a fixed-number, two-file-only
constraint. Added `app:frontier-full` to the appendix with the complete R082
compute-matched allocation frontier: the 9-allocator x 4-benchmark trapezoidal
area table (`tab:frontier-full`, oracle row separated as non-deployable) and
the paired CEV-vs-random budget-level gains (`tab:cev-paired`), plus an honest
closing paragraph (12/12 positive means vs random; 32/36 positive seed-level;
CEV vs uniform-J 5+/5-/2 tied, neither dominates; oracle 1.56 macro points of
remaining headroom). One cross-reference sentence added in section 5. Claude
independently verified every number against
`docs/VERA_R082_CROSS_BENCHMARK_COMPUTE_FRONTIER_2026-08-16.md` (43/43 area
numbers match; paired gains match; no unicode dashes), recompiled clean
(14 pages, references begin on page 9, labels resolve, no undefined refs).
This closes the R082 decision item "report both full curves without a
universal dominance claim".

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
