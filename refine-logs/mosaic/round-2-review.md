# MOSAIC Round 2 Review

<details open>
<summary>Full raw GPT-5.4 xhigh review</summary>

Overall: 8.1/10 — REVISE

Quick verdict:
- Anchor preserved: yes
- Dominant contribution sharper: yes, materially
- Simpler: yes
- Frontier leverage appropriate: yes

Scores

- Problem Fidelity: 9/10
- Method Specificity: 8/10
- Contribution Quality: 8/10
- Frontier Leverage: 8/10
- Feasibility: 7/10
- Validation Focus: 9/10
- Venue Readiness: 7/10

Why this is better

- The anchor is now cleanly preserved: it still targets the learned E/J realization failure, not generic memory trust or reranking.
- The dominant contribution is much sharper: branch-supported action target + measured dose basin + through-policy executed-dose optimization is a real mechanism, not just softer gain supervision.
- It is simpler in the right way: removing the all-positive mixture, margin patch, and silent quantized fallback makes the story cleaner.
- Frontier leverage is now appropriate: OGLS-style distillation is a matched foil, not the paper’s identity.

What still blocks READY

1. Off-grid closure is still the central unresolved risk.

The proposal is now honest about this, which is good. But the method’s identity still depends on continuous executed-dose generalization from a sparse grid. Until the pre-registered gate passes, MOSAIC remains a conditional claim, not a settled one.

2. The training signal is much better, but still somewhat brittle in sparse-support states.

If `C*` is a singleton or tiny basin, `L_basin` can become “go near the only measured success point” more than “learn a transferable response structure.” That is not fatal, but it means the paper may win only on broad basins and fail exactly where J is rare and sharp.

3. There is still a mild pseudo-novelty failure mode.

If the matched ablation without `L_basin` is close, reviewers will say the basin geometry is decorative and compress the method back to branch distillation plus a dose gate. The revised proposal now knows this, but the paper still lives or dies on that ablation.

Main critique by dimension

- Problem Fidelity 9: strong; this is now tightly tied to the stopped controller’s actual failure.
- Method Specificity 8: much improved; the cluster selection and basin loss make the target concrete.
- Contribution Quality 8: now defensible, but only if basin coupling shows real lift over matched soft distillation.
- Frontier Leverage 8: modern and well-scoped; not over-claiming.
- Feasibility 7: implementation is feasible, but empirical feasibility still hinges on off-grid closure.
- Validation Focus 9: strong and disciplined.
- Venue Readiness 7: much closer, but not READY while the main continuous claim is gated by an unresolved empirical risk.

Drift warning

Low drift right now.

It becomes drift if they:
- reintroduce snapped/nearest-grid execution after the gate fails,
- add an online verifier/reranker,
- fall back to gain/outcome prediction as the real decision object,
- or broaden the framing back to generic memory control/trust.

Simplification opportunities

1. Keep the primary story to Claims 1–2 only. Do not let latency/deployment observations creep back into the main contribution.

2. Do not add richer cluster-merging heuristics unless diagnostics show exact-action fragmentation is common. The current exact canonical clustering is cleaner.

3. Keep the objective minimal. Resist adding extra contrastive/margin terms unless a specific failure is observed on development.

Modernization opportunities

1. If possible, distill only over canonical structured-action slots rather than broader token top-k mass, so the target aligns even more directly with exact GUI correctness.

2. Add analysis of basin width / singleton-cluster frequency / distance-to-support versus success. That would make the continuous-closure story much more convincing.

Remaining action items

1. Run the off-grid gate first. If it fails, stop the continuous MOSAIC claim immediately.

2. Measure how often beneficial states have multiple positive canonical-action clusters and whether choosing one `C*` discards meaningful signal.

3. Report performance conditioned on basin structure: singleton versus multi-point, narrow versus broad, E-only, J-only, and strict synergy.

4. On the fresh split, require positive net E/J contribution explicitly, not just overall gain via more null use.

Bottom line

This revision crosses the line from “interesting but compressible” to “real method proposal.” It is now much closer to an ICLR-worthy pitch. But it is still not READY because one blocking issue remains: the paper’s core continuous executed-dose claim is still unproven and could fail at the off-grid gate.

</details>
