# J Intervention Reproducibility Audit

**Date:** 2026-08-15  
**Status:** the original single-run J response surface is not reproducible under
the currently observable executor; the MOSAIC off-grid result is invalidated by
its failed exact-grid control.

## Trigger

MOSAIC registered a development-only local closure gate around the 36 states
where the original 2,000-state cache reported a J success while all atomic
sources failed. For every successful grid point, the probe evaluated valid
`+/-0.05` one-coordinate perturbations.

The predeclared thresholds were:

- exact-success retention at least 90%;
- exact canonical-action agreement at least 80%.

The raw off-grid result was 14.24% success retention and 0.35% exact canonical
agreement over 288 anchor/probe pairs. This appears to reject local continuity,
but it cannot be interpreted until the exact-grid control reproduces the anchor.

## Exact-grid control failure

The original 3x3 gains were rerun on the same 36 states.

| Check | Result |
|---|---:|
| Previously successful anchor points reproduced | 14 / 86 (16.28%) |
| States retaining any J success somewhere on the 3x3 grid | 9 / 36 (25.0%) |
| Current control-1 successful gain points | 46 / 324 |
| Current control-1 vs control-2 success agreement | 98.15% |
| Current control-1 vs control-2 exact parsed-action agreement | 84.57% |
| Current control-1 vs control-2 raw-text identity | 73.15% |

The two current controls are therefore largely internally stable, but they do
not reproduce the old surface. A stricter state-12 audit then restored the old
execution arrangement: full 2,000-state manifest, eight-way retrieval-aware
sharding, original shard 4, and GPU 4. Every one of state 12's six old successful
J gains failed, typically moving from the old click `(994.5,2169.0)` to
`(918,899)` or an invalid parse. State ordering/sharding is not the explanation.

## Version checks

The following hashes still match the frozen environment:

- policy weights/config/tokenizer;
- QFormer checkpoint;
- P checkpoint;
- joint type embeddings;
- retrieval manifest and trajectory payload;
- composition implementation;
- injection implementation.

The inference script was extended after the original run with an optional
explicit-gain CLI. Its default tensor construction and generation path are
unchanged, but this makes the current file hash differ from the stored manifest.
More importantly, the original environment manifest did not record installed
PyTorch/Transformers builds, CUDA/SDPA kernel choice, deterministic settings,
or a replay checksum on control states. The present runtime is PyTorch
`2.10.0a0+a36e1d39eb.nv26.01.42222806`, CUDA `13.1`, cuDNN `91701`, and
Transformers `5.5.0`.

No single omitted variable has yet been identified as the cause. The evidence
supports an executor-closure failure, not a claim that one particular library
changed.

## Claim consequences

### Retained

- E has measured unique utility in the frozen atomic cache.
- Memory composition can produce exact successes unavailable to atomic sources:
  even the current rerun retains J success on 9 of the 36 audited states.
- Fixed full-gain concatenation is not an adequate description of useful joint
  behavior.
- A method must model policy-conditional intervention effects rather than
  semantic relevance alone.

### Rejected or suspended

- The old claim that a deterministic per-state 3x3 J teacher contributes a
  reproducible 36/2,000 exact successes is suspended.
- The current response surface cannot supervise continuous MOSAIC until exact
  branch replay closes.
- The raw off-grid 14.24%/0.35% result is not used to claim discontinuity,
  because its anchor control failed first.

## Method implication

The next defensible object cannot be a point-estimate teacher `J*(x)` from one
execution. Two possibilities remain:

1. repair and fully pin deterministic execution, regenerate the response
   surface, and only then reconsider continuous compilation; or
2. treat executor realization as an explicit nuisance variable and learn a
   stability-aware intervention from replicated controlled branches.

The second route is potentially a stronger ICLR method only if it remains tied
to heterogeneous memory intervention and demonstrates robust E/J realization;
generic robustness or repeated self-consistency would be drift.

## Artifacts

- Selection and registered gains: `artifacts/mosaic/offgrid_probe_eps005/selection.json`
- Raw off-grid analysis: `artifacts/mosaic/offgrid_probe_eps005/analysis.json`
- Current exact controls: `artifacts/mosaic/offgrid_probe_eps005/control/` and `control2/`
- Original-sharding state-12 control: `artifacts/mosaic/offgrid_probe_eps005/strict_control_shard4/`
