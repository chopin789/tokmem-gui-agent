# Retrieval Version Audit

Date: 2026-08-14 UTC

## Finding

The preserved trajectory embeddings are structurally valid but incompatible
with the current CLIP runtime. Re-encoding an index row's own task description
with `openai/clip-vit-base-patch32` under the frozen v5.5 environment yielded
approximately `0.1` cosine similarity to its stored vector, rather than the
near-identity expected from a version-compatible index. Retrieval with that
artifact consequently returned implausible neighbors.

This is treated as an artifact-version failure, not evidence against episodic
utility. CUMA's `V` must bind the embedding model, library/API version, index
bytes, normalization, task bank, and exclusion policy.

## Corrective action

The old files remain untouched. `scripts/rebuild_text_index.py` regenerated a
new normalized 512-D index for all 3,396 AC trajectories:

- prefix: `artifacts/indices/ac_train_clip_v5`
- CLIP model: `openai/clip-vit-base-patch32`
- shape: `[3396, 512]`
- row self-cosine range: `[0.99999964, 1.00000024]`
- exact task strings are excluded during query-time retrieval.

On the first 500 AC-HL states (95 unique instructions), the rebuilt index had
mean/median top-1 cosine `0.841/0.853`, versus `0.192/0.210` for the
low-coverage 818-trajectory artifact in the 32-state diagnostic. The comparison
is a retrieval-alignment sanity result, not a policy-success result.

## Consequence for the method paper

This failure mode strengthens the need for CUMA's versioned intervention cache:
source identity is not merely a checkpoint filename. All `{0,P,E,J}` outcomes
must be regenerated whenever retrieval embeddings or their encoder version
changes; otherwise paired utility targets are ill-defined.
