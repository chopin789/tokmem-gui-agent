# R084 — Official GUI-Odyssey Reconstruction

Date: 2026-08-16

## Decision

**The complete simulator-free GUI-Odyssey suite is ready.** The official
split archive, annotations, and split definitions are now local and isolated
inside `gui-agent-new`; the two source directories were not modified.

## Integrity closure

- The nine-part screenshot archive was merged into a 92.64 GB ZIP.
- All 127,894 archive entries passed full CRC validation with zero errors.
- Extraction produced 127,893 screenshot files plus the archive directory
  entry.
- All 8,334 official annotation files are present.
- Every test episode in Task, App, Device, and Random has both its annotation
  and every referenced screenshot.

| Split | Test episodes | Test states | Apps | Devices | Complete |
|---|---:|---:|---:|---:|---:|
| Task | 1,135 | 19,103 | 65 | 6 | yes |
| App | 1,169 | 17,826 | 155 | 6 | yes |
| Device | 1,381 | 21,149 | 197 | 1 | yes |
| Random | 1,666 | 25,807 | 202 | 6 | yes |

The earlier 3,635-state / 200-episode Task bank is therefore a valid
development block, not the full official Task result.

## Evaluator schema check

Gold-action dry runs exercise the same prompt construction, action conversion,
text matching, and official matcher used by model predictions:

| Split | State action match | Full-episode success | Type accuracy | Text accuracy |
|---|---:|---:|---:|---:|
| Task | 99.99% | 99.82% | 100.00% | 99.91% |
| App | 99.99% | 99.83% | 100.00% | 99.87% |
| Device | 99.99% | 99.86% | 100.00% | 99.91% |

The small non-100% ceiling comes from the preserved matcher/text rules on a few
gold annotations; it is now explicit and applies identically to every method.
No action family or split fails the schema gate.

## Active execution

Before accepting the first full generation, an action-space audit found that
the model prompt listed click/type/scroll/back/long-press/terminal actions but
omitted the official `PRESS_HOME` and `PRESS_RECENT` primitives. This is
material: Task contains 1,590 HOME states, and the preserved 200-episode base
run scored zero on that action. The evaluator already supported the actions;
the prompt and explicit parser aliases now do as well. The incomplete run was
stopped before any shard result was written and remains under
`artifacts/vera/r084/task/` as an audit record.

The corrected run is isolated under
`artifacts/vera/r084/task_actionspace_v2/`. A five-episode smoke covers five
HOME and one RECENT state with 100% valid parsing; the unadapted base still
does not solve those actions, so they remain real candidate-generation
headroom rather than an evaluator artifact.

1. Generate full Task `0` and `P` drafts over all 19,103 states.
2. Build the aligned `E` and nine-point `J` bank using complete train-only
   retrieval episodes.
3. Run episode-disjoint Task OOF with fixed/full/online-CEV comparisons.
4. Freeze the Task-trained verifier/gate and evaluate App and Device shifts;
   Candidate-Prior Transport may use only their declared calibration episodes.
5. Keep Random as an auxiliary appendix split unless it adds a distinct claim.

The Task atomic generation is state-balanced across two base shards and six
procedural shards so all eight H100s remain productively occupied.

The official Task-train retrieval source is also complete: 7,199 train-only
episodes, 108,790 demonstrated actions, and a 7,199-by-512 CLIP text index.
All 1,135 Task test episodes are excluded before indexing.

## Artifacts

- Reconstruction audit: `artifacts/vera/r084/gui_odyssey_official_audit.json`
- Official data root: `artifacts/datasets/gui_odyssey_latest/official_root/`
- Task/App/Device gold dry runs: `artifacts/vera/r084/dryrun_*/`
- Superseded incomplete action-space run: `artifacts/vera/r084/task/`
- Corrected active Task generation: `artifacts/vera/r084/task_actionspace_v2/`
- Train-only retrieval source: `artifacts/vera/r084/task/odyssey_task_train.*`
- Train-only text index: `artifacts/indices/odyssey_task_train_clip_v1.*`
