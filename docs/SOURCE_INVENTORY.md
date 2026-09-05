# Source Inventory and Preservation Record

Date: 2026-08-15 UTC

## Preservation guarantee

The two source directories were treated as read-only during creation of this
workspace. Nothing was moved, renamed, deleted, or edited in either source.

| Source | Role | Preserved location | Copied location |
|---|---|---|---|
| Main TokMem workspace | Procedural Bank-12 code and experiments | `/gemini/space/private/xb/gui-agent` | `legacy/procedural/` |
| H100 CoMEM workspace | Episodic retrieval/compression experiments | `/gemini/space/private/xb/guizhouh100/gui-agent` | `legacy/episodic/` |

The main source was at Git commit
`e9b29212ce6b2947481ba0e77868f519ecf036b4` and had a clean working tree at
copy time. The H100 workspace was not a Git repository.

## Copied scope

From the procedural source:

- all method scripts;
- Bank-12, 7-token, flat-12, LoRA, base, Odyssey, MobiBench, SOP, analysis,
  oracle-routing, and lightweight distillation results;
- Bank-12 checkpoint bundles;
- AndroidControl training JSONL files;
- benchmark code for AndroidWorld, GUI-Odyssey, MobiBench, and OS-Genesis.

The four duplicated 8.9 GB full-model distillation checkpoints, the local Python
environment, the 16 GB base-model mirror, unrelated `google-research` projects,
and redundant screenshot archives were deliberately not copied. They remain at
their original paths and are not author-method assets.

From the episodic source, all 211 files were copied, including:

- Bank-12 checkpoint;
- FAISS/NumPy trajectory databases;
- CoMEM and CoMEM+Bank-12 logs;
- integration analysis and implementation checklist;
- available screenshots and AndroidControl support files.

The original episodic database referenced screenshots that were stored only in
the preserved procedural workspace. The organized workspace now also contains
the exact referenced image closure at
`legacy/episodic/data/trajectory_images/`: 3,628 unique PNG files covering
4,383 step references across 818 trajectories. These files were copied; their
originals were not changed.

Because the legacy H100 directory retained aggregate CoMEM logs but not aligned
per-state predictions, it cannot supply a valid E/J oracle cache. The official
CoMEM implementation was therefore pinned at commit
`b39592e8cba70e3fa8660afe0bd09b210ee84b62` under
`external/CoMEM-Agent-official/` for a reproducible reconstruction.

## Integrity spot checks

| Asset | SHA-256 |
|---|---|
| Procedural README, source and copy | `79c682fb713079747728188f0789861c50eee69c910ea7cfae95fc5973246ff9` |
| Episodic README, source and copy | `7892ffbf33d0c4cb13ec414b0314322a9d617ed2738e64ac24f89c3076655aa4` |
| Bank-12 embeddings, source and copy | `253991f541a595cd4fc2ccc40a363afbfb2f76e1a3e4ce38fab553bcc7a75de9` |
| AC-train FAISS index, source and copy | `8220090d1fb63ab6de2ad8658ec350bb2662a9ecac8478fc39a72b9aa68b9fe7` |

Current organized workspace size after the frozen 2,000-state expansion is
approximately 30 GB. Final verification observed 33,808 files, including
generated intervention and controller caches.
