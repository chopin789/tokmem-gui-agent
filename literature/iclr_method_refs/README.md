# Selected ICLR Method References

This directory contains three papers selected for direct relevance to
VERA-Bank-v4. They cover adaptive test-time computation, generalist GUI action
models, and comprehensive GUI-agent evaluation.

| Local PDF | Paper | Venue status | Why it matters for VERA |
|---|---|---|---|
| `2408.03314_scaling_test_time_compute.pdf` | Charlie Snell, Jaehoon Lee, Kelvin Xu, and Aviral Kumar. *Scaling LLM Test-Time Compute Optimally Can Be More Effective than Scaling Parameters for Reasoning.* | ICLR 2025 Oral | Establishes the proposer/verifier view, compute-matched Best-of-N comparisons, and per-instance adaptive compute allocation. |
| `2410.23218_os_atlas.pdf` | Zhiyong Wu et al. *OS-ATLAS: A Foundation Action Model for Generalist GUI Agents.* | ICLR 2025 Spotlight | Shows the expected breadth of GUI experiments: full standard splits, mobile/web/desktop coverage, OOD evaluation, multiple backbones, and type/grounding/step metrics. |
| `2410.05243_uground.pdf` | Boyu Gou et al. *Navigating the Digital World as Humans Do: Universal Visual Grounding for GUI Agents.* | ICLR 2025 Oral | Shows how to combine cached offline GUI benchmarks, controlled same-planner comparisons, scaling ablations, and manual error decomposition. |

The corresponding literature-guided experiment decisions are in
`../../docs/LITERATURE_GUIDED_EXPERIMENT_PLAN_2026-08-16.md`.

