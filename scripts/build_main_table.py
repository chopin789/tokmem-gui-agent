#!/usr/bin/env python3
"""Generate the main-table rows from frozen experiment artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ROWS = [
    ("GUI-Odyssey dev preview", 3635, 200, "odyssey", "odyssey_grammar_closure_oof/summary_vs_generated_bank.json"),
    ("AndroidControl-High", 7708, 1412, "ac", "ac_high_grammar_closure_oof/summary_vs_generated_v3.json"),
    ("MobiBench extra", 2387, 375, "mobi", "mobibench_extra_grammar_closure_oof/summary_vs_generated_v3.json"),
]
R088 = ROOT / "artifacts/vera/r088/official_task"


def load(path: Path) -> dict:
    with path.open() as handle:
        return json.load(handle)


def fmt(values, scale=100.0):
    values = np.asarray(values, dtype=float) * scale
    return f"{values.mean():.2f} +/- {values.std(ddof=1):.2f}"


def fmt_tex(values, scale=100.0):
    values = np.asarray(values, dtype=float) * scale
    return rf"${values.mean():.2f} \pm {values.std(ddof=1):.2f}$"


def main():
    r088_analysis_path = R088 / "prospective/closure_vs_generated_fresh935.json"
    official_ready = r088_analysis_path.is_file()
    lines = [
        "# Main table generated from experiment artifacts",
        "",
        (
            "The GUI-Odyssey effectiveness row is the frozen fresh-episode R088 evaluation."
            if official_ready
            else "These rows are provisional; GUI-Odyssey still uses the R085 development evaluation."
        ),
        "",
        "## A. Grammar-closure effectiveness",
        "",
        "| Dataset / split | States (episodes) | Generated bank | Grammar-closed (ours) | **Gain (pp)** | Seed-wise 95% CI envelope |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    effectiveness = []
    efficiency = []
    for row_index, (name, states, episodes, prefix, rel) in enumerate(ROWS):
        if row_index == 0 and official_ready:
            analysis = load(r088_analysis_path)
            generated_report = load(R088 / "prospective/generated_fresh935.json")
            closed_report = load(R088 / "prospective/closed_fresh935.json")
            name = "GUIOdyssey Task (fresh held-out)"
            states, episodes = analysis["states"], analysis["episodes"]
            generated = [run["success_rate"] for run in generated_report["variants"]]
            closed = [run["success_rate"] for run in closed_report["variants"]]
            delta = [run["strata"]["all"]["delta_pp"] for run in analysis["runs"]]
            intervals = [
                run["strata"]["all"]["episode_cluster_bootstrap_95_delta_pp"]
                for run in analysis["runs"]
            ]
        else:
            comparison = load(ROOT / "artifacts/vera/r085" / rel)
            generated = [run["baseline_success_rate"] for run in comparison["runs"]]
            closed = [run["success_rate"] for run in comparison["runs"]]
            delta = [run["delta_pp"] for run in comparison["runs"]]
            intervals = [
                run["episode_cluster_bootstrap_95_delta_pp"]
                for run in comparison["runs"]
            ]
        ci_envelope = (
            min(interval[0] for interval in intervals),
            max(interval[1] for interval in intervals),
        )
        lines.append(
            f"| {name} | {states:,} ({episodes:,}) | {fmt(generated)} | {fmt(closed)} | "
            f"**{np.mean(delta):+.2f} +/- {np.std(delta, ddof=1):.2f}** | "
            f"[{ci_envelope[0]:+.2f}, {ci_envelope[1]:+.2f}] |"
        )
        display_name = name
        if row_index > 0 and "(OOF)" not in display_name:
            display_name = f"{display_name} (OOF)"
        effectiveness.append(
            (display_name, states, episodes, generated, closed, delta, ci_envelope)
        )

        cheap, cev, full, drafts, reductions = [], [], [], [], []
        r088_staged_ready = all((R088 / f"staged_oof/seed{seed}.json").is_file() for seed in (17, 29, 43))
        for seed in (17, 29, 43):
            if row_index == 0 and r088_staged_ready:
                staged = load(R088 / f"staged_oof/seed{seed}.json")
            else:
                staged = load(ROOT / f"artifacts/vera/r085/staged_grammar_cev/{prefix}_seed{seed}.json")
            cheap.append(staged["variants"]["threshold_value_staged_0"]["success_rate"])
            cev.append(staged["variants"]["threshold_value_staged_0p75"]["success_rate"])
            full.append(staged["variants"]["threshold_value_staged_1"]["success_rate"])
            cost = staged["cost"]["threshold_value_staged_0p75"]
            drafts.append(cost["drafts_per_state"])
            reductions.append(cost["draft_reduction_vs_full_generated_bank"] * 100)
        if row_index == 0:
            efficiency_name = (
                "GUIOdyssey Task (OOF)"
                if r088_staged_ready
                else "GUIOdyssey dev preview (R085)"
            )
        else:
            efficiency_name = f"{name} (OOF)" if "(" not in name else name
        efficiency.append((efficiency_name, cheap, cev, full, drafts, reductions))

    lines += [
        "",
        "## B. Adaptive-compute operating point",
        "",
        "| Dataset / split | Cheap bank | CEV@75% | Full bank | **Gain over cheap (pp)** | Drafts / state | Draft reduction |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, cheap, cev, full, drafts, reductions in efficiency:
        gain = (np.asarray(cev) - np.asarray(cheap)) * 100
        lines.append(f"| {name} | {fmt(cheap)} | {fmt(cev)} | {fmt(full)} | **{gain.mean():+.2f}** | {np.mean(drafts):.2f} | {np.mean(reductions):.1f}% |")

    lines += [
        "",
        "Rates are percentages (mean +/- sample standard deviation across seeds 17/29/43).",
        "The CI column is the conservative envelope from the three seed-wise paired episode-cluster 95% intervals.",
        "The effectiveness and staged-efficiency blocks use their respective matched verifier protocols and should not be subtracted across blocks.",
    ]
    if official_ready and not r088_staged_ready:
        lines.append(
            "GUI-Odyssey Panel B remains an explicitly labeled R085 development preview until the official R088 OOF runs finish."
        )
    output = ROOT / "tables/main_results.md"
    output.write_text("\n".join(lines) + "\n")
    print(output)

    tex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Matched effectiveness and adaptive-compute results. In block A, the GUIOdyssey row is a frozen dev-200-to-held-out-935 evaluation, while AndroidControl and MobiBench are episode-disjoint OOF evaluations. Block B reports secondary OOF deployment operating points, including the official GUIOdyssey Task split. Rates are mean $\pm$ sample standard deviation across seeds 17/29/43; intervals are the conservative envelope of seed-wise paired episode-cluster intervals.}",
        r"\label{tab:main-results}",
        r"\small",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"\multicolumn{7}{l}{\textbf{A. Grammar-closure effectiveness}} \\",
        r"Dataset / split & States (episodes) & Generated & Closed (ours) & Gain (pp) & \multicolumn{2}{c}{95\% CI envelope} \\",
        r"\midrule",
    ]
    for name, states, episodes, generated, closed, delta, ci in effectiveness:
        tex.append(
            f"{name} & {states:,} ({episodes:,}) & {fmt_tex(generated)} & "
            f"{fmt_tex(closed)} & $\\mathbf{{{np.mean(delta):+.2f}}}$ & "
            + r"\multicolumn{2}{c}{$\left["
            + f"{ci[0]:+.2f},\\,{ci[1]:+.2f}"
            + r"\right]$} "
            + r"\\"
        )
    tex += [
        r"\midrule",
        r"\multicolumn{7}{l}{\textbf{B. Adaptive-compute operating point}} \\",
        r"Dataset / split & Cheap bank & CEV@75\% & Full bank & CEV--cheap (pp) & Drafts/state & Reduction \\",
        r"\midrule",
    ]
    for name, cheap, cev, full, drafts, reductions in efficiency:
        gain = (np.asarray(cev) - np.asarray(cheap)) * 100
        tex.append(
            f"{name} & {fmt_tex(cheap)} & {fmt_tex(cev)} & {fmt_tex(full)} & "
            f"$\\mathbf{{{gain.mean():+.2f}}}$ & {np.mean(drafts):.2f} & "
            f"{np.mean(reductions):.1f}\\% " + r"\\"
        )
    tex += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
    tex_output = ROOT / "paper/generated_tables/main_results.tex"
    tex_output.parent.mkdir(parents=True, exist_ok=True)
    tex_output.write_text("\n".join(tex) + "\n")
    print(tex_output)


if __name__ == "__main__":
    main()
