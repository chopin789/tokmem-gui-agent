#!/usr/bin/env python3
"""Build the VERA main figure directly from frozen result artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS = {
    "GUI-Odyssey\n(dev preview)": {
        "prefix": "odyssey",
        "comparison": ROOT / "artifacts/vera/r085/odyssey_grammar_closure_oof/summary_vs_generated_bank.json",
        "mechanism": ROOT / "artifacts/vera/r085/odyssey_grammar_closure_oof/mechanism.json",
        "staged_pattern": ROOT / "artifacts/vera/r085/staged_grammar_cev/odyssey_seed{seed}.json",
    },
    "AndroidControl\nHigh": {
        "prefix": "ac",
        "comparison": ROOT / "artifacts/vera/r085/ac_high_grammar_closure_oof/summary_vs_generated_v3.json",
        "mechanism": ROOT / "artifacts/vera/r085/ac_high_grammar_closure_oof/mechanism.json",
        "staged_pattern": ROOT / "artifacts/vera/r085/staged_grammar_cev/ac_seed{seed}.json",
    },
    "MobiBench\nextra": {
        "prefix": "mobi",
        "comparison": ROOT / "artifacts/vera/r085/mobibench_extra_grammar_closure_oof/summary_vs_generated_v3.json",
        "mechanism": ROOT / "artifacts/vera/r085/mobibench_extra_grammar_closure_oof/mechanism.json",
        "staged_pattern": ROOT / "artifacts/vera/r085/staged_grammar_cev/mobi_seed{seed}.json",
    },
}

R088 = ROOT / "artifacts/vera/r088/official_task"
R088_PROSPECTIVE = R088 / "prospective/closure_vs_generated_fresh935.json"
R088_OFFICIAL_MECHANISM = R088 / "closure_vs_generated.json"
R088_STAGED_COMPLETE = all(
    (R088 / f"staged_oof/seed{seed}.json").is_file() for seed in (17, 29, 43)
)
if R088_PROSPECTIVE.is_file():
    odyssey = BENCHMARKS.pop("GUI-Odyssey\n(dev preview)")
    odyssey.update(
        {
            "prospective": R088_PROSPECTIVE,
            "generated_report": R088 / "prospective/generated_fresh935.json",
            "closed_report": R088 / "prospective/closed_fresh935.json",
        }
    )
    if R088_OFFICIAL_MECHANISM.is_file():
        odyssey["mechanism"] = R088_OFFICIAL_MECHANISM
    if R088_STAGED_COMPLETE:
        odyssey["staged_pattern"] = R088 / "staged_oof/seed{seed}.json"
    BENCHMARKS = {"GUI-Odyssey Task\n(fresh official)": odyssey, **BENCHMARKS}

COLORS = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#CC79A7",
    "gray": "#7A7A7A",
    "light": "#EAF2F7",
}
BUDGET_KEYS = ["0", "0p1", "0p25", "0p5", "0p75", "1"]


def load(path: Path) -> dict:
    with path.open() as handle:
        return json.load(handle)


def mean_rates(comparison: dict) -> tuple[float, float, float]:
    baseline = np.mean([run["baseline_success_rate"] for run in comparison["runs"]]) * 100
    closed = np.mean([run["success_rate"] for run in comparison["runs"]]) * 100
    delta = np.mean([run["delta_pp"] for run in comparison["runs"]])
    return float(baseline), float(closed), float(delta)


def rates_for_config(cfg: dict) -> tuple[float, float, float]:
    if "prospective" not in cfg:
        return mean_rates(load(cfg["comparison"]))
    generated = load(cfg["generated_report"])
    closed = load(cfg["closed_report"])
    analysis = load(cfg["prospective"])
    generated_rate = np.mean([row["success_rate"] for row in generated["variants"]]) * 100
    closed_rate = np.mean([row["success_rate"] for row in closed["variants"]]) * 100
    delta = np.mean([row["strata"]["all"]["delta_pp"] for row in analysis["runs"]])
    return float(generated_rate), float(closed_rate), float(delta)


def box(ax, xy, width, height, text, face, edge, fontsize=5.25):
    patch = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.015,rounding_size=0.025",
        linewidth=1.0,
        edgecolor=edge,
        facecolor=face,
        transform=ax.transAxes,
    )
    ax.add_patch(patch)
    ax.text(xy[0] + width / 2, xy[1] + height / 2, text, ha="center", va="center", fontsize=fontsize, transform=ax.transAxes)


def arrow(ax, start, end, color="#555555", style="-|>"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=9, linewidth=1.0, color=color, transform=ax.transAxes))


def panel_method(ax):
    ax.axis("off")
    box(ax, (0.01, 0.58), 0.15, 0.20, "GUI state\n+ task", "white", COLORS["gray"])
    box(ax, (0.22, 0.58), 0.17, 0.20, "3 cheap drafts\n0  |  P  |  E", COLORS["light"], COLORS["blue"], 4.9)
    box(ax, (0.46, 0.58), 0.20, 0.20, "10 grammar ops\nno decoding", "#E8F6F0", COLORS["green"], 4.9)
    box(ax, (0.76, 0.58), 0.21, 0.20, "One verifier\nselects action", "#F7ECF4", COLORS["purple"], 4.9)
    arrow(ax, (0.16, 0.68), (0.22, 0.68))
    arrow(ax, (0.39, 0.68), (0.46, 0.68))
    arrow(ax, (0.66, 0.68), (0.76, 0.68))
    box(ax, (0.22, 0.14), 0.17, 0.18, "Value gate\nexpand?", "#FFF4DC", COLORS["orange"], 5.0)
    box(ax, (0.50, 0.14), 0.22, 0.18, "9 joint drafts\nonly if useful", "#FDECE7", COLORS["red"], 5.0)
    arrow(ax, (0.305, 0.58), (0.305, 0.32))
    arrow(ax, (0.39, 0.23), (0.50, 0.23), color=COLORS["orange"])
    arrow(ax, (0.72, 0.23), (0.865, 0.58), color=COLORS["red"])
    ax.text(0.305, 0.43, "cheap evidence", ha="center", va="center", fontsize=5.0, color="#555555", transform=ax.transAxes)
    ax.text(0.445, 0.255, "CEV", ha="center", va="bottom", fontsize=5.0, color=COLORS["orange"], fontweight="bold", transform=ax.transAxes)
    ax.text(0.03, 0.96, "(a) Structured test-time scaling", fontsize=9, fontweight="bold", va="top", transform=ax.transAxes)


def panel_gains(ax):
    labels, generated, closed, deltas = [], [], [], []
    for label, cfg in BENCHMARKS.items():
        base, ours, delta = rates_for_config(cfg)
        labels.append(label)
        generated.append(base)
        closed.append(ours)
        deltas.append(delta)
    y = np.arange(len(labels))[::-1]
    for yi, base, ours, delta in zip(y, generated, closed, deltas):
        ax.plot([base, ours], [yi, yi], color="#B8B8B8", linewidth=2.2, zorder=1)
        ax.scatter(base, yi, s=34, color=COLORS["gray"], zorder=2)
        ax.scatter(ours, yi, s=42, color=COLORS["blue"], zorder=3)
        ax.text(ours + 0.32, yi, f"+{delta:.2f} pp", va="center", fontsize=7.2, color=COLORS["blue"], fontweight="bold")
    ax.text(generated[0], y[0] - 0.28, "generated", ha="center", va="top", fontsize=5.6, color=COLORS["gray"])
    ax.text(closed[0], y[0] - 0.28, "ours", ha="center", va="top", fontsize=5.6, color=COLORS["blue"], fontweight="bold")
    ax.set_yticks(y, labels)
    ax.set_xlabel("Step success (%)")
    ax.set_ylim(-0.1, 2.35)
    ax.grid(axis="x", color="#E8E8E8", linewidth=0.7)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("(b) Matched verifier gains", loc="left", fontsize=9, fontweight="bold", pad=8)


def panel_mechanism(ax):
    if R088_OFFICIAL_MECHANISM.is_file():
        data = load(R088_OFFICIAL_MECHANISM)
        keys = ["all", "not_home_or_recent", "grammar_applicable", "no_grammar_target"]
        labels = ["All OOF", "Non-H/R", "Grammar\ntarget", "No target"]
        seed_values = np.asarray(
            [
                [run["strata"][key]["delta_pp"] for run in data["runs"]]
                for key in keys
            ]
        )
        values = seed_values.mean(axis=1)
        lowers = seed_values.min(axis=1)
        uppers = seed_values.max(axis=1)
        x = np.arange(len(keys))
        colors = [COLORS["blue"], COLORS["purple"], COLORS["green"], COLORS["gray"]]
        ax.bar(x, values, width=0.60, color=colors, zorder=2)
        ax.errorbar(
            x,
            values,
            yerr=np.vstack([values - lowers, uppers - values]),
            fmt="none",
            ecolor="#333333",
            elinewidth=0.9,
            capsize=2.5,
            zorder=3,
        )
        for xi, value in zip(x, values):
            offset = 0.65 if value >= 0 else -0.45
            ax.text(
                xi,
                value + offset,
                f"{value:+.2f}",
                ha="center",
                va="bottom" if value >= 0 else "top",
                fontsize=6.5,
                fontweight="bold",
            )
        ax.axhline(0, color="#333333", linewidth=0.8)
        ax.set_xticks(x, labels)
        ax.set_ylabel("Closed $-$ generated (pp)")
        ax.set_ylim(min(-2.5, lowers.min() - 1.4), uppers.max() + 4.2)
        ax.grid(axis="y", color="#ECECEC", linewidth=0.7, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title("(c) Targeted OOF recovery", loc="left", fontsize=9, fontweight="bold", pad=8)
        ax.text(
            0.02,
            0.97,
            "not HOME-only; full Task; whiskers span seeds",
            transform=ax.transAxes,
            va="top",
            fontsize=5.4,
            color="#555555",
        )
        return

    if R088_PROSPECTIVE.is_file():
        data = load(R088_PROSPECTIVE)
        keys = ["all", "home_or_recent", "not_home_or_recent"]
        labels = ["All fresh", "HOME/RECENT\ntarget", "Other actions"]
        values = np.asarray([
            np.mean([run["strata"][key]["delta_pp"] for run in data["runs"]])
            for key in keys
        ])
        lowers = np.asarray([
            min(run["strata"][key]["episode_cluster_bootstrap_95_delta_pp"][0] for run in data["runs"])
            for key in keys
        ])
        uppers = np.asarray([
            max(run["strata"][key]["episode_cluster_bootstrap_95_delta_pp"][1] for run in data["runs"])
            for key in keys
        ])
        x = np.arange(len(keys))
        colors = [COLORS["blue"], COLORS["green"], COLORS["purple"]]
        ax.bar(x, values, width=0.58, color=colors, zorder=2)
        ax.errorbar(
            x,
            values,
            yerr=np.vstack([values - lowers, uppers - values]),
            fmt="none",
            ecolor="#333333",
            elinewidth=0.9,
            capsize=2.5,
            zorder=3,
        )
        for xi, value in zip(x, values):
            ax.text(xi, value + 0.55, f"+{value:.2f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
        ax.axhline(0, color="#333333", linewidth=0.8)
        ax.set_xticks(x, labels)
        ax.set_ylabel("Closed $-$ generated (pp)")
        ax.set_ylim(0, max(uppers) + 2.8)
        ax.grid(axis="y", color="#ECECEC", linewidth=0.7, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title("(c) Gain survives action-space control", loc="left", fontsize=9, fontweight="bold", pad=8)
        ax.text(
            0.02,
            0.97,
            "fresh 935 episodes; whiskers span seed-wise 95% CIs",
            transform=ax.transAxes,
            va="top",
            fontsize=5.4,
            color="#555555",
        )
        return

    names = list(BENCHMARKS)
    applicable, other = [], []
    for cfg in BENCHMARKS.values():
        data = load(cfg["mechanism"])
        applicable.append(np.mean([r["strata"]["grammar_applicable"]["delta_pp"] for r in data["runs"]]))
        other.append(np.mean([r["strata"]["no_grammar_target"]["delta_pp"] for r in data["runs"]]))
    x = np.arange(len(names))
    width = 0.35
    ax.bar(x - width / 2, applicable, width, color=COLORS["green"], label="Grammar-applicable")
    ax.bar(x + width / 2, other, width, color=COLORS["gray"], label="No grammar target")
    ax.axhline(0, color="#333333", linewidth=0.8)
    for xi, val in zip(x - width / 2, applicable):
        ax.text(xi, val + 0.5, f"{val:+.1f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    for xi, val in zip(x + width / 2, other):
        ax.text(xi, val - 0.45 if val < 0 else val + 0.35, f"{val:+.1f}", ha="center", va="top" if val < 0 else "bottom", fontsize=6.5)
    ax.set_xticks(x, [n.replace("\n", " ") for n in names], rotation=13, ha="right")
    ax.set_ylabel("Change in success (pp)")
    ax.set_ylim(min(-3.0, min(other) - 1.5), max(applicable) + 5.0)
    ax.grid(axis="y", color="#ECECEC", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="none", fontsize=6.2, loc="upper left")
    ax.set_title("(c) Recovery is localized", loc="left", fontsize=9, fontweight="bold", pad=8)


def variant_name(method: str, budget: str) -> str:
    if method == "CEV":
        return f"threshold_value_staged_{budget}"
    return f"{method}_staged_{budget}"


def panel_frontier(ax):
    methods = {
        "CEV": ("CEV (ours)", COLORS["blue"], "-", 2.2),
        "difficulty": ("Generic difficulty", COLORS["orange"], "--", 1.4),
        "uniform_j": ("Uniform-J", COLORS["green"], "-.", 1.4),
        "random": ("Random", COLORS["gray"], ":", 1.5),
    }
    for method, (label, color, linestyle, linewidth) in methods.items():
        benchmark_curves, costs = [], []
        for cfg in BENCHMARKS.values():
            seed_curves, seed_costs = [], []
            for seed in (17, 29, 43):
                data = load(Path(str(cfg["staged_pattern"]).format(seed=seed)))
                keys = [variant_name(method, b) for b in BUDGET_KEYS]
                rates = np.array([data["variants"][k]["success_rate"] for k in keys]) * 100
                seed_curves.append(rates - rates[0])
                seed_costs.append([data["cost"][k]["drafts_per_state"] for k in keys])
            benchmark_curves.append(np.mean(seed_curves, axis=0))
            costs.append(np.mean(seed_costs, axis=0))
        y = np.mean(benchmark_curves, axis=0)
        x = np.mean(costs, axis=0)
        ax.plot(x, y, label=label, color=color, linestyle=linestyle, linewidth=linewidth, marker="o" if method == "CEV" else None, markersize=3.2)
        if method == "CEV":
            ax.annotate("75%", (x[-2], y[-2]), xytext=(-14, 7), textcoords="offset points", fontsize=6.8, color=color, fontweight="bold")
    ax.set_xlabel("Decoded drafts / state")
    ax.set_ylabel("Gain over cheap bank (pp)\n(unweighted mean)")
    ax.grid(color="#ECECEC", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=6.4, loc="lower right")
    ax.set_title("(d) Compute-matched frontier", loc="left", fontsize=9, fontweight="bold", pad=8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 7.5,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 6.7,
        "ytick.labelsize": 6.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(2, 2, figsize=(7.05, 5.15), constrained_layout=True)
    panel_method(axes[0, 0])
    panel_gains(axes[0, 1])
    panel_mechanism(axes[1, 0])
    panel_frontier(axes[1, 1])
    if R088_PROSPECTIVE.is_file() and R088_OFFICIAL_MECHANISM.is_file() and R088_STAGED_COMPLETE:
        footer = "Effectiveness: frozen fresh-episode evaluation; mechanism/frontier: official episode-disjoint OOF."
    elif R088_PROSPECTIVE.is_file() and R088_OFFICIAL_MECHANISM.is_file():
        footer = "Effectiveness: frozen fresh evaluation; mechanism: official OOF; frontier remains provisional until R088 staged OOF completes."
    elif R088_PROSPECTIVE.is_file():
        footer = "Effectiveness/mechanism updated to fresh official evaluation; frontier remains provisional until R088 OOF completes."
    else:
        footer = "Provisional development results; GUI-Odyssey will be replaced by the frozen official R088 evaluation."
    fig.text(0.5, -0.012, footer, ha="center", fontsize=6.4, color="#555555")
    for suffix in ("pdf", "png"):
        out = args.output_dir / f"main_result_story.{suffix}"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(out)
    plt.close(fig)


if __name__ == "__main__":
    main()
