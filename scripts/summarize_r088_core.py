#!/usr/bin/env python3
"""Summarize R088 prospective, OOF mechanism, and staged-compute evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


SEEDS = (17, 29, 43)


def load(path: Path) -> dict:
    with path.open() as handle:
        return json.load(handle)


def values(rows, key):
    return np.asarray([row[key] for row in rows], dtype=np.float64)


def stats(items) -> dict:
    array = np.asarray(items, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "sample_std": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        "values": array.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    args = parser.parse_args()

    prospective = load(args.run_root / "prospective/closure_vs_generated_fresh935.json")
    generated = load(args.run_root / "prospective/generated_fresh935.json")
    closed = load(args.run_root / "prospective/closed_fresh935.json")
    oof = load(args.run_root / "closure_vs_generated.json")
    staged = {
        seed: load(args.run_root / f"staged_oof/seed{seed}.json") for seed in SEEDS
    }

    prospective_strata = {}
    for stratum in ("all", "home_or_recent", "not_home_or_recent"):
        rows = [run["strata"][stratum] for run in prospective["runs"]]
        prospective_strata[stratum] = {
            "states": rows[0]["states"],
            "generated_success_rate_pct": stats(
                [row["generated_success_rate"] * 100 for row in rows]
            ),
            "closed_success_rate_pct": stats(
                [row["closed_success_rate"] * 100 for row in rows]
            ),
            "delta_pp": stats([row["delta_pp"] for row in rows]),
            "cluster_intervals_95_pp": [
                row["episode_cluster_bootstrap_95_delta_pp"] for row in rows
            ],
            "all_seed_intervals_positive": all(
                row["episode_cluster_bootstrap_95_delta_pp"][0] > 0 for row in rows
            ),
        }

    oof_strata = {}
    for stratum in (
        "all",
        "home_or_recent",
        "not_home_or_recent",
        "grammar_applicable",
        "no_grammar_target",
    ):
        rows = [run["strata"][stratum] for run in oof["runs"]]
        oof_strata[stratum] = {
            "states": rows[0]["states"],
            "generated_success_rate_pct": stats(
                [row["baseline_success_rate"] * 100 for row in rows]
            ),
            "closed_success_rate_pct": stats(
                [row["closed_success_rate"] * 100 for row in rows]
            ),
            "delta_pp": stats([row["delta_pp"] for row in rows]),
        }

    variants = {
        "cheap": "threshold_value_staged_0",
        "cev_75": "threshold_value_staged_0p75",
        "full": "threshold_value_staged_1",
        "random_75": "random_staged_0p75",
        "difficulty_75": "difficulty_staged_0p75",
        "uniform_j_75": "uniform_j_staged_0p75",
        "margin_75": "top_margin_staged_0p75",
    }
    compute = {}
    for label, variant in variants.items():
        rates = [staged[seed]["variants"][variant]["success_rate"] * 100 for seed in SEEDS]
        costs = [staged[seed]["cost"][variant]["drafts_per_state"] for seed in SEEDS]
        compute[label] = {
            "success_rate_pct": stats(rates),
            "drafts_per_state": stats(costs),
        }

    all_fresh = prospective_strata["all"]
    non_terminal = prospective_strata["not_home_or_recent"]
    if not all_fresh["all_seed_intervals_positive"]:
        classification = "headline_claim_failed"
    elif non_terminal["delta_pp"]["mean"] <= 0:
        classification = "home_recent_action_space_repair_only"
    elif non_terminal["all_seed_intervals_positive"]:
        classification = "general_closure_gate_passed"
    else:
        classification = "closure_positive_but_non_home_recent_uncertain"

    cev_rate = compute["cev_75"]["success_rate_pct"]["mean"]
    matched_baselines = {
        key: compute[key]["success_rate_pct"]["mean"]
        for key in ("random_75", "difficulty_75", "uniform_j_75", "margin_75")
    }
    best_baseline_name = max(matched_baselines, key=matched_baselines.get)
    best_baseline_rate = matched_baselines[best_baseline_name]
    budget_suffixes = ("0p1", "0p25", "0p5", "0p75", "1")
    tested_budget_gaps = {}
    for suffix in budget_suffixes:
        cev = np.mean(
            [
                staged[seed]["variants"][f"threshold_value_staged_{suffix}"]["success_rate"]
                * 100
                for seed in SEEDS
            ]
        )
        competitors = {}
        for method in ("random", "difficulty", "uniform_j", "top_margin"):
            competitors[method] = float(
                np.mean(
                    [
                        staged[seed]["variants"][f"{method}_staged_{suffix}"]["success_rate"]
                        * 100
                        for seed in SEEDS
                    ]
                )
            )
        best_name = max(competitors, key=competitors.get)
        tested_budget_gaps[suffix] = {
            "cev_success_rate_pct": float(cev),
            "best_baseline": best_name,
            "best_baseline_success_rate_pct": competitors[best_name],
            "cev_minus_best_baseline_pp": float(cev - competitors[best_name]),
        }
    compute_conclusion = {
        "cev_75_success_rate_pct": cev_rate,
        "best_matched_baseline": best_baseline_name,
        "best_matched_baseline_success_rate_pct": best_baseline_rate,
        "cev_minus_best_baseline_pp": cev_rate - best_baseline_rate,
        "tested_budget_gaps": tested_budget_gaps,
        "dominates_all_tested_allocations": all(
            row["cev_minus_best_baseline_pp"] >= 0
            for row in tested_budget_gaps.values()
        ),
        # Finite offline comparisons cannot support a universal allocation claim.
        "universal_dominance_supported": False,
    }

    payload = {
        "schema_version": "vera-r088-core-summary-v1",
        "states": prospective["states"],
        "episodes": prospective["episodes"],
        "prospective": prospective_strata,
        "prospective_generated_mean_success_pct": generated["mean"]["success_rate"] * 100,
        "prospective_closed_mean_success_pct": closed["mean"]["success_rate"] * 100,
        "oof": oof_strata,
        "compute": compute,
        "claim_classification": classification,
        "compute_conclusion": compute_conclusion,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2) + "\n")

    md = [
        "# R088 official GUI-Odyssey Task core summary",
        "",
        f"Claim classification: **{classification}**",
        "",
        "## Frozen fresh-episode effectiveness",
        "",
        "| Stratum | States | Generated (%) | Closed (%) | Delta (pp) | All seed CIs > 0 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in ("all", "home_or_recent", "not_home_or_recent"):
        row = prospective_strata[name]
        md.append(
            f"| {name} | {row['states']:,} | {row['generated_success_rate_pct']['mean']:.2f} | "
            f"{row['closed_success_rate_pct']['mean']:.2f} | {row['delta_pp']['mean']:+.2f} | "
            f"{row['all_seed_intervals_positive']} |"
        )
    md += [
        "",
        "## Official OOF mechanism",
        "",
        "| Stratum | States | Generated (%) | Closed (%) | Delta (pp) |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in oof_strata:
        row = oof_strata[name]
        md.append(
            f"| {name} | {row['states']:,} | {row['generated_success_rate_pct']['mean']:.2f} | "
            f"{row['closed_success_rate_pct']['mean']:.2f} | {row['delta_pp']['mean']:+.2f} |"
        )
    md += [
        "",
        "## 75% compute operating point",
        "",
        "| Allocation | Success (%) | Drafts / state |",
        "|---|---:|---:|",
    ]
    for name in variants:
        row = compute[name]
        md.append(
            f"| {name} | {row['success_rate_pct']['mean']:.2f} | {row['drafts_per_state']['mean']:.2f} |"
        )
    md += [
        "",
        f"CEV@75 minus best matched baseline ({best_baseline_name}): "
        f"{compute_conclusion['cev_minus_best_baseline_pp']:+.2f} pp.",
        f"CEV dominates the best matched allocation at every tested budget: "
        f"{compute_conclusion['dominates_all_tested_allocations']}.",
        "",
        "No universal allocation dominance claim is made; the full tested frontier remains visible.",
        "This file reports raw artifact-derived values before reviewer interpretation.",
    ]
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text("\n".join(md) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
