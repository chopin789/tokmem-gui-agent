#!/usr/bin/env python3
"""Analyze matched controller OOF decisions with episode-cluster bootstrap."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


METRICS = (
    "success",
    "negative_transfer",
    "exact_negative_transfer",
    "oracle_regret",
    "beneficial_recovery",
    "coverage",
)


def parse_named(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("expected LABEL=REPORT.json")
    label, path = value.split("=", 1)
    if not label or not path:
        raise argparse.ArgumentTypeError("expected LABEL=REPORT.json")
    return label, Path(path)


def parse_subset(value: str) -> tuple[str, int, int]:
    try:
        label, minimum, maximum = value.split(":", 2)
        return label, int(minimum), int(maximum)
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected LABEL:MIN:MAX (inclusive)") from error


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_system(report_path: Path, ordered_indices: list[int]) -> dict:
    report = json.loads(report_path.read_text())
    variant = report["variant"]
    seeds = [int(item["seed"]) for item in report["seeds"]]
    per_seed: dict[str, list[torch.Tensor]] = {metric: [] for metric in METRICS}
    selection_rows = []
    for seed in seeds:
        rows = read_jsonl(report_path.parent / f"{variant}_seed{seed}_oof.jsonl")
        by_index = {int(row["source_index"]): row for row in rows}
        if sorted(by_index) != ordered_indices:
            raise ValueError(f"{variant} seed {seed} does not match descriptor indices")
        aligned = [by_index[index] for index in ordered_indices]
        values = {
            "success": [float(row["success"]) for row in aligned],
            "negative_transfer": [float(row["negative_transfer"]) for row in aligned],
            "exact_negative_transfer": [float(row["exact_negative_transfer"]) for row in aligned],
            "oracle_regret": [float(row["oracle_regret"]) for row in aligned],
            "beneficial_recovery": [float(row["beneficial_recovery"]) for row in aligned],
            "coverage": [float(int(row["selected"]) != 0) for row in aligned],
        }
        for metric, metric_values in values.items():
            per_seed[metric].append(torch.tensor(metric_values, dtype=torch.float32))
        selection_rows.append(torch.tensor([int(row["selected"]) for row in aligned]))
    return {
        "variant": variant,
        "schema_version": report.get("schema_version"),
        "seeds": seeds,
        "metrics": {metric: torch.stack(values) for metric, values in per_seed.items()},
        "selected": torch.stack(selection_rows),
        "report": str(report_path.resolve()),
    }


def cluster_interval(
    values: torch.Tensor,
    episodes: list[str],
    mask: torch.Tensor,
    *,
    samples: int,
    seed: int,
) -> list[float]:
    selected_episodes = sorted({episode for episode, keep in zip(episodes, mask) if bool(keep)})
    sums = []
    counts = []
    for episode in selected_episodes:
        episode_mask = torch.tensor(
            [bool(keep) and item == episode for item, keep in zip(episodes, mask)]
        )
        sums.append(values[episode_mask].sum())
        counts.append(episode_mask.sum())
    cluster_sums = torch.stack(sums).float()
    cluster_counts = torch.stack(counts).float()
    generator = torch.Generator().manual_seed(seed)
    draws = torch.randint(
        len(selected_episodes), (samples, len(selected_episodes)), generator=generator
    )
    estimates = cluster_sums[draws].sum(1) / cluster_counts[draws].sum(1)
    return [
        float(value)
        for value in torch.quantile(estimates, torch.tensor([0.025, 0.975]))
    ]


def summarize_system(system: dict, mask: torch.Tensor) -> dict:
    result = {}
    for metric in METRICS:
        per_seed_rate = system["metrics"][metric][:, mask].mean(1)
        result[metric] = {
            "mean": float(per_seed_rate.mean()),
            "seed_std": float(per_seed_rate.std(unbiased=len(per_seed_rate) > 1)),
        }
    selected = system["selected"][:, mask]
    result["selection_counts_mean"] = (
        torch.stack(
            [torch.bincount(row, minlength=4).float() for row in selected]
        ).mean(0).tolist()
    )
    return result


def markdown(report: dict) -> str:
    lines = [
        "# Controller OOF Analysis",
        "",
        f"Episode-cluster bootstrap samples: {report['bootstrap_samples']}",
    ]
    for subset, payload in report["subsets"].items():
        lines.extend(
            [
                "",
                f"## {subset} ({payload['states']} states, {payload['episodes']} episodes)",
                "",
                "| System | Success | Delta vs fixed P (95% CI) | Harmful | Exact negative | Coverage |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for label, metrics in payload["systems"].items():
            delta = metrics["success_delta_vs_fixed_p"]
            ci = metrics["success_delta_vs_fixed_p_ci95"]
            lines.append(
                f"| {label} | {100*metrics['success']['mean']:.2f} ± "
                f"{100*metrics['success']['seed_std']:.2f}% | {100*delta:+.2f} pp "
                f"[{100*ci[0]:+.2f}, {100*ci[1]:+.2f}] | "
                f"{100*metrics['negative_transfer']['mean']:.2f}% | "
                f"{100*metrics['exact_negative_transfer']['mean']:.2f}% | "
                f"{100*metrics['coverage']['mean']:.2f}% |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--descriptors", type=Path, required=True)
    parser.add_argument("--system", action="append", type=parse_named, required=True)
    parser.add_argument(
        "--primary",
        help="system label used for matched pairwise contrasts (defaults to first --system)",
    )
    parser.add_argument("--subset", action="append", type=parse_subset, default=[])
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20260815)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    artifact = torch.load(args.descriptors, map_location="cpu", weights_only=False)
    source_indices = [int(value) for value in artifact["source_indices"].tolist()]
    if source_indices != sorted(source_indices) or len(set(source_indices)) != len(source_indices):
        raise ValueError("descriptor source indices must be unique and sorted")
    episodes = [str(value) for value in artifact["episode_ids"]]
    outcomes = artifact["outcomes"].float()
    preferences = artifact["preferences"]
    null_success = outcomes[:, 0, 0]
    p_success = outcomes[:, 1, 0]
    oracle_success = outcomes[:, :, 0].amax(dim=1)
    fixed_metrics = {
        "success": p_success,
        "negative_transfer": preferences[:, 1, 0].eq(-1).float(),
        "exact_negative_transfer": (null_success.gt(0) & p_success.eq(0)).float(),
        "oracle_regret": oracle_success - p_success,
        "beneficial_recovery": (null_success.eq(0) & p_success.gt(0)).float(),
        "coverage": torch.ones_like(p_success),
    }
    systems = {label: load_system(path, source_indices) for label, path in args.system}
    primary_label = args.primary or args.system[0][0]
    if primary_label not in systems:
        raise ValueError("--primary must match a --system label")
    subset_specs = [("all", min(source_indices), max(source_indices)), *args.subset]
    output_subsets = {}
    index_tensor = torch.tensor(source_indices)
    for subset_number, (subset_label, minimum, maximum) in enumerate(subset_specs):
        mask = (index_tensor >= minimum) & (index_tensor <= maximum)
        if not mask.any():
            raise ValueError(f"subset {subset_label!r} is empty")
        fixed_summary = {
            metric: {"mean": float(values[mask].mean()), "seed_std": 0.0}
            for metric, values in fixed_metrics.items()
        }
        fixed_summary["selection_counts_mean"] = [0.0, float(mask.sum()), 0.0, 0.0]
        fixed_summary["success_delta_vs_fixed_p"] = 0.0
        fixed_summary["success_delta_vs_fixed_p_ci95"] = [0.0, 0.0]
        fixed_summary["negative_transfer_delta_vs_fixed_p"] = 0.0
        fixed_summary["negative_transfer_delta_vs_fixed_p_ci95"] = [0.0, 0.0]
        fixed_summary["exact_negative_transfer_delta_vs_fixed_p"] = 0.0
        fixed_summary["exact_negative_transfer_delta_vs_fixed_p_ci95"] = [0.0, 0.0]
        subset_systems = {"fixed_P": fixed_summary}
        for system_number, (label, system) in enumerate(systems.items()):
            summary = summarize_system(system, mask)
            state_success = system["metrics"]["success"].mean(0)
            difference = state_success - p_success
            summary["success_delta_vs_fixed_p"] = float(difference[mask].mean())
            summary["success_delta_vs_fixed_p_ci95"] = cluster_interval(
                difference,
                episodes,
                mask,
                samples=args.bootstrap_samples,
                seed=args.seed + 1000 * subset_number + system_number,
            )
            for offset, metric in enumerate(
                ("negative_transfer", "exact_negative_transfer"), start=1
            ):
                metric_difference = system["metrics"][metric].mean(0) - fixed_metrics[metric]
                summary[f"{metric}_delta_vs_fixed_p"] = float(
                    metric_difference[mask].mean()
                )
                summary[f"{metric}_delta_vs_fixed_p_ci95"] = cluster_interval(
                    metric_difference,
                    episodes,
                    mask,
                    samples=args.bootstrap_samples,
                    seed=(
                        args.seed
                        + 1000 * subset_number
                        + 100 * offset
                        + system_number
                    ),
                )
            summary["variant"] = system["variant"]
            summary["seeds"] = system["seeds"]
            subset_systems[label] = summary
        primary_contrasts = {}
        primary = systems[primary_label]
        for contrast_number, (other_label, other) in enumerate(systems.items()):
            if other_label == primary_label:
                continue
            contrast = {}
            for metric_number, metric in enumerate(
                ("success", "negative_transfer", "exact_negative_transfer")
            ):
                difference = primary["metrics"][metric].mean(0) - other["metrics"][metric].mean(0)
                contrast[f"{metric}_delta"] = float(difference[mask].mean())
                contrast[f"{metric}_delta_ci95"] = cluster_interval(
                    difference,
                    episodes,
                    mask,
                    samples=args.bootstrap_samples,
                    seed=(
                        args.seed
                        + 10000
                        + 1000 * subset_number
                        + 100 * metric_number
                        + contrast_number
                    ),
                )
            primary_contrasts[other_label] = contrast
        output_subsets[subset_label] = {
            "source_index_range": [minimum, maximum],
            "states": int(mask.sum()),
            "episodes": len({episode for episode, keep in zip(episodes, mask) if bool(keep)}),
            "systems": subset_systems,
            "primary": primary_label,
            "primary_contrasts": primary_contrasts,
        }

    report = {
        "schema_version": "cuma-controller-analysis-v1",
        "descriptors": str(args.descriptors.resolve()),
        "bootstrap_unit": "episode cluster; seed-averaged paired state outcomes",
        "bootstrap_samples": args.bootstrap_samples,
        "seed": args.seed,
        "primary": primary_label,
        "subsets": output_subsets,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    args.output.with_suffix(".md").write_text(markdown(report))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
