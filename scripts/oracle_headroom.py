#!/usr/bin/env python3
"""Analyze a CUMA intervention cache before controller training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cuma.cache import read_cache
from cuma.oracle import analyze_oracle_headroom, materialize_outcome_matrix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--minimum-source-index", type=int)
    parser.add_argument("--maximum-source-index", type=int)
    return parser.parse_args()


def markdown_report(report: dict) -> str:
    lines = [
        "# Oracle Headroom Report",
        "",
        f"- States: {report['num_states']}",
        f"- Sources: `{report['sources']}`",
        f"- Best fixed: `{report['best_fixed_source']}` = {report['best_fixed_success']:.4f}",
        f"- Oracle success: {report['oracle_success']:.4f}",
        f"- Oracle headroom: {report['oracle_headroom']:.4f}",
        "",
        "## Fixed-source success",
        "",
        "| Source | Success | Unique-win rate | Top/tied rate |",
        "|---|---:|---:|---:|",
    ]
    for source in report["sources"]:
        lines.append(
            f"| {source} | {report['fixed_success'][source]:.4f} | "
            f"{report['unique_win_rate'][source]:.4f} | "
            f"{report['top_or_tied_rate'][source]:.4f} |"
        )
    lines.extend(["", "## Negative transfer vs null", ""])
    for source, values in report["negative_transfer_vs_null"].items():
        lines.append(f"- {source}: {values['count']} / {report['num_states']} = {values['rate']:.4f}")
    lines.extend(["", "## Leave-one-source-out oracle contribution", ""])
    for source, values in report["incremental_oracle_contribution"].items():
        lines.append(
            f"- {source}: {values['count']} added successes / {report['num_states']} "
            f"= {values['rate']:.4f}; oracle without source "
            f"= {values['oracle_without_source']:.4f}"
        )
    if report.get("joint_synergy") is not None:
        values = report["joint_synergy"]
        lines.extend(["", f"Joint synergy: {values['count']} / {report['num_states']} = {values['rate']:.4f}"])
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    rows = list(read_cache(args.cache, require_full=not args.allow_partial))
    rows = [
        row
        for row in rows
        if (
            args.minimum_source_index is None
            or int(row.get("metadata", {}).get("index", -1)) >= args.minimum_source_index
        )
        and (
            args.maximum_source_index is None
            or int(row.get("metadata", {}).get("index", -1)) <= args.maximum_source_index
        )
    ]
    if not rows:
        raise ValueError("source-index filter selected no cache rows")
    _, outcomes, sources, _ = materialize_outcome_matrix(
        rows, allow_partial=args.allow_partial
    )
    report = analyze_oracle_headroom(
        outcomes,
        sources,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )
    report["source_index_filter"] = {
        "minimum": args.minimum_source_index,
        "maximum": args.maximum_source_index,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.output.with_suffix(".md").write_text(markdown_report(report), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
