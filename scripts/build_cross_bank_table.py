#!/usr/bin/env python3
"""Render the frozen-verifier/candidate-bank 2x2 control as LaTeX."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def rate(cell: dict) -> str:
    mean = 100.0 * float(cell["mean_success_rate"])
    std = 100.0 * float(cell["sample_std_success_rate"])
    return f"{mean:.2f} $\\pm$ {std:.2f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    report = json.loads(args.result.read_text())
    cells = report["cells"]
    generated_generated = cells["generated_train__generated_test"]
    generated_closed = cells["generated_train__closed_test"]
    closed_generated = cells["closed_train__generated_test"]
    closed_closed = cells["closed_train__closed_test"]
    latex = rf"""\begin{{table}}[t]
    \centering
    \small
    \caption{{Fresh GUIOdyssey 2$\times$2 control crossing the verifier's
    development bank with the candidates exposed at evaluation. Values are
    next-action success (\%) over the held-out 935 episodes, mean $\pm$ sample
    standard deviation across seeds. This table is the deterministic
    truncation/zero-padding feature-schema control; the stricter common-schema
    identity-masked replication is reported in Appendix~\ref{{app:additional-results}}.
    No target fitting is performed.}}
    \label{{tab:cross-bank-control}}
    \begin{{tabular}}{{lcc}}
        \toprule
        Verifier training bank & Generated test bank & Closed test bank \\
        \midrule
        Generated & {rate(generated_generated)} & {rate(generated_closed)} \\
        Closed & {rate(closed_generated)} & \textbf{{{rate(closed_closed)}}} \\
        \bottomrule
    \end{{tabular}}
\end{{table}}
"""
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(latex)
    print(args.output)


if __name__ == "__main__":
    main()
