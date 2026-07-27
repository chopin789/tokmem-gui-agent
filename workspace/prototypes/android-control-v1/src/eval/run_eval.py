"""
Phase B evaluation wrapper — invoke official ac_eval.py unmodified.

The official script:
  * loads its prediction file (arg-overridable)
  * loads eval_json_files/android_control_test_data.jsonl and
    android_control_test_subsplits.json (relative to cwd)
  * writes android_control_eval.xlsx (must exist) and a .log file

This wrapper:
  1. Ensures the xlsx scaffold exists.
  2. Runs ac_eval.py as a subprocess with cwd = evaluation/ so its relative
     paths resolve.
  3. Parses the resulting log for headline metrics.
  4. Prints and (optionally) saves a JSON summary.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

EVAL_ROOT = Path(
    "/gfs/space/private/xb/gui-agent/OS-Genesis/evaluation"
)
AC_EVAL_SCRIPT = EVAL_ROOT / "android_control" / "ac_eval.py"
XLSX_PATH = EVAL_ROOT / "android_control_eval.xlsx"


METRIC_LINE_RE = re.compile(
    r"(Full-LL|Type-LL|IDD-LL|app_unseen-LL|task_unseen-LL|category_unseen-LL):\s*"
    r"([\d.]+)"
)


def ensure_xlsx():
    if XLSX_PATH.exists():
        return
    # Bootstrap an empty workbook with 3 header columns.
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.cell(row=1, column=1, value="model")
    ws.cell(row=1, column=2, value="SR")
    ws.cell(row=1, column=3, value="Type")
    wb.save(str(XLSX_PATH))
    print(f"Created empty xlsx: {XLSX_PATH}")


def run_ac_eval(pred_path: Path, output_dir: Path):
    ensure_xlsx()
    output_dir.mkdir(parents=True, exist_ok=True)
    # ac_eval.py expects output_path to end with "/" (it concatenates filenames).
    out_arg = str(output_dir) + "/"

    cmd = [
        sys.executable,
        str(AC_EVAL_SCRIPT),
        "--prediction_file_path", str(pred_path),
        "--output_path", out_arg,
    ]
    print(f"Running: {' '.join(cmd)}")
    print(f"  cwd: {EVAL_ROOT}")
    proc = subprocess.run(cmd, cwd=str(EVAL_ROOT),
                          capture_output=True, text=True)
    stdout = proc.stdout
    stderr = proc.stderr
    if proc.returncode != 0:
        print(f"[FAIL] ac_eval.py exited {proc.returncode}")
        print("STDOUT:\n" + stdout)
        print("STDERR:\n" + stderr)
        raise SystemExit(proc.returncode)
    # The official script logs via StreamHandler -> stderr.
    return stdout, stderr


def parse_metrics(log_text):
    out = {}
    for m in METRIC_LINE_RE.finditer(log_text):
        name, val = m.group(1), float(m.group(2))
        out[name] = val * 100       # ac_eval reports fractions; convert to %
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pred", required=True,
                   help="stripped predictions.jsonl produced by strip_mem_token.py")
    p.add_argument("--tag", required=True,
                   help="identifier used in output filenames, e.g. 'base_hl_soft'")
    p.add_argument("--out-dir", required=True,
                   help="directory to place ac_eval log + summary")
    args = p.parse_args()

    pred_path = Path(args.pred).resolve()
    out_dir = Path(args.out_dir) / args.tag

    stdout, stderr = run_ac_eval(pred_path, out_dir)
    combined = stdout + "\n" + stderr
    metrics = parse_metrics(combined)

    summary = {
        "tag": args.tag,
        "pred_file": str(pred_path),
        "metrics_pct": metrics,
    }
    summary_path = out_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n==== AC Eval summary ====")
    print(f"tag:  {args.tag}")
    print(f"pred: {pred_path}")
    for k in ("Full-LL", "Type-LL", "IDD-LL", "app_unseen-LL",
              "task_unseen-LL", "category_unseen-LL"):
        if k in metrics:
            print(f"  {k:<28} {metrics[k]:5.2f}")
    print(f"summary JSON: {summary_path}")


if __name__ == "__main__":
    main()
