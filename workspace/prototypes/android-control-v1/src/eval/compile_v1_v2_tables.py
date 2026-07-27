"""
Compile v1 vs v2 comparison tables and metrics.

Pulls per-run metrics from:
  outputs/eval/{noadapt,adapt_phase2}_qwen3vl{,_v2}/{hl,ll}_{soft,oracle}/
    summary.json (ac_eval subsplit SR; look for per-tag subdirs)
    trajectory_sr.json
    conditional.json

Outputs a markdown file with:
  - Full comparison table (v1 vs v2 × NoAdapt vs Adapt × HL/LL × soft/oracle)
  - Routing accuracy summary
  - Conditional delta comparison
"""

import json
from pathlib import Path

ROOT = Path("/gfs/space/private/xb/gui-agent/workspace/prototypes/android-control-v1")
EVAL = ROOT / "outputs" / "eval"


def read_summary(tag_dir):
    p = tag_dir / "summary.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    # run_eval.py wraps numbers under metrics_pct
    return d.get("metrics_pct", d)


def read_traj(sr_path):
    if not sr_path.exists():
        return None
    d = json.loads(sr_path.read_text())
    return {
        "overall_pct": d.get("trajectory_SR_overall_pct", 0.0),
        "per_subsplit": {k: v.get("trajectory_SR_pct", 0.0)
                         for k, v in d.get("per_subsplit", {}).items()},
    }


def read_cond(cond_path):
    if not cond_path.exists():
        return None
    d = json.loads(cond_path.read_text())
    return {
        "routing_acc_pct":   d.get("routing_accuracy_pct", 0.0),
        "emit_rate_pct":     d.get("emit_rate_pct", 0.0),
        "conditional_delta": d.get("conditional_delta_pct", 0.0),
        "ground_route_ok":   d.get("grounding_route_correct_pct", 0.0),
        "ground_route_wr":   d.get("grounding_route_wrong_pct", 0.0),
        "full_counts":       d.get("counts", {}),
        "confusion":         d.get("confusion_matrix", {}),
    }


RUNS = {
    # label: (model_eval_dir, tag_prefix)
    "v1 NoAdapt":        ("noadapt_qwen3vl",         "noadapt_qwen3vl"),
    "v1 Adapt":          ("adapt_phase2_qwen3vl",    "adapt_qwen3vl"),
    "v1 Full SFT":       ("full_sft_qwen3vl",        "full_sft_qwen3vl"),
    "v1 Base":           ("base_qwen3vl",            "base_qwen3vl"),
    "v1 LoRA-only":      ("lora_only_qwen3vl",       "lora_only_qwen3vl"),
    "v2 NoAdapt":        ("noadapt_qwen3vl_v2",      "noadapt_qwen3vl_v2"),
    "v2 Adapt":          ("adapt_phase2_qwen3vl_v2", "adapt_qwen3vl_v2"),
}

MODES = [
    ("HL", "soft",   "hl_soft"),
    ("HL", "oracle", "hl_oracle"),
    ("LL", "soft",   "ll_soft"),
    ("LL", "oracle", "ll_oracle"),
]


def collect(label, eval_dir, tag_prefix):
    out = {}
    for level, mode, subdir in MODES:
        base = EVAL / eval_dir
        tag_dir = base / f"{tag_prefix}_{level.lower()}_{mode}"
        summary = read_summary(tag_dir)
        traj_path = base / subdir / "trajectory_sr.json"
        cond_path = base / subdir / "conditional.json"
        row = {
            "summary": summary,
            "traj":    read_traj(traj_path),
            "cond":    read_cond(cond_path),
        }
        out[(level, mode)] = row
    return out


def fmt(v, pre="", suf=""):
    if v is None:
        return "—"
    return f"{pre}{v:.2f}{suf}"


def main():
    collected = {label: collect(label, *p) for label, p in RUNS.items()}

    out = []
    P = out.append

    P("# v1 vs v2 Layout: Full Comparison (Qwen3-VL-4B)\n")

    P("## 1. Step-level SR / Type SR / Trajectory SR\n")
    P("`HL-SR` = Full-LL step SR; `HL-Type` = Type-LL; `Traj-X` = episode-level trajectory SR.\n")
    header = (
        "| Method | HL-SR | HL-Type | HL-SR(oracle) | LL-SR | LL-Type | LL-SR(oracle) | "
        "Traj-HL | Traj-LL |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    P(header)
    P(sep)

    def sr_from(summary):
        return summary.get("Full-LL") if summary else None
    def type_from(summary):
        return summary.get("Type-LL") if summary else None
    def traj_ov(traj):
        return traj["overall_pct"] if traj else None

    for label in RUNS.keys():
        rows = collected[label]
        hl_sr_soft    = sr_from(rows[("HL","soft")]["summary"])
        hl_type_soft  = type_from(rows[("HL","soft")]["summary"])
        hl_sr_or      = sr_from(rows[("HL","oracle")]["summary"])
        ll_sr_soft    = sr_from(rows[("LL","soft")]["summary"])
        ll_type_soft  = type_from(rows[("LL","soft")]["summary"])
        ll_sr_or      = sr_from(rows[("LL","oracle")]["summary"])
        traj_hl       = traj_ov(rows[("HL","soft")]["traj"])
        traj_ll       = traj_ov(rows[("LL","soft")]["traj"])
        P(f"| {label} | {fmt(hl_sr_soft)} | {fmt(hl_type_soft)} | {fmt(hl_sr_or)} | "
          f"{fmt(ll_sr_soft)} | {fmt(ll_type_soft)} | {fmt(ll_sr_or)} | "
          f"{fmt(traj_hl,suf='%')} | {fmt(traj_ll,suf='%')} |")
    P("")

    P("## 2. Routing accuracy (soft-mode, TokMem runs only)\n")
    P("| Run | Mode | emit_rate | routing_acc | cond_delta | ground|route✓ | ground|route✗ |")
    P("|---|---|---:|---:|---:|---:|---:|")
    for label in ["v1 NoAdapt","v1 Adapt","v2 NoAdapt","v2 Adapt"]:
        for level in ["HL","LL"]:
            cond = collected[label][(level,"soft")]["cond"]
            if cond is None: continue
            P(f"| {label} | {level} | {cond['emit_rate_pct']:.2f}% | "
              f"{cond['routing_acc_pct']:.2f}% | "
              f"{cond['conditional_delta']:+.2f}pp | "
              f"{cond['ground_route_ok']:.2f}% | "
              f"{cond['ground_route_wr']:.2f}% |")
    P("")

    P("## 3. v1 → v2 deltas (Adapt and NoAdapt only)\n")
    P("| Method | Level | v1 SR | v2 SR | Δ SR | v1 routing_acc | v2 routing_acc | Δ routing |")
    P("|---|---|---:|---:|---:|---:|---:|---:|")
    for method in ["NoAdapt","Adapt"]:
        for level in ["HL","LL"]:
            v1 = collected[f"v1 {method}"][(level,"soft")]
            v2 = collected[f"v2 {method}"][(level,"soft")]
            v1_sr = sr_from(v1["summary"]) or 0
            v2_sr = sr_from(v2["summary"]) or 0
            v1_ra = v1["cond"]["routing_acc_pct"] if v1["cond"] else 0
            v2_ra = v2["cond"]["routing_acc_pct"] if v2["cond"] else 0
            P(f"| {method} | {level} | {v1_sr:.2f} | {v2_sr:.2f} | "
              f"{v2_sr-v1_sr:+.2f} | "
              f"{v1_ra:.2f}% | {v2_ra:.2f}% | "
              f"{v2_ra-v1_ra:+.2f}pp |")
    P("")

    P("## 4. Subsplit breakdown (Full-LL step SR)\n")
    SPLITS = ["IDD-LL","app_unseen-LL","task_unseen-LL","category_unseen-LL"]
    P("| Method | Level | Mode | Full-LL | " + " | ".join(SPLITS) + " |")
    P("|---|---|---|---:|" + "|".join(["---:"]*len(SPLITS)) + "|")
    for label in ["v1 NoAdapt","v1 Adapt","v2 NoAdapt","v2 Adapt","v1 LoRA-only"]:
        for level,mode,_ in MODES:
            s = collected[label][(level,mode)]["summary"]
            if s is None: continue
            row = f"| {label} | {level} | {mode} | {s.get('Full-LL',0):.2f}"
            for sp in SPLITS:
                row += f" | {s.get(sp,0):.2f}"
            row += " |"
            P(row)
    P("")

    md_path = EVAL / "v1_v2_comparison.md"
    md_path.write_text("\n".join(out))
    print(f"Wrote {md_path}")
    print()
    print("\n".join(out))


if __name__ == "__main__":
    main()
