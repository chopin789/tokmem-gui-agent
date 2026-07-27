#!/usr/bin/env python3
"""
Re-aggregate M5 results from saved per_state outputs, applying the corrected
no-heuristic-success rule. This shows how much of the prior 98.8% Rec@8 was an
artifact of granting success on no-oracle states.

Reads:  outputs/m5_e2e_mind2web/e2e_results.json
Writes: outputs/m5_e2e_mind2web/e2e_results_strict.json
"""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
src = ROOT / "outputs/m5_e2e_mind2web/e2e_results.json"
dst = ROOT / "outputs/m5_e2e_mind2web/e2e_results_strict.json"

with open(src) as f:
    data = json.load(f)

per_state = data["per_state"]

# We need the original oracle availability to apply the strict rule.
# Load test states and check which had oracle trajectories.
test_path = ROOT / "data/mined_states/mind2web_test_with_demos.jsonl"
oracle_avail = {}
with open(test_path) as f:
    for line in f:
        d = json.loads(line)
        sid = d["state_id"]
        trajs = [t for t in d.get("oracle_recovery_trajectories", []) if t.get("success", False)]
        oracle_avail[sid] = len(trajs) > 0

# Strict rule:
# - routed_to == abstain  -> success=0
# - routed_to == base_continuation -> success requires base_continuation_success_rate > 0.5
#   AND it's a state for which we trust that proxy (only nominal). On non-nominal
#   states routed to base, we cannot trust the proxy heuristic, so set success=0.
# - routed_to == repair_sft -> success requires oracle_avail AND match >= 0.5

# Build a state_id -> gt_label map
state_gt = {r["state_id"]: r["gt_label"] for r in per_state}

strict_results = []
for r in per_state:
    sid = r["state_id"]
    gt = r["gt_label"]
    routed = r["routed_to"]
    budget = r["budget"]
    new_r = dict(r)

    if routed == "abstain":
        new_r["success_strict"] = False
        new_r["progress_strict"] = 0.0
    elif routed == "base_continuation":
        # Only credit if state is actually nominal in ground truth.
        if gt == "nominal":
            new_r["success_strict"] = bool(r["success"])
            new_r["progress_strict"] = float(r["progress_retained"]) if r["success"] else 0.0
        else:
            new_r["success_strict"] = False
            new_r["progress_strict"] = 0.0
    elif routed == "repair_sft":
        # Require oracle availability to credit success.
        if oracle_avail.get(sid, False):
            new_r["success_strict"] = bool(r["success"])
            new_r["progress_strict"] = float(r["progress_retained"])
        else:
            new_r["success_strict"] = False
            new_r["progress_strict"] = 0.0
    else:
        new_r["success_strict"] = False
        new_r["progress_strict"] = 0.0

    strict_results.append(new_r)

# Aggregate.
summary = {}
for budget in sorted({r["budget"] for r in strict_results}):
    br = [r for r in strict_results if r["budget"] == budget]
    n = len(br)
    summary[f"Recovery@{budget}_strict"] = round(sum(1 for r in br if r["success_strict"]) / n * 100, 1)
    summary[f"Progress@{budget}_strict"] = round(sum(r["progress_strict"] for r in br) / n, 3)

    # Repairable-only
    rep = [r for r in br if r["gt_label"] == "repairable"]
    if rep:
        summary[f"Recovery@{budget}_repairable_only_strict"] = round(
            sum(1 for r in rep if r["success_strict"]) / len(rep) * 100, 1
        )
    nom = [r for r in br if r["gt_label"] == "nominal"]
    if nom:
        summary[f"Recovery@{budget}_nominal_only_strict"] = round(
            sum(1 for r in nom if r["success_strict"]) / len(nom) * 100, 1
        )
    irr = [r for r in br if r["gt_label"] == "irrecoverable"]
    if irr:
        summary[f"Recovery@{budget}_irrecov_only_strict"] = round(
            sum(1 for r in irr if r["success_strict"]) / len(irr) * 100, 1
        )

# Routing distribution sanity.
routing = Counter((r["gt_label"], r["routed_to"]) for r in strict_results if r["budget"] == 5)
summary["routing_at_budget_5"] = {f"{k[0]}->{k[1]}": v for k, v in routing.items()}

# Compare against the original (buggy) results.
orig = data["summary"]
diff = {}
for k in ("Recovery@5", "Recovery@8", "Progress@5", "Progress@8"):
    orig_v = orig.get(k)
    new_k = f"{k}_strict"
    new_v = summary.get(new_k)
    diff[k] = {"buggy": orig_v, "strict": new_v}

out = {
    "benchmark": data["benchmark"],
    "summary_strict": summary,
    "summary_buggy_for_comparison": orig,
    "delta": diff,
    "n_states": len({r["state_id"] for r in strict_results}),
    "per_state_strict": strict_results,
}
with open(dst, "w") as f:
    json.dump(out, f, indent=2)

print(json.dumps({k: v for k, v in summary.items() if "routing" not in k}, indent=2))
print("\nDelta (buggy vs strict):")
print(json.dumps(diff, indent=2))
print(f"\nSaved {dst}")
