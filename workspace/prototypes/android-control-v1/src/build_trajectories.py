"""
Phase B Step 1.5 — Trajectory reconstruction (Plan B: stateless-as-1-step).

Data structure (empirically discovered):
  • 14,318 "stateless" samples (7,159 task1 + 7,159 task3) have NO
    "Action history:" field. They are independent single-step samples.
  • 9,606 "trajectory-bound" samples (4,794 task1 + 4,812 task3) have the
    field. Chain-matched into ~999 multi-step trajectories (avg ~5 task1
    steps each).

Plan B treats every stateless pair (task1 + task3, same image, same numeric
id) as a 1-step trajectory. Total trajectory count ≈ 999 real + ~7159
single-step = ~8158.

Input:
  os_genesis_ac_training_data.jsonl  (23,924 rows)

Output:
  outputs/preprocessed/trajectories.json          (trajectory_id → sample uid list)
  outputs/preprocessed/trajectory_report.txt

Sample uid scheme: original list index in the raw jsonl file (unique even
when sample `id` fields collide).
"""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT        = Path("/gfs/space/private/xb/gui-agent/workspace/prototypes/android-control-v1")
RAW_JSONL   = ROOT / "os_genesis_ac_training_data.jsonl"
PREPROC_DIR = ROOT / "outputs" / "preprocessed"
PREPROC_FILTERED = PREPROC_DIR / "train_ac_tokmem.jsonl"
TRAJ_JSON   = PREPROC_DIR / "trajectories.json"
TRAJ_REPORT = PREPROC_DIR / "trajectory_report.txt"


# ─── Helpers ────────────────────────────────────────────────────────

def task_kind(sid):
    if "_task1_" in sid: return "task1"
    if "_task3_" in sid: return "task3"
    return "other"

ID_NUM_RE = re.compile(r"_task[13]_(\d+)$")
def id_num(sid):
    m = ID_NUM_RE.search(sid)
    return int(m.group(1)) if m else -1

def has_history_field(hv):
    return "Action history:" in hv

def get_action_history(hv):
    """Return history content for trajectory-bound samples; None for stateless."""
    if "Action history:" not in hv:
        return None
    after = hv.split("Action history:", 1)[1]
    end_idx = len(after)
    for marker in ("Accessibility tree:", "Low-level thought:"):
        if marker in after:
            end_idx = min(end_idx, after.index(marker))
    return after[:end_idx].strip()

INSTR_RE = re.compile(r"High-level instruction:\s*(.+?)\n")
def get_instruction(hv):
    m = INSTR_RE.search(hv)
    return m.group(1).strip() if m else None

def strip_thought_prefix(gpt_text):
    t = gpt_text.strip()
    if t.startswith("Low-level thought: "):
        t = t[len("Low-level thought: "):]
    return t.replace("\naction: ", " action: ")


# ─── Main ───────────────────────────────────────────────────────────

def main():
    # Load raw.
    with open(RAW_JSONL) as f:
        raw = [json.loads(l) for l in f]
    print(f"Loaded {len(raw)} raw samples")

    # Split by (kind, has_history)
    buckets = {
        ("task1", True):  [],   # trajectory-bound task1
        ("task1", False): [],   # stateless task1
        ("task3", True):  [],
        ("task3", False): [],
    }
    for uid, s in enumerate(raw):
        k = task_kind(s["id"])
        hh = has_history_field(s["conversations"][0]["value"])
        if (k, hh) in buckets:
            buckets[(k, hh)].append(uid)

    n_t1_traj  = len(buckets[("task1", True)])
    n_t1_state = len(buckets[("task1", False)])
    n_t3_traj  = len(buckets[("task3", True)])
    n_t3_state = len(buckets[("task3", False)])
    print(f"  task1 trajectory-bound: {n_t1_traj}")
    print(f"  task1 stateless:        {n_t1_state}")
    print(f"  task3 trajectory-bound: {n_t3_traj}")
    print(f"  task3 stateless:        {n_t3_state}")

    # ── Answer-filter (mirror preprocess_tokmem.py logic exactly).
    # id-based lookup would be wrong because id collisions mean an "answer"
    # uid could share an id with a kept uid. Parse action_type directly from
    # the gpt response and keep only the 7 supported types.
    ALLOWED_ACTION_TYPES = {
        "click", "type", "scroll", "open_app",
        "navigate_back", "long_press", "wait",
    }
    ACTION_TYPE_RE = re.compile(r'"action_type"\s*:\s*"(\w+)"')

    def sample_kept(uid):
        gpt = raw[uid]["conversations"][1]["value"]
        m = ACTION_TYPE_RE.search(gpt)
        if not m: return False
        return m.group(1) in ALLOWED_ACTION_TYPES

    n_kept_raw = sum(1 for uid in range(len(raw)) if sample_kept(uid))
    print(f"  answer-filter: {n_kept_raw} kept out of {len(raw)} "
          f"({len(raw)-n_kept_raw} dropped)")

    # ────────────────────────────────────────────────────────────────
    # PART 1: Reconstruct 999 real trajectories from trajectory-bound task1
    # ────────────────────────────────────────────────────────────────

    # Index by (instruction, history) across the 4794 trajectory-bound task1 uids.
    t1_traj_uids = buckets[("task1", True)]
    t1_index = defaultdict(list)
    for uid in t1_traj_uids:
        s = raw[uid]
        h = s["conversations"][0]["value"]
        t1_index[(get_instruction(h), get_action_history(h))].append(uid)

    # Step-1 seeds (empty history).
    step1_uids = [uid for uid in t1_traj_uids
                  if get_action_history(raw[uid]["conversations"][0]["value"]) == ""]
    print(f"  task1 step-1 seeds: {len(step1_uids)}")
    assert len(step1_uids) == 999, f"expected 999 step-1, got {len(step1_uids)}"

    # Walk each seed with consume-and-pop.
    consumed_t1 = set()
    real_trajectories = []   # list of [task1_uid_step1, task1_uid_step2, ...]
    branch_events = 0

    for seed in sorted(step1_uids, key=lambda u: id_num(raw[u]["id"])):
        if seed in consumed_t1:
            continue
        consumed_t1.add(seed)
        traj = [seed]
        hist_parts = []
        while True:
            cur = raw[traj[-1]]
            gpt = cur["conversations"][1]["value"]
            hist_parts.append(f"step {len(traj)}: {strip_thought_prefix(gpt)}")
            expected = "\n".join(hist_parts)
            instr = get_instruction(cur["conversations"][0]["value"])
            cands = [u for u in t1_index.get((instr, expected), [])
                     if u not in consumed_t1]
            if not cands:
                break
            if len(cands) > 1:
                branch_events += 1
            cur_num = id_num(cur["id"])
            later = [u for u in cands if id_num(raw[u]["id"]) > cur_num]
            pool = later if later else cands
            pick = min(pool, key=lambda u: id_num(raw[u]["id"]))
            traj.append(pick)
            consumed_t1.add(pick)
            if len(traj) > 200:
                print(f"  WARN: runaway trajectory from seed uid {seed}")
                break
        real_trajectories.append(traj)

    t1_covered_initial = sum(len(t) for t in real_trajectories)
    print(f"  real trajectories built: {len(real_trajectories)}")
    print(f"  task1 covered (initial chain): "
          f"{t1_covered_initial} / {n_t1_traj}")
    print(f"  branch events: {branch_events}")

    # ── History-driven rescue: reattach orphan task1 samples.
    #
    # An orphan's action history encodes the ground-truth prefix of its real
    # trajectory. Chain-matching can stop early when some mid-trajectory step
    # has no corresponding sample in the dataset (OS-Genesis is incomplete:
    # some trajectories have samples only for a subset of high-level steps).
    #
    # Rescue: for each orphan task1 with history H of K steps, check whether
    # there exists a real trajectory T (same instruction) whose current end
    # history equals the first M (1 ≤ M ≤ K) steps of H, for some M. If so,
    # append the orphan as T's next step (logically step K+1, even though T
    # may have fewer currently reconstructed steps — missing mid-steps are
    # not represented in the dataset). Prefer the LARGEST M (closest fit).
    #
    # Iterate until no new attachments. Each round, a traj can absorb at most
    # one orphan (simplest safe choice against multi-match collisions).

    STEP_SPLIT = re.compile(r"\n(?=step \d+:)")

    def end_history_of(traj_uids):
        parts = []
        for i, u in enumerate(traj_uids):
            gpt = raw[u]["conversations"][1]["value"]
            parts.append(f"step {i+1}: {strip_thought_prefix(gpt)}")
        return "\n".join(parts)

    def history_prefix_m_steps(h_str, m):
        """Take first m 'step N:' blocks and re-join."""
        parts = STEP_SPLIT.split(h_str)
        return "\n".join(parts[:m])

    def count_steps(h_str):
        if not h_str: return 0
        return len(STEP_SPLIT.split(h_str))

    rescue_rounds = 0
    rescue_total = 0
    while True:
        end_hist_to_tis = defaultdict(list)
        instr_by_ti = {}
        for ti, traj in enumerate(real_trajectories):
            end_hist_to_tis[end_history_of(traj)].append(ti)
            instr_by_ti[ti] = get_instruction(
                raw[traj[0]]["conversations"][0]["value"]
            )

        updated_tis = set()
        this_round = 0
        leftover_t1 = [uid for uid in buckets[("task1", True)] if uid not in consumed_t1]
        for orphan_uid in leftover_t1:
            s = raw[orphan_uid]
            hv = s["conversations"][0]["value"]
            h = get_action_history(hv)
            if h is None or h == "":
                continue
            orphan_instr = get_instruction(hv)
            K = count_steps(h)

            # Search M from K down to 1. Largest M = closest continuation.
            picked_ti = None
            for M in range(K, 0, -1):
                prefix_M = history_prefix_m_steps(h, M)
                for ti in end_hist_to_tis.get(prefix_M, []):
                    if ti in updated_tis:
                        continue
                    if instr_by_ti[ti] != orphan_instr:
                        continue
                    picked_ti = ti
                    break
                if picked_ti is not None:
                    break

            if picked_ti is not None:
                real_trajectories[picked_ti].append(orphan_uid)
                consumed_t1.add(orphan_uid)
                updated_tis.add(picked_ti)
                this_round += 1

        rescue_total += this_round
        rescue_rounds += 1
        print(f"  history-rescue round {rescue_rounds}: attached {this_round} orphan task1")
        if this_round == 0:
            break
        if rescue_rounds >= 50:
            print("  WARN: rescue loop hit 50-round cap")
            break

    t1_covered = sum(len(t) for t in real_trajectories)
    t1_unused  = n_t1_traj - t1_covered
    real_lengths = [len(t) for t in real_trajectories]
    print(f"  task1 covered after rescue: {t1_covered} / {n_t1_traj} "
          f"(still unused: {t1_unused}, rescued: {rescue_total})")
    print(f"  avg task1 steps/traj: {sum(real_lengths)/len(real_lengths):.2f}")

    # ── Pair task3 counterparts for real trajectories (by image + id_num)
    t3_traj_by_key = defaultdict(list)
    for uid in buckets[("task3", True)]:
        s = raw[uid]
        t3_traj_by_key[(s["image"], id_num(s["id"]))].append(uid)

    real_trajectories_full = []   # interleaved [task1_step1, task3_step1, task1_step2, task3_step2, ...]
    t3_consumed_real = set()
    t3_pair_hits = 0
    t3_pair_miss = 0
    for traj in real_trajectories:
        full = []
        for t1_uid in traj:
            full.append(t1_uid)
            t1_sample = raw[t1_uid]
            key = (t1_sample["image"], id_num(t1_sample["id"]))
            cands = [u for u in t3_traj_by_key.get(key, []) if u not in t3_consumed_real]
            if cands:
                pick = cands[0]
                full.append(pick)
                t3_consumed_real.add(pick)
                t3_pair_hits += 1
            else:
                t3_pair_miss += 1
        real_trajectories_full.append(full)
    t3_real_unused = n_t3_traj - len(t3_consumed_real)
    print(f"  task3 (trajectory) paired: {t3_pair_hits}, miss: {t3_pair_miss}, still unused: {t3_real_unused}")

    # ────────────────────────────────────────────────────────────────
    # PART 2: Stateless samples → 1-step trajectories
    # ────────────────────────────────────────────────────────────────

    # Pair stateless task1 with task3 by (image, id_num).
    t3_state_by_key = defaultdict(list)
    for uid in buckets[("task3", False)]:
        s = raw[uid]
        t3_state_by_key[(s["image"], id_num(s["id"]))].append(uid)

    stateless_trajectories = []
    t3_consumed_state = set()
    state_pair_hits = 0
    state_pair_miss = 0
    for t1_uid in buckets[("task1", False)]:
        s1 = raw[t1_uid]
        key = (s1["image"], id_num(s1["id"]))
        cands = [u for u in t3_state_by_key.get(key, []) if u not in t3_consumed_state]
        traj = [t1_uid]
        if cands:
            t3_pick = cands[0]
            traj.append(t3_pick)
            t3_consumed_state.add(t3_pick)
            state_pair_hits += 1
        else:
            state_pair_miss += 1
        stateless_trajectories.append(traj)
    t3_state_unused = n_t3_state - len(t3_consumed_state)
    print(f"  stateless task1→task3 paired: {state_pair_hits}, miss: {state_pair_miss}, "
          f"task3 stateless unused: {t3_state_unused}")

    # Orphan stage: any trajectory-bound sample (task1 or task3) not yet
    # consumed by a real/stateless trajectory gets placed into a singleton
    # orphan trajectory. We try to pair leftover t1 with leftover t3 first
    # (by image + id_num), then any remaining solo sample becomes a 1-sample
    # trajectory. No raw sample is dropped.

    leftover_t1 = [uid for uid in buckets[("task1", True)] if uid not in consumed_t1]
    leftover_t3_bound = [uid for uid in buckets[("task3", True)] if uid not in t3_consumed_real]
    leftover_t3_state = [uid for uid in buckets[("task3", False)] if uid not in t3_consumed_state]
    leftover_t3 = leftover_t3_bound + leftover_t3_state

    # Index leftover t3 by (image, id_num).
    t3_orphan_by_key = defaultdict(list)
    for uid in leftover_t3:
        s = raw[uid]
        t3_orphan_by_key[(s["image"], id_num(s["id"]))].append(uid)
    t3_orphan_used = set()

    orphan_trajectories = []
    for t1_uid in leftover_t1:
        s1 = raw[t1_uid]
        key = (s1["image"], id_num(s1["id"]))
        cands = [u for u in t3_orphan_by_key.get(key, []) if u not in t3_orphan_used]
        traj = [t1_uid]
        if cands:
            t3_orphan_used.add(cands[0])
            traj.append(cands[0])
        orphan_trajectories.append(traj)

    for t3_uid in leftover_t3:
        if t3_uid in t3_orphan_used:
            continue
        orphan_trajectories.append([t3_uid])

    n_orphan_paired = sum(1 for t in orphan_trajectories if len(t) == 2)
    n_orphan_solo   = sum(1 for t in orphan_trajectories if len(t) == 1)
    print(f"  orphan trajectories: total={len(orphan_trajectories)}, "
          f"paired(2-sample)={n_orphan_paired}, solo(1-sample)={n_orphan_solo}")

    # ────────────────────────────────────────────────────────────────
    # Combine and filter by preprocessed kept_ids
    # ────────────────────────────────────────────────────────────────

    def filter_traj(traj):
        return [u for u in traj if sample_kept(u)]

    all_entries = []   # list of dicts: {trajectory_id, type, samples}

    for traj in real_trajectories_full:
        kept = filter_traj(traj)
        if not kept:
            continue
        all_entries.append({"type": "real", "samples": kept})
    n_real_after_filter = len(all_entries)

    n_state_before = len(all_entries)
    for traj in stateless_trajectories:
        kept = filter_traj(traj)
        if not kept:
            continue
        all_entries.append({"type": "stateless", "samples": kept})
    n_state_after_filter = len(all_entries) - n_state_before

    n_orphan_before = len(all_entries)
    for traj in orphan_trajectories:
        kept = filter_traj(traj)
        if not kept:
            continue
        all_entries.append({"type": "orphan", "samples": kept})
    n_orphan_after_filter = len(all_entries) - n_orphan_before

    # Assign trajectory_id (stable order for reproducibility).
    for i, e in enumerate(all_entries):
        e["trajectory_id"] = i

    total_traj = len(all_entries)
    total_samples = sum(len(e["samples"]) for e in all_entries)
    print(f"\n[after answer-filter]")
    print(f"  real trajectories kept:     {n_real_after_filter}")
    print(f"  stateless trajectories:     {n_state_after_filter}")
    print(f"  orphan trajectories:        {n_orphan_after_filter}")
    print(f"  TOTAL trajectories:         {total_traj}")
    print(f"  TOTAL samples:              {total_samples}")

    # Verify coverage: every kept uid should appear in exactly one trajectory.
    covered_uids = set()
    for e in all_entries:
        for u in e["samples"]:
            assert u not in covered_uids, f"uid {u} appears twice"
            covered_uids.add(u)
    kept_uids_set = set(u for u in range(len(raw)) if sample_kept(u))
    missing_uids = kept_uids_set - covered_uids
    extra_uids   = covered_uids - kept_uids_set
    print(f"  kept uids not in any trajectory: {len(missing_uids)}")
    print(f"  trajectory uids that should have been dropped: {len(extra_uids)}")
    assert not missing_uids and not extra_uids, \
        "coverage mismatch — trajectory set does not match answer-filter set"

    # ── Write JSON
    out = {
        "meta": {
            "source_file": str(RAW_JSONL),
            "filtered_by": str(PREPROC_FILTERED),
            "num_trajectories": total_traj,
            "num_samples": total_samples,
            "num_real_trajectories": n_real_after_filter,
            "num_stateless_trajectories": n_state_after_filter,
            "num_orphan_trajectories": n_orphan_after_filter,
            "branch_events_during_reconstruction": branch_events,
            "sample_uid_scheme": "raw-list-index",
        },
        "trajectories": [
            {
                "trajectory_id": e["trajectory_id"],
                "type": e["type"],
                "samples": [
                    {
                        "uid":   uid,
                        "id":    raw[uid]["id"],
                        "kind":  task_kind(raw[uid]["id"]),
                        "image": raw[uid]["image"],
                    }
                    for uid in e["samples"]
                ],
            }
            for e in all_entries
        ],
    }
    PREPROC_DIR.mkdir(parents=True, exist_ok=True)
    with open(TRAJ_JSON, "w") as f:
        json.dump(out, f)
    print(f"\nSaved: {TRAJ_JSON}")

    # ── Write report
    real_len_hist = Counter(len([u for u in e["samples"] if task_kind(raw[u]["id"]) == "task1"])
                             for e in all_entries if e["type"] == "real")
    state_len_hist = Counter(len(e["samples"])
                              for e in all_entries if e["type"] == "stateless")

    lines = []
    P = lines.append
    P("=" * 72)
    P("Phase B Step 1.5: Trajectory Reconstruction Report (Plan B)")
    P("=" * 72)
    P("")
    P(f"Source: {RAW_JSONL}")
    P(f"Output: {TRAJ_JSON}")
    P("")
    P("## 1. Raw sample breakdown")
    P(f"  total raw rows:                {len(raw):>6}")
    P(f"  task1 trajectory-bound:         {n_t1_traj:>6}   (has 'Action history:')")
    P(f"  task1 stateless:                {n_t1_state:>6}   (no history field)")
    P(f"  task3 trajectory-bound:         {n_t3_traj:>6}")
    P(f"  task3 stateless:                {n_t3_state:>6}")
    P("")
    P("## 2. Real trajectory reconstruction")
    P(f"  step-1 seeds (empty history):   {len(step1_uids):>6}")
    P(f"  real trajectories:              {len(real_trajectories):>6}")
    P(f"  task1 covered:                  {t1_covered:>6} / {n_t1_traj}")
    P(f"  task1 unused:                   {t1_unused:>6}")
    P(f"  branch events:                  {branch_events:>6}")
    P(f"  task3 paired (real):            {t3_pair_hits:>6}")
    P(f"  task3 pair-miss (real):         {t3_pair_miss:>6}")
    P(f"  task3 unused (real):            {t3_real_unused:>6}")
    tot_real_steps = sum(real_lengths)
    P(f"  avg task1 steps/traj:           {tot_real_steps/max(1,len(real_lengths)):>6.2f}")
    P("")
    P("## 3. Stateless trajectory construction")
    P(f"  stateless 1-step trajectories:  {len(stateless_trajectories):>6}")
    P(f"  t3 paired (stateless):          {state_pair_hits:>6}")
    P(f"  t3 pair-miss (stateless):       {state_pair_miss:>6}")
    P(f"  t3 unused (stateless):          {t3_state_unused:>6}")
    P("")
    P("## 4. Orphan trajectories (unpaired task3 as singletons)")
    P(f"  orphan trajectories:            {len(orphan_trajectories):>6}")
    P("")
    P("## 5. After preprocessing filter (answer dropped)")
    P(f"  real trajectories kept:         {n_real_after_filter:>6}")
    P(f"  stateless trajectories:         {n_state_after_filter:>6}")
    P(f"  orphan trajectories:            {n_orphan_after_filter:>6}")
    P(f"  TOTAL trajectories:             {total_traj:>6}")
    P(f"  TOTAL samples covered:          {total_samples:>6}")
    P(f"  (expected after answer-filter:  {n_kept_raw:>6})")
    P("")
    P("## 6. Real trajectory length histogram (in task1 steps)")
    for k in sorted(real_len_hist.keys()):
        v = real_len_hist[k]
        bar = "█" * min(40, v * 40 // max(real_len_hist.values()))
        P(f"  {k:>3} task1-steps: {v:>5}  {bar}")
    P("")
    P("## 7. Stateless trajectory size histogram (should be 1 or 2)")
    for k in sorted(state_len_hist.keys()):
        P(f"  {k:>3} samples: {state_len_hist[k]:>5}")
    P("")

    with open(TRAJ_REPORT, "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print(f"Report: {TRAJ_REPORT}")


if __name__ == "__main__":
    main()
