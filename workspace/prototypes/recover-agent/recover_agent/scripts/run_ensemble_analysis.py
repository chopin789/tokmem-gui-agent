#!/usr/bin/env python3
"""
Ensemble analysis: combining SFT and trivial_heuristic outputs at various budgets.

Tests whether SFT and trivial cover complementary parts of the recovery
oracle distribution. Reports:
  - per-method baselines (sft, trivial, naive_sft, bm25)
  - oracle-selection upper bound (max per-state target_overlap of any method)
  - simple ensembles:
    * union8: concat sft[0:8] + triv[0:8], dedupe, score with budget=8
    * interleave8: alternate sft, triv, sft, triv, ..., score @8
    * triv_first8: trivial[0:4] + sft[0:4]
    * sft_first8: sft[0:4] + trivial[0:4]
    * union16: union with budget=16 (impractical but informative ceiling)

Output: outputs/ensemble_analysis/summary.json + summary.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from recover_agent.scripts.run_strict_reeval import parse_actions, score_against_oracle  # noqa


def load_eval(path: Path) -> dict:
    out = {}
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            out[(d['state_id'], int(d['budget']))] = d.get('generated_text', '')
    return out


def load_oracles(path: Path) -> dict:
    out = {}
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            if d.get('label') != 'repairable':
                continue
            trajs = [t for t in d.get('oracle_recovery_trajectories', []) if t.get('success')]
            out[d['state_id']] = [[s.get('action', {}) for s in t.get('steps', [])] for t in trajs]
    return out


def dedupe(actions: list[dict]) -> list[dict]:
    seen, out = set(), []
    for a in actions:
        k = (a.get('type', ''), a.get('target', ''))
        if k not in seen:
            seen.add(k)
            out.append(a)
    return out


def interleave(a: list, b: list) -> list:
    out = []
    for x, y in zip(a, b):
        out.append(x)
        out.append(y)
    if len(a) > len(b):
        out.extend(a[len(b):])
    elif len(b) > len(a):
        out.extend(b[len(a):])
    return out


def main():
    test_data = ROOT / 'data/repairbench/repairbench_test_expanded_contextual.jsonl'
    methods = {
        'sft': ROOT / 'outputs/m2_eval_clean101_repair/eval_details.jsonl',
        'trivial': ROOT / 'outputs/trivial_heuristic_clean101/eval_details.jsonl',
        # naive_sft on clean101 — use m4_naive_sft_eval if available, otherwise skip
        'bm25': ROOT / 'outputs/cheap_baselines/bm25_history/eval_details.jsonl',
        'history_only': ROOT / 'outputs/cheap_baselines/history_only/eval_details.jsonl',
        'freq_only': ROOT / 'outputs/cheap_baselines/freq_only/eval_details.jsonl',
    }

    loaded = {k: load_eval(p) for k, p in methods.items()}
    oracles = load_oracles(test_data)

    rows = {}
    for sid, trajs in oracles.items():
        if not trajs:
            continue
        short = min(trajs, key=len)
        per_state = {}
        for k, evals in loaded.items():
            txt = evals.get((sid, 8), '')
            actions = parse_actions(txt)
            s = score_against_oracle(actions, short, 8)
            per_state[k] = (actions, s)
        rows[sid] = (short, per_state)

    # Build ensembles per state
    out_metrics = {}
    methods_to_score = list(methods.keys()) + [
        'union8(sft+triv)',
        'interleave8(sft+triv)',
        'triv_first8(triv4+sft4)',
        'sft_first8(sft4+triv4)',
        'union16(sft+triv)',
        'oracle_select(max_per_state)',
    ]

    for m in methods_to_score:
        out_metrics[m] = {'success_strict@8': [], 'target_overlap@8': [], 'key2_match@8': []}

    n = 0
    for sid, (short, per) in rows.items():
        if 'sft' not in per or 'trivial' not in per:
            continue
        n += 1
        # Base methods
        for k, (acts, s) in per.items():
            out_metrics[k]['success_strict@8'].append(s['success_strict'])
            out_metrics[k]['target_overlap@8'].append(s['target_overlap'])
            out_metrics[k]['key2_match@8'].append(s['key2_match'])

        sft_a = per['sft'][0]
        triv_a = per['trivial'][0]

        # union8
        u8 = dedupe(sft_a + triv_a)[:8]
        s_u8 = score_against_oracle(u8, short, 8)
        out_metrics['union8(sft+triv)']['success_strict@8'].append(s_u8['success_strict'])
        out_metrics['union8(sft+triv)']['target_overlap@8'].append(s_u8['target_overlap'])
        out_metrics['union8(sft+triv)']['key2_match@8'].append(s_u8['key2_match'])

        # interleave8
        il = dedupe(interleave(sft_a, triv_a))[:8]
        s_il = score_against_oracle(il, short, 8)
        out_metrics['interleave8(sft+triv)']['success_strict@8'].append(s_il['success_strict'])
        out_metrics['interleave8(sft+triv)']['target_overlap@8'].append(s_il['target_overlap'])
        out_metrics['interleave8(sft+triv)']['key2_match@8'].append(s_il['key2_match'])

        # triv_first
        tf = dedupe(triv_a[:4] + sft_a[:4])[:8]
        s_tf = score_against_oracle(tf, short, 8)
        out_metrics['triv_first8(triv4+sft4)']['success_strict@8'].append(s_tf['success_strict'])
        out_metrics['triv_first8(triv4+sft4)']['target_overlap@8'].append(s_tf['target_overlap'])
        out_metrics['triv_first8(triv4+sft4)']['key2_match@8'].append(s_tf['key2_match'])

        # sft_first
        sf = dedupe(sft_a[:4] + triv_a[:4])[:8]
        s_sf = score_against_oracle(sf, short, 8)
        out_metrics['sft_first8(sft4+triv4)']['success_strict@8'].append(s_sf['success_strict'])
        out_metrics['sft_first8(sft4+triv4)']['target_overlap@8'].append(s_sf['target_overlap'])
        out_metrics['sft_first8(sft4+triv4)']['key2_match@8'].append(s_sf['key2_match'])

        # union16
        u16 = dedupe(sft_a + triv_a)[:16]
        s_u16 = score_against_oracle(u16, short, 16)
        out_metrics['union16(sft+triv)']['success_strict@8'].append(s_u16['success_strict'])
        out_metrics['union16(sft+triv)']['target_overlap@8'].append(s_u16['target_overlap'])
        out_metrics['union16(sft+triv)']['key2_match@8'].append(s_u16['key2_match'])

        # oracle_select
        best_overlap = max(per['sft'][1]['target_overlap'], per['trivial'][1]['target_overlap'])
        best_strict = max(per['sft'][1]['success_strict'], per['trivial'][1]['success_strict'])
        best_k2 = max(per['sft'][1]['key2_match'], per['trivial'][1]['key2_match'])
        out_metrics['oracle_select(max_per_state)']['success_strict@8'].append(best_strict)
        out_metrics['oracle_select(max_per_state)']['target_overlap@8'].append(best_overlap)
        out_metrics['oracle_select(max_per_state)']['key2_match@8'].append(best_k2)

    # Aggregate
    summary = {}
    for m, vals in out_metrics.items():
        if not vals['success_strict@8']:
            continue
        summary[m] = {
            'n': len(vals['success_strict@8']),
            'success_strict@8': sum(vals['success_strict@8']) / len(vals['success_strict@8']),
            'target_overlap@8': sum(vals['target_overlap@8']) / len(vals['target_overlap@8']),
            'key2_match@8': sum(vals['key2_match@8']) / len(vals['key2_match@8']),
        }

    out_dir = ROOT / 'outputs/ensemble_analysis'
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    md = ['# Ensemble Analysis (clean101, strict, parser-fixed)', '']
    md.append('| method | n | strict@8 | key2@8 | target_overlap@8 |')
    md.append('|---|---|---|---|---|')
    for m, s in summary.items():
        md.append(f"| {m} | {s['n']} | {s['success_strict@8']:.3f} | {s['key2_match@8']:.3f} | {s['target_overlap@8']:.3f} |")
    with open(out_dir / 'summary.md', 'w') as f:
        f.write('\n'.join(md))

    print('\n'.join(md))


if __name__ == '__main__':
    main()
