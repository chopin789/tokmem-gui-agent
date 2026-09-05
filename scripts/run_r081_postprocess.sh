#!/usr/bin/env bash
set -euo pipefail

project_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_root"

run_root=artifacts/vera/r081/ac_high_full7708
state_manifest="$run_root/remainder_states_2000_7708.json"
dataset=external/OS-Genesis/evaluation/eval_json_files/ac_high_processing.jsonl
image_dir=external/OS-Genesis/evaluation/android_control/screenshots
ground_truth=external/OS-Genesis/evaluation/eval_json_files/android_control_test_data.jsonl
retrieval="$run_root/retrieval_remainder.jsonl"

merge_args=()
for shard in 0 1 2 3 4 5 6 7; do
  merge_args+=(--input "$run_root/episodic/E_shard${shard}.jsonl")
done
PYTHONPATH=.:src python scripts/merge_prediction_shards.py \
  "${merge_args[@]}" --expected 5708 --indices-manifest "$state_manifest" \
  --output "$run_root/episodic/E.jsonl" \
  > "$run_root/episodic/E_merge.log" 2>&1

gains=(
  0.25_0.25 0.25_0.5 0.25_1
  0.5_0.25 0.5_0.5 0.5_1
  1_0.25 1_0.5 1_1
)
for gain in "${gains[@]}"; do
  merge_args=()
  for shard in 0 1 2 3 4 5 6 7; do
    merge_args+=(--input "$run_root/joint/J_g${gain}_shard${shard}.jsonl")
  done
  PYTHONPATH=.:src python scripts/merge_prediction_shards.py \
    "${merge_args[@]}" --expected 5708 --indices-manifest "$state_manifest" \
    --output "$run_root/joint/J_g${gain}.jsonl" \
    > "$run_root/joint/J_g${gain}_merge.log" 2>&1
done

PYTHONPATH=.:src python scripts/build_ac_atomic_cache.py \
  --gt "$ground_truth" \
  --source "0=legacy/procedural/experiments/base/predictions/ac_high_predictions.jsonl" \
  --source "P=legacy/procedural/experiments/bank12/predictions/ac_high_predictions.jsonl" \
  --source "E=$run_root/episodic/E.jsonl" \
  --joint "0.25,0.25=$run_root/joint/J_g0.25_0.25.jsonl" \
  --joint "0.25,0.5=$run_root/joint/J_g0.25_0.5.jsonl" \
  --joint "0.25,1=$run_root/joint/J_g0.25_1.jsonl" \
  --joint "0.5,0.25=$run_root/joint/J_g0.5_0.25.jsonl" \
  --joint "0.5,0.5=$run_root/joint/J_g0.5_0.5.jsonl" \
  --joint "0.5,1=$run_root/joint/J_g0.5_1.jsonl" \
  --joint "1,0.25=$run_root/joint/J_g1_0.25.jsonl" \
  --joint "1,0.5=$run_root/joint/J_g1_0.5.jsonl" \
  --joint "1,1=$run_root/joint/J_g1_1.jsonl" \
  --indices-manifest "$state_manifest" --require-full \
  --split ac_high_official_remainder \
  --version-artifact "environment=artifacts/manifests/frozen_environment_vera_r081_ac_high_remainder5708.json" \
  --output "$run_root/candidate_cache_remainder.jsonl" \
  > "$run_root/candidate_cache_remainder.log" 2>&1

PYTHONPATH=.:src python scripts/build_controller_descriptors.py \
  --cache "$run_root/candidate_cache_remainder.jsonl" \
  --dataset "$dataset" --image-dir "$image_dir" \
  --retrieval-manifest "$retrieval" \
  --trajectory-prefix artifacts/indices/ac_train_clip_v5 \
  --reference-descriptors artifacts/r020/ac_high_controller_descriptors_proposal_2000.pt \
  --device cuda:0 --batch-size 64 --num-folds 5 \
  --output "$run_root/descriptors_remainder.pt" \
  > "$run_root/descriptors_remainder.log" 2>&1

PYTHONPATH=.:src python scripts/build_vera_candidate_bank.py \
  --descriptors "$run_root/descriptors_remainder.pt" \
  --reference-bank artifacts/vera/ac_high_candidate_bank_2000.pt \
  --device cuda:0 --batch-size 384 \
  --output "$run_root/candidate_bank_remainder.pt" \
  > "$run_root/candidate_bank_remainder.log" 2>&1

PYTHONPATH=.:src python scripts/combine_vera_banks.py \
  --bank artifacts/vera/ac_high_candidate_bank_2000.pt \
  --bank "$run_root/candidate_bank_remainder.pt" \
  --num-folds 5 --output "$run_root/candidate_bank_full7708.pt" \
  > "$run_root/candidate_bank_full7708.log" 2>&1

pids=()
seeds=(17 29 43)
for seed in "${seeds[@]}"; do
  PYTHONPATH=.:src python scripts/eval_vera_staged_bank_oof.py \
    --bank "$run_root/candidate_bank_full7708.pt" --seed "$seed" --n-jobs 24 \
    --output "$run_root/oof_seed${seed}.json" \
    > "$run_root/oof_seed${seed}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do
  wait "$pid"
done

PYTHONPATH=.:src python scripts/summarize_vera_multiseed.py \
  --bank "$run_root/candidate_bank_full7708.pt" \
  --result "$run_root/oof_seed17.json" \
  --result "$run_root/oof_seed29.json" \
  --result "$run_root/oof_seed43.json" \
  --variant threshold_value_staged_0p75 --baseline best-fixed \
  --bootstrap-samples 20000 --output "$run_root/oof_main_vs_best_fixed.json" \
  > "$run_root/oof_main_vs_best_fixed.log" 2>&1

PYTHONPATH=.:src python scripts/summarize_vera_multiseed.py \
  --bank "$run_root/candidate_bank_full7708.pt" \
  --result "$run_root/oof_seed17.json" \
  --result "$run_root/oof_seed29.json" \
  --result "$run_root/oof_seed43.json" \
  --variant threshold_value_staged_0p75 \
  --baseline-variant threshold_value_staged_1 \
  --bootstrap-samples 20000 --output "$run_root/oof_main_vs_full.json" \
  > "$run_root/oof_main_vs_full.log" 2>&1

printf 'R081 postprocessing and primary OOF complete\n'
