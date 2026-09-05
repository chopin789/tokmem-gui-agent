#!/usr/bin/env bash
set -euo pipefail

project_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_root"

python_bin="$project_root/.venv/bin/python"
run_root=artifacts/vera/r088/official_task
block="$run_root/block"
output_dir="$run_root/episodic"
image_dir=artifacts/datasets/gui_odyssey_latest/official_root/data/screenshots
qformer=artifacts/pilot/episodic_train_256_v2/qformer.pt
trajectory_prefix=artifacts/indices/odyssey_task_train_clip_v1

mkdir -p "$output_dir"
pids=()
for shard in 0 1 2 3 4 5 6 7; do
  manifest="$output_dir/E_shard${shard}.jsonl.manifest.json"
  if [[ -s "$manifest" ]]; then
    echo "skip completed E shard $shard"
    continue
  fi
  PYTHONPATH=.:src "$python_bin" scripts/infer_episodic_pilot.py \
    --eval-jsonl "$block/odyssey_eval.jsonl" \
    --eval-image-dir "$image_dir" \
    --retrieval-manifest "$block/retrieval.jsonl" \
    --qformer-checkpoint "$qformer" \
    --trajectory-prefix "$trajectory_prefix" \
    --limit 19103 --num-shards 8 --shard-id "$shard" --shard-by-retrieval \
    --top-k 3 --max-trajectory-steps 8 --max-new-tokens 96 \
    --max-pixels 200704 --device "cuda:$shard" --use-kv-cache \
    --output "$output_dir/E_shard${shard}.jsonl" \
    > "$output_dir/E_shard${shard}.log" 2>&1 &
  pids+=("$!")
done

for pid in "${pids[@]}"; do
  wait "$pid"
done

merge_args=()
for shard in 0 1 2 3 4 5 6 7; do
  merge_args+=(--input "$output_dir/E_shard${shard}.jsonl")
done
PYTHONPATH=.:src "$python_bin" scripts/merge_prediction_shards.py \
  "${merge_args[@]}" --expected 19103 --output "$output_dir/E.jsonl" \
  > "$output_dir/E_merge.log" 2>&1

echo "R088 episodic generation complete"
