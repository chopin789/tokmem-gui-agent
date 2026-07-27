#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "usage: run_distill_eval_suite.sh full|lora [wait_pid ...]" >&2
  exit 2
fi
GROUP="$1"
shift || true

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/gui_env/bin/python"
EPISODE_LIST="$ROOT/experiments/distill/odyssey_task_200_episodes.txt"
LOG_DIR="$ROOT/experiments/distill/logs"
mkdir -p "$LOG_DIR"

cd "$ROOT"

wait_for_pids() {
  for pid in "$@"; do
    while kill -0 "$pid" 2>/dev/null; do
      echo "$(date -u '+%Y-%m-%dT%H:%M:%SZ') waiting for pid $pid"
      sleep 120
    done
  done
}

assert_epochs() {
  local checkpoint_dir="$1"
  local expected_epochs="$2"
  "$PY" - "$checkpoint_dir/loss_curve.json" "$expected_epochs" <<'PY'
import json
import sys
path = sys.argv[1]
expected = int(sys.argv[2])
curve = json.load(open(path, encoding="utf-8"))
if len(curve) != expected:
    raise SystemExit(f"{path} has {len(curve)} epochs, expected {expected}")
print(json.dumps(curve[-1], ensure_ascii=False))
PY
}

run_bg() {
  local name="$1"
  shift
  echo "$(date -u '+%Y-%m-%dT%H:%M:%SZ') start $name"
  "$@" > "$LOG_DIR/${GROUP}_${name}.log" 2>&1 &
  JOB_PIDS+=("$!")
}

wait_jobs() {
  local failed=0
  for pid in "${JOB_PIDS[@]}"; do
    if ! wait "$pid"; then
      failed=1
    fi
  done
  JOB_PIDS=()
  if [ "$failed" -ne 0 ]; then
    echo "one or more $GROUP jobs failed; see $LOG_DIR" >&2
    return 1
  fi
}

run_ac_eval() {
  local model_name="$1"
  local infer_mode="$2"
  local model_arg_name="$3"
  local model_arg_value="$4"
  local high_gpu="$5"
  local low_gpu="$6"
  local out_dir="experiments/distill/$model_name"
  local pred_dir="$out_dir/predictions"
  mkdir -p "$pred_dir"
  JOB_PIDS=()
  run_bg "${model_name}_ac_high_infer" "$PY" scripts/inference.py \
    --mode "$infer_mode" "$model_arg_name" "$model_arg_value" \
    --eval_split ac_high --output_file "$pred_dir/ac_high_predictions.jsonl" \
    --device "cuda:$high_gpu" --batch_size 4
  run_bg "${model_name}_ac_low_infer" "$PY" scripts/inference.py \
    --mode "$infer_mode" "$model_arg_name" "$model_arg_value" \
    --eval_split ac_low --output_file "$pred_dir/ac_low_predictions.jsonl" \
    --device "cuda:$low_gpu" --batch_size 4
  wait_jobs

  "$PY" scripts/eval.py --mode "$infer_mode" --eval_split ac_high \
    --prediction_file "$pred_dir/ac_high_predictions.jsonl" --output_dir "$out_dir" \
    --skip_official > "$LOG_DIR/${GROUP}_${model_name}_ac_high_eval.log" 2>&1
  "$PY" scripts/eval.py --mode "$infer_mode" --eval_split ac_low \
    --prediction_file "$pred_dir/ac_low_predictions.jsonl" --output_dir "$out_dir" \
    --skip_official > "$LOG_DIR/${GROUP}_${model_name}_ac_low_eval.log" 2>&1
}

start_ac_infer_pair() {
  local model_name="$1"
  local infer_mode="$2"
  local model_arg_name="$3"
  local model_arg_value="$4"
  local high_gpu="$5"
  local low_gpu="$6"
  local out_dir="experiments/distill/$model_name"
  local pred_dir="$out_dir/predictions"
  mkdir -p "$pred_dir"
  run_bg "${model_name}_ac_high_infer" "$PY" scripts/inference.py \
    --mode "$infer_mode" "$model_arg_name" "$model_arg_value" \
    --eval_split ac_high --output_file "$pred_dir/ac_high_predictions.jsonl" \
    --device "cuda:$high_gpu" --batch_size 4
  run_bg "${model_name}_ac_low_infer" "$PY" scripts/inference.py \
    --mode "$infer_mode" "$model_arg_name" "$model_arg_value" \
    --eval_split ac_low --output_file "$pred_dir/ac_low_predictions.jsonl" \
    --device "cuda:$low_gpu" --batch_size 4
}

run_ac_eval_files() {
  local model_name="$1"
  local infer_mode="$2"
  local out_dir="experiments/distill/$model_name"
  local pred_dir="$out_dir/predictions"
  "$PY" scripts/eval.py --mode "$infer_mode" --eval_split ac_high \
    --prediction_file "$pred_dir/ac_high_predictions.jsonl" --output_dir "$out_dir" \
    > "$LOG_DIR/${GROUP}_${model_name}_ac_high_eval.log" 2>&1
  "$PY" scripts/eval.py --mode "$infer_mode" --eval_split ac_low \
    --prediction_file "$pred_dir/ac_low_predictions.jsonl" --output_dir "$out_dir" \
    > "$LOG_DIR/${GROUP}_${model_name}_ac_low_eval.log" 2>&1
}

run_sop_and_odyssey() {
  local model_name="$1"
  local infer_mode="$2"
  local model_arg_name="$3"
  local model_arg_value="$4"
  local sop_gpu="$5"
  local ody_gpu="$6"
  JOB_PIDS=()
  run_bg "${model_name}_ac_sop" "$PY" scripts/sop_eval.py \
    --benchmark ac --mode "$infer_mode" "$model_arg_name" "$model_arg_value" \
    --output_dir "experiments/distill/$model_name/sop/ac" \
    --gpu "$sop_gpu" --quiet
  run_bg "${model_name}_odyssey_fixed" "$PY" scripts/odyssey_inference.py \
    --mode "$infer_mode" "$model_arg_name" "$model_arg_value" \
    --episode_list "$EPISODE_LIST" --output_dir "experiments/distill/$model_name/odyssey/task_split_fixed" \
    --coord_mode fixed --device "cuda:$ody_gpu" --quiet
  wait_jobs
}

start_sop_and_odyssey() {
  local model_name="$1"
  local infer_mode="$2"
  local model_arg_name="$3"
  local model_arg_value="$4"
  local sop_gpu="$5"
  local ody_gpu="$6"
  run_bg "${model_name}_ac_sop" "$PY" scripts/sop_eval.py \
    --benchmark ac --mode "$infer_mode" "$model_arg_name" "$model_arg_value" \
    --output_dir "experiments/distill/$model_name/sop/ac" \
    --gpu "$sop_gpu" --quiet
  run_bg "${model_name}_odyssey_fixed" "$PY" scripts/odyssey_inference.py \
    --mode "$infer_mode" "$model_arg_name" "$model_arg_value" \
    --episode_list "$EPISODE_LIST" --output_dir "experiments/distill/$model_name/odyssey/task_split_fixed" \
    --coord_mode fixed --device "cuda:$ody_gpu" --quiet
}

if [ "$#" -gt 0 ]; then
  wait_for_pids "$@"
fi

case "$GROUP" in
  full)
    assert_epochs experiments/distill/full_7token/checkpoint 2
    assert_epochs experiments/distill/full_bank12/checkpoint 2
    JOB_PIDS=()
    start_ac_infer_pair full_7token base --model_path experiments/distill/full_7token/checkpoint 4 5
    start_ac_infer_pair full_bank12 base --model_path experiments/distill/full_bank12/checkpoint 6 7
    wait_jobs
    run_ac_eval_files full_7token base
    run_ac_eval_files full_bank12 base
    JOB_PIDS=()
    start_sop_and_odyssey full_7token base --model_path experiments/distill/full_7token/checkpoint 4 5
    start_sop_and_odyssey full_bank12 base --model_path experiments/distill/full_bank12/checkpoint 6 7
    wait_jobs
    ;;
  lora)
    assert_epochs experiments/distill/lora_7token/checkpoint 3
    assert_epochs experiments/distill/lora_bank12/checkpoint 3
    JOB_PIDS=()
    start_ac_infer_pair lora_7token lora --checkpoint_dir experiments/distill/lora_7token/checkpoint 0 1
    start_ac_infer_pair lora_bank12 lora --checkpoint_dir experiments/distill/lora_bank12/checkpoint 2 3
    wait_jobs
    run_ac_eval_files lora_7token lora
    run_ac_eval_files lora_bank12 lora
    JOB_PIDS=()
    start_sop_and_odyssey lora_7token lora --checkpoint_dir experiments/distill/lora_7token/checkpoint 0 1
    start_sop_and_odyssey lora_bank12 lora --checkpoint_dir experiments/distill/lora_bank12/checkpoint 2 3
    wait_jobs
    ;;
  *)
    echo "unknown group: $GROUP" >&2
    exit 2
    ;;
esac

echo "$(date -u '+%Y-%m-%dT%H:%M:%SZ') $GROUP distill evaluation suite complete"
