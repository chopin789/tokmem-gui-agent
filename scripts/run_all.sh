#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${ROOT}/gui_env/bin/python"

cd "${ROOT}"

run_eval_pair() {
  local mode="$1"
  local split="$2"
  local extra_args=()
  if [[ "${mode}" != "base" ]]; then
    extra_args+=(--checkpoint_dir "${ROOT}/experiments/${mode}/checkpoint")
  fi

  "${PY}" scripts/inference.py --mode "${mode}" --eval_split "${split}" --debug "${extra_args[@]}"
  "${PY}" scripts/eval.py --mode "${mode}" --eval_split "${split}" --debug

  "${PY}" scripts/inference.py --mode "${mode}" --eval_split "${split}" "${extra_args[@]}"
  "${PY}" scripts/eval.py --mode "${mode}" --eval_split "${split}"
}

run_eval_pair base ac_high
run_eval_pair base ac_low

"${PY}" scripts/train.py --mode lora --debug --output_dir "${ROOT}/experiments/lora/debug_checkpoint"
"${PY}" scripts/train.py --mode lora
run_eval_pair lora ac_high
run_eval_pair lora ac_low

"${PY}" scripts/train.py --mode tokmem --debug --output_dir "${ROOT}/experiments/tokmem/debug_checkpoint"
"${PY}" scripts/train.py --mode tokmem
run_eval_pair tokmem ac_high
run_eval_pair tokmem ac_low
