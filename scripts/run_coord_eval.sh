#!/bin/bash
# Task 1: base + bank-12 coord eval on the clean subset, 3-shard over GPU 0,1,2 (GPU3 = lora retrain).
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY=/gfs/space/private/xb/miniconda3/envs/tokmem_env/bin/python
SOM=$ROOT/experiments/som
cd "$ROOT/scripts"
GPUS=(0 1 2)

run_cfg() {   # $1=mode $2=tag $3=ckpt(optional)
  local mode="$1" tag="$2" ckpt="${3:-}"
  for SP in ac_low ac_high; do
    echo "=== coord [$tag] $SP 3-shard ($(date)) ==="
    for s in 0 1 2; do
      CUDA_VISIBLE_DEVICES=${GPUS[$s]} $PY coord_eval_clean.py --mode "$mode" ${ckpt:+--checkpoint "$ckpt"} \
        --split "$SP" --out-tag "$tag" --shard $s --num-shards 3 --max-new-tokens 64 \
        > "$SOM/eval_${tag}_${SP}_sh$s.log" 2>&1 &
    done
    wait
    $PY coord_eval_clean.py --merge --split "$SP" --num-shards 3 --out-tag "$tag"
  done
}

run_cfg bank12 coord_bank12 "$ROOT/bank12_checkpoint/checkpoint"   # fast first
run_cfg base   coord_base
echo "=== [COORD EVAL DONE] ($(date)) ==="
