#!/bin/bash
# Eval configs C (lora) and D (bank12_lora) on GPUs 1,2 (in parallel with A/B on 0,3).
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY=/gfs/space/private/xb/miniconda3/envs/tokmem_env/bin/python
SOM=$ROOT/experiments/som
cd "$ROOT/scripts"
GPUS=(1 2)

run_cfg() {   # $1=mode $2=tag $3=ckpt
  local mode="$1" tag="$2" ckpt="$3"
  for SP in ac_low ac_high; do
    echo "=== eval [$tag] $SP 2-shard ($(date)) ==="
    for s in 0 1; do
      CUDA_VISIBLE_DEVICES=${GPUS[$s]} $PY som_eval.py --mode "$mode" --checkpoint "$ckpt" \
        --split "$SP" --out-tag "$tag" --shard $s --num-shards 2 --max-new-tokens 64 \
        > "$SOM/eval_${tag}_${SP}_sh$s.log" 2>&1 &
    done
    wait
    $PY som_eval.py --merge --split "$SP" --num-shards 2 --out-tag "$tag"
  done
}

run_cfg lora        som_C_lora        "$SOM/lora/checkpoint"
run_cfg bank12_lora som_D_bank12_lora "$SOM/bank12_lora/checkpoint"
echo "=== [CD EVAL DONE] ($(date)) ==="
