#!/bin/bash
# Eval configs A (base) and B (bank12) on the two free GPUs (0,3) while C/D still train.
# 2-shard: shard0->GPU0, shard1->GPU3.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY=/gfs/space/private/xb/miniconda3/envs/tokmem_env/bin/python
SOM=$ROOT/experiments/som
cd "$ROOT/scripts"
GPUS=(0 3)

run_cfg() {   # $1=mode $2=tag $3=ckpt(optional)
  local mode="$1" tag="$2" ckpt="${3:-}"
  for SP in ac_low ac_high; do
    echo "=== eval [$tag] $SP 2-shard ($(date)) ==="
    for s in 0 1; do
      CUDA_VISIBLE_DEVICES=${GPUS[$s]} $PY som_eval.py --mode "$mode" ${ckpt:+--checkpoint "$ckpt"} \
        --split "$SP" --out-tag "$tag" --shard $s --num-shards 2 --max-new-tokens 64 \
        > "$SOM/eval_${tag}_${SP}_sh$s.log" 2>&1 &
    done
    wait
    $PY som_eval.py --merge --split "$SP" --num-shards 2 --out-tag "$tag"
  done
}

run_cfg base   som_A_base
run_cfg bank12 som_B_bank12 "$SOM/bank12/checkpoint"
echo "=== [AB EVAL DONE] ($(date)) ==="
