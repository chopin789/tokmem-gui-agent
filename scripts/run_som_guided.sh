#!/bin/bash
# Fix attempt A (prompt guidance): retrain bank-12 SoM + bank-12+LoRA SoM on guided data,
# then eval (guided prompts) and score on the clean subset. GPU0=B_g train, GPU1=D_g train.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY=/gfs/space/private/xb/miniconda3/envs/tokmem_env/bin/python
SOM=$ROOT/experiments/som
cd "$ROOT"

echo "=== [GUIDED TRAIN] B_g + D_g ($(date)) ==="
CUDA_VISIBLE_DEVICES=0 $PY -m scripts.train --mode bank12 \
  --train_jsonl "$SOM/train_ac_som_g.jsonl" --output_dir "$SOM/bank12_g/checkpoint" \
  --epochs 3 --lr 1e-3 --log_every_steps 200 > "$SOM/train_Bg.log" 2>&1 &
PB=$!
CUDA_VISIBLE_DEVICES=1 $PY -m scripts.train --mode bank12_lora \
  --train_jsonl "$SOM/train_ac_som_g.jsonl" --output_dir "$SOM/bank12_lora_g/checkpoint" \
  --epochs 3 --lr 1e-3 --lora_lr 2e-4 --log_every_steps 200 > "$SOM/train_Dg.log" 2>&1 &
PD=$!
wait $PB || echo "!!! B_g train failed"
wait $PD || echo "!!! D_g train failed"
echo "=== [GUIDED TRAIN DONE] ($(date)) ==="

cd "$ROOT/scripts"
eval_cfg() {   # $1=mode $2=tag $3=ckpt
  for SP in ac_low ac_high; do
    echo "=== eval [$2] $SP guided 4-shard ($(date)) ==="
    for i in 0 1 2 3; do
      CUDA_VISIBLE_DEVICES=$i $PY som_eval.py --mode "$1" --checkpoint "$3" --guided \
        --split "$SP" --out-tag "$2" --shard $i --num-shards 4 --max-new-tokens 64 \
        > "$SOM/eval_${2}_${SP}_sh$i.log" 2>&1 &
    done
    wait
    $PY som_eval.py --merge --split "$SP" --num-shards 4 --out-tag "$2"
  done
}
eval_cfg bank12      som_Bg_bank12      "$SOM/bank12_g/checkpoint"
eval_cfg bank12_lora som_Dg_bank12_lora "$SOM/bank12_lora_g/checkpoint"
echo "=== [GUIDED EVAL DONE] ($(date)) ==="
