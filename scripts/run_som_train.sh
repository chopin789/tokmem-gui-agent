#!/bin/bash
# Step 3: train SoM configs B/C/D in parallel, one GPU each. A (base) needs no training.
#   B bank12      : train_ac_som       lr 1e-3            GPU0
#   C lora        : train_ac_som_plain lr 2e-4            GPU1
#   D bank12_lora : train_ac_som       lr 1e-3 / 2e-4     GPU2
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY=/gfs/space/private/xb/miniconda3/envs/tokmem_env/bin/python
SOM=$ROOT/experiments/som
cd "$ROOT"

echo "=== [SOM TRAIN] launch B/C/D ($(date)) ==="
CUDA_VISIBLE_DEVICES=0 $PY -m scripts.train --mode bank12 \
  --train_jsonl "$SOM/train_ac_som.jsonl" --output_dir "$SOM/bank12/checkpoint" \
  --epochs 3 --lr 1e-3 --log_every_steps 200 > "$SOM/train_B_bank12.log" 2>&1 &
PB=$!
CUDA_VISIBLE_DEVICES=1 $PY -m scripts.train --mode lora \
  --train_jsonl "$SOM/train_ac_som_plain.jsonl" --output_dir "$SOM/lora/checkpoint" \
  --epochs 3 --lr 2e-4 --log_every_steps 200 > "$SOM/train_C_lora.log" 2>&1 &
PC=$!
CUDA_VISIBLE_DEVICES=2 $PY -m scripts.train --mode bank12_lora \
  --train_jsonl "$SOM/train_ac_som.jsonl" --output_dir "$SOM/bank12_lora/checkpoint" \
  --epochs 3 --lr 1e-3 --lora_lr 2e-4 --log_every_steps 200 > "$SOM/train_D_bank12_lora.log" 2>&1 &
PD=$!

echo "PIDs B=$PB C=$PC D=$PD"
FAIL=0
wait $PB || { echo "!!! B failed"; FAIL=1; }
wait $PC || { echo "!!! C failed"; FAIL=1; }
wait $PD || { echo "!!! D failed"; FAIL=1; }
echo "=== [SOM TRAIN DONE] fail=$FAIL ($(date)) ==="
for c in bank12 lora bank12_lora; do
  echo "--- $c ---"; ls -la "$SOM/$c/checkpoint" 2>&1 | grep -E "\.pt|config|processor" | head
done
