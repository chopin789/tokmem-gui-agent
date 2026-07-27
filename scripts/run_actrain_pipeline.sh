#!/bin/bash
# Full pipeline for comem_bank12_actrain, all inside tmux:
#   train (single-GPU, frozen bank-12, AC-train bank) -> 4-GPU sharded eval -> merge -> ablation.
set -u
PY=/gfs/space/private/xb/miniconda3/envs/tokmem_env/bin/python
SC=/gfs/space/private/xb/gui/gui-agent/scripts
CKPT=/gfs/space/private/xb/gui/gui-agent/experiments/comem_bank12_actrain/checkpoint
DB=/gfs/space/private/xb/gui/gui-agent/data/trajectory_db/ac_train
LOG=/gfs/space/private/xb/gui/gui-agent/experiments/comem_bank12_actrain
FINAL=$CKPT/final/qformer.pt
cd "$SC"

echo "=== [TRAIN] resume from step4000 on GPU0 ($(date)) ==="
CUDA_VISIBLE_DEVICES=0 $PY comem_bank12_train.py --output-dir "$CKPT" \
  --resume-from "$CKPT/step4000" --resume-step 4000 > "$LOG/train.log" 2>&1
if [ ! -f "$FINAL" ]; then
  echo "!!! TRAIN FAILED (no $FINAL) — aborting pipeline. See $LOG/train.log"; tail -20 "$LOG/train.log"; exit 1
fi
echo "=== [TRAIN DONE] final ckpt present ($(date)) ==="
grep -E "^Δ|Retrieval:|kept" "$LOG/train.log" | tail -3

echo "=== [EVAL] 4-GPU sharded ($(date)) ==="
for SP in ac_high ac_low; do
  echo "--- split $SP : launching 4 shards on GPU 0-3 ($(date)) ---"
  for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$i $PY comem_bank12_eval.py --ckpt "$CKPT/final" \
      --trajectory-db "$DB" --out-tag comem_bank12_actrain --split "$SP" \
      --shard $i --num-shards 4 --max-new-tokens 256 \
      > "$LOG/eval_${SP}_sh$i.log" 2>&1 &
  done
  wait
  echo "--- split $SP : merging shards ($(date)) ---"
  $PY comem_bank12_eval.py --merge --split "$SP" --num-shards 4 --out-tag comem_bank12_actrain
done

echo "=== [ABLATION] real vs zero on ac_low (GPU0) ($(date)) ==="
CUDA_VISIBLE_DEVICES=0 $PY diag_bank12_ablation.py --ckpt "$CKPT/final" \
  --trajectory-db "$DB" --k 300 > "$LOG/ablation.log" 2>&1
tail -8 "$LOG/ablation.log"

echo "=== [FINAL SUMMARY] ($(date)) ==="
$PY comem_bank12_eval.py --merge --split both --num-shards 4 --out-tag comem_bank12_actrain
echo "=== [PIPELINE COMPLETE] ($(date)) ==="
