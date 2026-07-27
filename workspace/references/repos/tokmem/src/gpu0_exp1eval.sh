#!/bin/bash
# GPU0: Exp1 eval with fixed checkpoint
PYTHON=/gfs/space/private/xb/miniconda3/envs/tokmem_env/bin/python
SRC=/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/src
LOG=/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/outputs/gpu0_exp1eval.log

cd $SRC
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_COMPILE_DISABLE=1

echo "[$(date)] === Exp1 Eval (fixed ckpt + pixel_values fix) ===" | tee -a $LOG
$PYTHON -u eval_exp1_fixed.py 2>&1 | tee -a $LOG

echo "[$(date)] GPU0 DONE." | tee -a $LOG
