#!/bin/bash
# GPU2: Exp3 generalization (TokMem on all 3 splits)
PYTHON=/gfs/space/private/xb/miniconda3/envs/tokmem_env/bin/python
SRC=/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/src
LOG=/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/outputs/gpu2_exp3.log

cd $SRC
export CUDA_VISIBLE_DEVICES=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_COMPILE_DISABLE=1

echo "[$(date)] === Exp3 Generalization ===" | tee -a $LOG
$PYTHON -u run_exp3.py 2>&1 | tee -a $LOG

echo "[$(date)] GPU2 DONE." | tee -a $LOG
