#!/bin/bash
# GPU1: TokMem MCQ 1 epoch with lr=1e-3 (retry after lr=5e-3 caused training instability)
PYTHON=/gfs/space/private/xb/miniconda3/envs/tokmem_env/bin/python
SRC=/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/src
LOG=/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/outputs/gpu1_tokmem_mcq_1ep_lr1e3.log

cd $SRC
export CUDA_VISIBLE_DEVICES=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_COMPILE_DISABLE=1

echo "[$(date)] === TokMem MCQ 1 epoch lr=1e-3 ===" | tee -a $LOG
$PYTHON -u run_tokmem_mcq.py --epochs 1 --lr 1e-3 \
    --output_dir /gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/outputs/tokmem_exp1_mcq_1ep_lr1e3 \
    2>&1 | tee -a $LOG

echo "[$(date)] GPU1 DONE." | tee -a $LOG
