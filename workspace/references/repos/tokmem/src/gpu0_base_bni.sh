#!/bin/bash
# GPU0: Base BNI evaluation (direct backend_node_id output)
PYTHON=/gfs/space/private/xb/miniconda3/envs/tokmem_env/bin/python
SRC=/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/src
LOG=/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/outputs/gpu0_base_bni.log

cd $SRC
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_COMPILE_DISABLE=1

echo "[$(date)] === Base BNI Eval (test_task) ===" | tee -a $LOG
$PYTHON -u run_baseline_base_bni.py 2>&1 | tee -a $LOG

echo "[$(date)] GPU0 DONE." | tee -a $LOG
