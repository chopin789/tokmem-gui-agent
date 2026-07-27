#!/bin/bash
# GPU0: LoRA MCQ 1 epoch train + eval
PYTHON=/gfs/space/private/xb/miniconda3/envs/tokmem_env/bin/python
SRC=/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/src
LOG=/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/outputs/gpu0_lora_mcq_1ep.log

cd $SRC
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_COMPILE_DISABLE=1

echo "[$(date)] === LoRA MCQ 1 epoch ===" | tee -a $LOG
$PYTHON -u run_lora_mcq.py --epochs 1 \
    --output_dir /gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/outputs/baseline_lora_mcq_1ep \
    2>&1 | tee -a $LOG

echo "[$(date)] GPU0 DONE." | tee -a $LOG
