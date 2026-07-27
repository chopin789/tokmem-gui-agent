#!/bin/bash
# GPU0: TokMem compact format 1 epoch (original paper faithful port)
PYTHON=/gfs/space/private/xb/miniconda3/envs/tokmem_env/bin/python
SRC=/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/src
LOG=/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/outputs/gpu0_tokmem_compact_1ep.log

cd $SRC
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_COMPILE_DISABLE=1

echo "[$(date)] === TokMem Compact 1 epoch (original paper format) ===" | tee -a $LOG
$PYTHON -u run_tokmem_compact.py --epochs 1 --lr 1e-3 \
    --output_dir /gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/outputs/tokmem_compact_1ep \
    2>&1 | tee -a $LOG

echo "[$(date)] GPU0 DONE." | tee -a $LOG
