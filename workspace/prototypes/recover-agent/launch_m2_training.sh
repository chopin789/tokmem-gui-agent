#!/bin/bash
# M2 Training Launch Script
# Trains repair policy with LoRA on synthetic oracle demonstrations

set -e

echo "=========================================="
echo "RecoverAgent M2: SFT Training"
echo "=========================================="

# Configuration
TRAIN_DATA="./data/mined_states/mind2web_train_with_demos.jsonl"
VAL_DATA="./data/mined_states/mind2web_val_with_demos.jsonl"
OUTPUT_DIR="./outputs/m2_repair_sft"
MODEL_PATH="/gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b"

# Training hyperparameters
LORA_RANK=16
EPOCHS=2
LR=2e-4
BATCH_SIZE=4
GRAD_ACCUM=8
SEED=42

echo ""
echo "Configuration:"
echo "  Train data: $TRAIN_DATA"
echo "  Val data: $VAL_DATA"
echo "  Output: $OUTPUT_DIR"
echo "  Model: $MODEL_PATH"
echo "  LoRA rank: $LORA_RANK"
echo "  Epochs: $EPOCHS"
echo "  Learning rate: $LR"
echo "  Batch size: $BATCH_SIZE"
echo "  Gradient accumulation: $GRAD_ACCUM"
echo ""

# Check data exists
if [ ! -f "$TRAIN_DATA" ]; then
    echo "❌ Training data not found: $TRAIN_DATA"
    exit 1
fi

if [ ! -f "$VAL_DATA" ]; then
    echo "❌ Validation data not found: $VAL_DATA"
    exit 1
fi

# Check model exists
if [ ! -d "$MODEL_PATH" ]; then
    echo "❌ Model not found: $MODEL_PATH"
    exit 1
fi

echo "✅ All prerequisites checked"
echo ""

# Count samples
TRAIN_SAMPLES=$(wc -l < "$TRAIN_DATA")
VAL_SAMPLES=$(wc -l < "$VAL_DATA")
echo "Dataset sizes:"
echo "  Train: $TRAIN_SAMPLES lines"
echo "  Val: $VAL_SAMPLES lines"
echo ""

# Estimate training time
STEPS_PER_EPOCH=$((TRAIN_SAMPLES / BATCH_SIZE / GRAD_ACCUM))
TOTAL_STEPS=$((STEPS_PER_EPOCH * EPOCHS))
echo "Training estimates:"
echo "  Steps per epoch: ~$STEPS_PER_EPOCH"
echo "  Total steps: ~$TOTAL_STEPS"
echo "  Estimated time: ~30-60 minutes (on A100)"
echo ""

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Save configuration
cat > "$OUTPUT_DIR/config.json" <<EOF
{
  "train_data": "$TRAIN_DATA",
  "val_data": "$VAL_DATA",
  "model_path": "$MODEL_PATH",
  "lora_rank": $LORA_RANK,
  "epochs": $EPOCHS,
  "lr": $LR,
  "batch_size": $BATCH_SIZE,
  "grad_accum": $GRAD_ACCUM,
  "seed": $SEED,
  "started_at": "$(date -Iseconds)"
}
EOF

echo "Configuration saved to $OUTPUT_DIR/config.json"
echo ""

# Note about PyTorch version
echo "⚠️  NOTE: Current PyTorch version (2.3.0a0) is too old for transformers 5.5.0"
echo "   Training requires PyTorch >= 2.4"
echo ""
echo "Options:"
echo "  1. Upgrade PyTorch: pip install torch>=2.4"
echo "  2. Use conda environment with compatible versions"
echo "  3. Run on a different machine with proper setup"
echo ""

# Uncomment to actually run training (when PyTorch is fixed)
# python recover_agent/scripts/run_m2_train_sft.py \
#     --train_data "$TRAIN_DATA" \
#     --val_data "$VAL_DATA" \
#     --output_dir "$OUTPUT_DIR" \
#     --model_path "$MODEL_PATH" \
#     --lora_rank $LORA_RANK \
#     --epochs $EPOCHS \
#     --lr $LR \
#     --batch_size $BATCH_SIZE \
#     --grad_accum $GRAD_ACCUM \
#     --seed $SEED

echo "=========================================="
echo "Setup complete. Ready to train when PyTorch is upgraded."
echo "=========================================="
