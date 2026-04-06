#!/bin/bash
# Stage 2: Joint Fine-tuning (SFT + Alignment Loss)
set -e

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
source "$PROJECT_DIR/scripts/setup_env.sh"
cd "$PROJECT_DIR"

MLLM_PATH="/mnt/data_from_server1/siqizhu4/lhy/models/Qwen3.5-9B"
SIB_CKPT="output/stage1/best/sib.safetensors"
DATA_PATH="data/spatial_qa.jsonl"
IMAGE_DIR="data/images"
FEATURE_DIR="data/features"
OUTPUT_DIR="output/stage2"

$PYTHON -m src.training.trainer_stage2 \
    --mllm_path "$MLLM_PATH" \
    --sib_checkpoint "$SIB_CKPT" \
    --data_path "$DATA_PATH" \
    --image_dir "$IMAGE_DIR" \
    --feature_dir "$FEATURE_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --epochs 3 \
    --batch_size 2 \
    --lr 2e-5 \
    --sib_lr 1e-4 \
    --alpha_ce 1.0 \
    --beta_align 0.1 \
    --lora_rank 64 \
    --n_queries 64 \
    --n_rounds 4

echo "Stage 2 training complete."
