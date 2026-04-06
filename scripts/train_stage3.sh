#!/bin/bash
# Stage 3: GRPO Reinforcement Learning
set -e

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
source "$PROJECT_DIR/scripts/setup_env.sh"
cd "$PROJECT_DIR"

MLLM_PATH="/mnt/data_from_server1/siqizhu4/lhy/models/Qwen3.5-9B"
SIB_CKPT="output/stage2/best/sib.safetensors"
LORA_CKPT="output/stage2/best/mllm_lora"
DATA_PATH="data/spatial_qa.jsonl"
IMAGE_DIR="data/images"
FEATURE_DIR="data/features"
OUTPUT_DIR="output/stage3"

$PYTHON -m src.training.trainer_stage3 \
    --mllm_path "$MLLM_PATH" \
    --sib_checkpoint "$SIB_CKPT" \
    --lora_checkpoint "$LORA_CKPT" \
    --data_path "$DATA_PATH" \
    --image_dir "$IMAGE_DIR" \
    --feature_dir "$FEATURE_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --group_size 4 \
    --lr 1e-5 \
    --lora_rank 64

echo "Stage 3 training complete."
