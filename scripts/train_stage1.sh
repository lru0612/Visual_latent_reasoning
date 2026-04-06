#!/bin/bash
# Stage 1: Spatial Alignment Pre-training
set -e

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
source "$PROJECT_DIR/scripts/setup_env.sh"
cd "$PROJECT_DIR"

MLLM_PATH="/mnt/data_from_server1/siqizhu4/lhy/models/Qwen3.5-9B"
IMAGE_DIR="data/images"
FEATURE_DIR="data/features"
OUTPUT_DIR="output/stage1"

$PYTHON -m src.training.trainer_stage1 \
    --mllm_path "$MLLM_PATH" \
    --image_dir "$IMAGE_DIR" \
    --feature_dir "$FEATURE_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --epochs 3 \
    --batch_size 4 \
    --lr 1e-4 \
    --n_queries 64 \
    --n_rounds 4

echo "Stage 1 training complete."
