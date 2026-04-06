#!/bin/bash
# Stage 0: Extract spatial features from LTX-2.3
set -e

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
source "$PROJECT_DIR/scripts/setup_env.sh"

MODEL_PATH="/mnt/data_from_server1/siqizhu4/lhy/models/LTX-2.3"
IMAGE_DIR="${PROJECT_DIR}/data/images"
OUTPUT_DIR="${PROJECT_DIR}/data/features"

# Single-timestep extraction (default: t=0, layer 24)
$PYTHON -m src.utils.feature_extraction \
    --model_path "$MODEL_PATH" \
    --image_dir "$IMAGE_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --layers 24 \
    --timesteps 0.0

# Uncomment for flow-guided multi-timestep extraction:
# $PYTHON -m src.utils.feature_extraction \
#     --model_path "$MODEL_PATH" \
#     --image_dir "$IMAGE_DIR" \
#     --output_dir "$OUTPUT_DIR" \
#     --layers 24 \
#     --timesteps 0.0 0.3 0.7 1.0

echo "Feature extraction complete."
