#!/bin/bash
# Evaluation on spatial reasoning benchmarks
set -e

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
source "$PROJECT_DIR/scripts/setup_env.sh"
cd "$PROJECT_DIR"

MLLM_PATH="/mnt/data_from_server1/siqizhu4/lhy/models/Qwen3.5-9B"
SIB_CKPT="${1:-output/stage3/final/sib.safetensors}"
LORA_CKPT="${2:-output/stage3/final/mllm_lora}"

# MindCube evaluation
if [ -f "data/eval/mindcube.jsonl" ]; then
    echo "=== Evaluating on MindCube ==="
    $PYTHON eval/evaluate.py \
        --mllm_path "$MLLM_PATH" \
        --sib_checkpoint "$SIB_CKPT" \
        --lora_checkpoint "$LORA_CKPT" \
        --data_path "data/eval/mindcube.jsonl" \
        --image_dir "data/eval/mindcube_images" \
        --output_path "eval_results/mindcube.json"
fi

# VSI-Bench evaluation
if [ -f "data/eval/vsi_bench.jsonl" ]; then
    echo "=== Evaluating on VSI-Bench ==="
    $PYTHON eval/evaluate.py \
        --mllm_path "$MLLM_PATH" \
        --sib_checkpoint "$SIB_CKPT" \
        --lora_checkpoint "$LORA_CKPT" \
        --data_path "data/eval/vsi_bench.jsonl" \
        --image_dir "data/eval/vsi_images" \
        --output_path "eval_results/vsi_bench.json"
fi

# Ego3D evaluation
if [ -f "data/eval/ego3d.jsonl" ]; then
    echo "=== Evaluating on Ego3D-Bench ==="
    $PYTHON eval/evaluate.py \
        --mllm_path "$MLLM_PATH" \
        --sib_checkpoint "$SIB_CKPT" \
        --lora_checkpoint "$LORA_CKPT" \
        --data_path "data/eval/ego3d.jsonl" \
        --image_dir "data/eval/ego3d_images" \
        --output_path "eval_results/ego3d.json"
fi

echo "=== All evaluations complete ==="
echo "Results saved in eval_results/"
