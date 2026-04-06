#!/bin/bash
set -e

MODEL_DIR="/mnt/data_from_server1/siqizhu4/lhy/models"
PYTHON="/home/luhongyu/.conda/envs/opsdc/bin/python"

echo "=== Downloading Qwen3.5-9B ==="
$PYTHON -c "
from huggingface_hub import snapshot_download
snapshot_download(
    'Qwen/Qwen3.5-9B',
    local_dir='${MODEL_DIR}/Qwen3.5-9B',
    resume_download=True,
)
print('Qwen3.5-9B download complete.')
"

echo "=== Downloading LTX-2.3 ==="
$PYTHON -c "
from huggingface_hub import snapshot_download
snapshot_download(
    'Lightricks/LTX-2.3',
    local_dir='${MODEL_DIR}/LTX-2.3',
    resume_download=True,
)
print('LTX-2.3 download complete.')
"

echo "=== All downloads complete ==="
