#!/usr/bin/env bash
# scripts/generate_teacher_videos.sh
#
# Stage 0 entry point. Two passes:
#   (1) Captioner pass — runs in the training conda env (Qwen3.5-9B).
#       Writes data/captions/<id>.json
#   (2) LTX pass — runs in the uv venv from setup_ltx_env.sh.
#       Reads captions, generates I2V with hooks, writes
#       data/features/<id>.npz with feat_t1.0 / feat_t0.5 / feat_t0.0.
#
# Usage:
#   bash scripts/generate_teacher_videos.sh
#   bash scripts/generate_teacher_videos.sh --smoke_test data/images/sample_0000.png
#
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
source "${PROJECT_DIR}/scripts/setup_env.sh"

LTX_ENV_FILE="${PROJECT_DIR}/scripts/.ltx_env"
if [ ! -f "${LTX_ENV_FILE}" ]; then
  echo "[stage0] scripts/.ltx_env not found. Run scripts/setup_ltx_env.sh first." >&2
  exit 1
fi
# shellcheck disable=SC1090
source "${LTX_ENV_FILE}"

IMAGE_DIR="${PROJECT_DIR}/data/images"
CAPTION_DIR="${PROJECT_DIR}/data/captions"
FEATURE_DIR="${PROJECT_DIR}/data/features"
QWEN_PATH="${QWEN_PATH:-/mnt/data_from_server1/siqizhu4/lhy/models/Qwen3.5-9B}"
LTX_CKPT="${LTX_CKPT:-ltx-2.3-22b-distilled.safetensors}"

mkdir -p "${CAPTION_DIR}" "${FEATURE_DIR}"

# ---------------------------------------------------------------------------
# Single-image smoke test branch
# ---------------------------------------------------------------------------
if [ "${1:-}" = "--smoke_test" ]; then
  SMOKE_IMG="${2:?--smoke_test requires an image path}"
  echo "[stage0] Smoke test on ${SMOKE_IMG}"

  echo "[stage0] (1/2) caption pass (conda env)…"
  $PYTHON -m src.utils.feature_extraction \
    --image_dir "${IMAGE_DIR}" \
    --caption_cache "${CAPTION_DIR}" \
    --feature_cache "${FEATURE_DIR}" \
    --qwen_path "${QWEN_PATH}" \
    --ltx_model_dir "${MODEL_DIR}" \
    --ltx_checkpoint "${LTX_CKPT}" \
    --skip_ltx \
    --smoke_test "${SMOKE_IMG}"

  echo "[stage0] (2/2) LTX hook pass (uv venv)…"
  "${LTX_PYTHON}" -m src.utils.feature_extraction \
    --image_dir "${IMAGE_DIR}" \
    --caption_cache "${CAPTION_DIR}" \
    --feature_cache "${FEATURE_DIR}" \
    --ltx_model_dir "${MODEL_DIR}" \
    --ltx_checkpoint "${LTX_CKPT}" \
    --skip_caption \
    --smoke_test "${SMOKE_IMG}"

  echo "[stage0] Smoke test done. Cache:"
  ls -lh "${CAPTION_DIR}" "${FEATURE_DIR}" || true
  exit 0
fi

# ---------------------------------------------------------------------------
# Full directory pass
# ---------------------------------------------------------------------------
echo "[stage0] (1/2) Captioning all images in ${IMAGE_DIR}…"
$PYTHON -m src.utils.feature_extraction \
  --image_dir "${IMAGE_DIR}" \
  --caption_cache "${CAPTION_DIR}" \
  --feature_cache "${FEATURE_DIR}" \
  --qwen_path "${QWEN_PATH}" \
  --ltx_model_dir "${MODEL_DIR}" \
  --ltx_checkpoint "${LTX_CKPT}" \
  --skip_ltx

echo "[stage0] (2/2) Running LTX I2V + DiT hook pass…"
PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH:-}" "${LTX_PYTHON}" -m src.utils.feature_extraction \
  --image_dir "${IMAGE_DIR}" \
  --caption_cache "${CAPTION_DIR}" \
  --feature_cache "${FEATURE_DIR}" \
  --ltx_model_dir "${MODEL_DIR}" \
  --ltx_checkpoint "${LTX_CKPT}" \
  --skip_caption

echo "[stage0] Done. Cache contents:"
ls "${CAPTION_DIR}" | wc -l | xargs -I{} echo "  captions: {} files"
ls "${FEATURE_DIR}" | wc -l | xargs -I{} echo "  features: {} files"
