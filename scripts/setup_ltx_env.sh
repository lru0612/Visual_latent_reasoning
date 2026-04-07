#!/usr/bin/env bash
# scripts/setup_ltx_env.sh
#
# Portable bootstrap for the Stage 0 (LTX-2.3 video diffusion) execution
# environment. Designed to be re-runnable on a fresh server without manual
# intervention.
#
# Layout it produces:
#   $LTX_ROOT/                  ← cloned Lightricks/LTX-2 monorepo
#   $LTX_ROOT/.venv/            ← uv-managed Python venv with ltx-core etc.
#   $MODEL_DIR/*.safetensors    ← LTX-2.3 weights (verified, downloaded if missing)
#
# Minimum host requirements:
#   - Linux x86_64
#   - CUDA 12.4+ (LTX recommends torch 2.7 cu124)
#   - ~80 GB free disk for venv + 22B distilled checkpoint
#   - ~48 GB GPU vram for 22B distilled inference (less for re-quant)
#
# Usage:
#   bash scripts/setup_ltx_env.sh                  # use defaults
#   LTX_ROOT=/data/ltx2 bash scripts/setup_ltx_env.sh
#
set -euo pipefail

# ---------------------------------------------------------------------------
# Tunable inputs
# ---------------------------------------------------------------------------
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LTX_ROOT="${LTX_ROOT:-${PROJECT_DIR}/third_party/LTX-2}"
LTX_VENV="${LTX_VENV:-${LTX_ROOT}/.venv}"
MODEL_DIR="${MODEL_DIR:-/mnt/data_from_server1/siqizhu4/lhy/models/LTX-2.3}"
CONDA_ENV="${CONDA_ENV:-opsdc}"
LTX_REPO_URL="${LTX_REPO_URL:-https://github.com/Lightricks/LTX-2.git}"
REQUIRED_CKPTS=(
  "ltx-2.3-22b-distilled.safetensors"
)

color() { printf "\033[1;%dm%s\033[0m\n" "$1" "$2"; }
info()  { color 34 "[setup-ltx] $*"; }
warn()  { color 33 "[setup-ltx WARN] $*"; }
fail()  { color 31 "[setup-ltx FAIL] $*"; exit 1; }

# ---------------------------------------------------------------------------
# 1. uv (Astral) — used by Lightricks for the LTX-2 monorepo
# ---------------------------------------------------------------------------
if ! command -v uv >/dev/null 2>&1; then
  info "uv not found, installing into ~/.local/bin"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${PATH}"
fi
command -v uv >/dev/null 2>&1 || fail "uv installation did not place uv on PATH; add ~/.local/bin to PATH and retry."
info "uv: $(uv --version)"

# ---------------------------------------------------------------------------
# 2. Clone the LTX-2 monorepo (Lightricks does NOT yet ship LTX-2.3 in
#    diffusers, so we need ltx-core directly)
# ---------------------------------------------------------------------------
if [ ! -d "${LTX_ROOT}/.git" ]; then
  info "Cloning ${LTX_REPO_URL} → ${LTX_ROOT}"
  mkdir -p "$(dirname "${LTX_ROOT}")"
  git clone --depth 1 "${LTX_REPO_URL}" "${LTX_ROOT}"
else
  info "LTX-2 repo already present at ${LTX_ROOT}"
fi

# ---------------------------------------------------------------------------
# 3. uv sync — creates ${LTX_ROOT}/.venv with ltx-core, ltx-pipelines, etc.
# ---------------------------------------------------------------------------
info "Running uv sync (this can take a while on first run)…"
(
  cd "${LTX_ROOT}"
  uv sync
)
[ -x "${LTX_VENV}/bin/python" ] || fail "uv sync did not produce ${LTX_VENV}/bin/python"
info "LTX venv ready at ${LTX_VENV}"

# ---------------------------------------------------------------------------
# 4. Smoke-import ltx_core to verify the install
# ---------------------------------------------------------------------------
"${LTX_VENV}/bin/python" - <<'PY' || fail "Failed to import ltx_core after uv sync. Check ${LTX_ROOT}/uv.lock and CUDA toolchain."
import importlib, sys
for mod in ("ltx_core", "ltx_pipelines"):
    try:
        importlib.import_module(mod)
        print(f"  ok: import {mod}")
    except Exception as e:
        print(f"  warn: import {mod} → {e}", file=sys.stderr)
PY

# ---------------------------------------------------------------------------
# 5. Verify LTX-2.3 weights are present (download via huggingface-cli if not)
# ---------------------------------------------------------------------------
mkdir -p "${MODEL_DIR}"
missing=()
for f in "${REQUIRED_CKPTS[@]}"; do
  if [ ! -f "${MODEL_DIR}/${f}" ]; then
    missing+=("${f}")
  fi
done

if [ "${#missing[@]}" -gt 0 ]; then
  warn "Missing weights in ${MODEL_DIR}: ${missing[*]}"
  if "${LTX_VENV}/bin/python" -c "import huggingface_hub" 2>/dev/null; then
    info "Attempting huggingface-hub download (you may need 'huggingface-cli login' first)…"
    for f in "${missing[@]}"; do
      "${LTX_VENV}/bin/python" -m huggingface_hub.commands.huggingface_cli \
        download Lightricks/LTX-2.3 "${f}" --local-dir "${MODEL_DIR}" || \
        fail "Could not download ${f}. Run 'huggingface-cli login' and re-run this script."
    done
  else
    fail "huggingface_hub is not available in the LTX venv; install it or copy the weights manually."
  fi
fi
info "All required LTX-2.3 weights verified in ${MODEL_DIR}"

# ---------------------------------------------------------------------------
# 6. Sanity-check the training-side conda env (for the captioner half of
#    Stage 0 — Qwen3.5-9B runs in opsdc, LTX runs in the uv venv)
# ---------------------------------------------------------------------------
if command -v conda >/dev/null 2>&1; then
  if conda env list | awk '{print $1}' | grep -qx "${CONDA_ENV}"; then
    info "Conda env ${CONDA_ENV} present (used for the Qwen captioner)."
  else
    warn "Conda env ${CONDA_ENV} not found. The captioner step in Stage 0 will not run until it exists."
  fi
else
  warn "conda not found on PATH. The Qwen captioner half of Stage 0 still needs a Python with transformers ≥4.50."
fi

# ---------------------------------------------------------------------------
# 7. Persist a tiny env file the rest of the code can source
# ---------------------------------------------------------------------------
cat > "${PROJECT_DIR}/scripts/.ltx_env" <<EOF
# Auto-generated by setup_ltx_env.sh — do not edit by hand
export LTX_ROOT="${LTX_ROOT}"
export LTX_VENV="${LTX_VENV}"
export LTX_PYTHON="${LTX_VENV}/bin/python"
export MODEL_DIR="${MODEL_DIR}"
EOF
info "Wrote scripts/.ltx_env (source it before running Stage 0)"

info "Done. Next: bash scripts/generate_teacher_videos.sh"
