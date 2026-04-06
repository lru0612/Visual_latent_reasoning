#!/bin/bash
# Environment setup: adds the correct Python path and avoids .local conflicts
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$(cd "$(dirname "$0")/.." && pwd)"
# Use conda opsdc environment
export PYTHON="/home/luhongyu/.conda/envs/opsdc/bin/python"
# Avoid .local torch conflicts
export PYTHONNOUSERSITE=1
