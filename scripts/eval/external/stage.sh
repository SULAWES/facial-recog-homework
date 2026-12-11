#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/root/autodl-tmp/.cache/huggingface
export TORCH_HOME=/root/autodl-tmp/.cache/torch
export PIP_CACHE_DIR=/root/autodl-tmp/.cache/pip
export XDG_CACHE_HOME=/root/autodl-tmp/.cache/xdg
export TMPDIR=/root/autodl-tmp/tmp
assets=/root/autodl-tmp/m3_external_assets
export PYTHONPATH="$PWD/src:$assets/vendor_v2:$assets/timm0916"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec /root/miniconda3/bin/python -u scripts/eval/external/run.py "$@"
