#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/root/autodl-tmp/.cache/huggingface
export TORCH_HOME=/root/autodl-tmp/.cache/torch
export PIP_CACHE_DIR=/root/autodl-tmp/.cache/pip
export XDG_CACHE_HOME=/root/autodl-tmp/.cache/xdg
export TMPDIR=/root/autodl-tmp/tmp
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
py=/root/miniconda3/bin/python
report=outputs/reports/val/controlnet_organs512_subset384
assets=/root/autodl-tmp/m3_external_assets
out=outputs/val/anonymized/controlnet_organs512_subset384
test ! -e "$report"
test ! -e "$out"
"$py" scripts/eval/external/controlnet_subset384.py select
"$py" -m facial_recog.cli.generate_controlnet --config configs/anonymizer/controlnet_organs512.yaml \
    --selection "$report/selection.json" --output "$out" --split val --batch-size 8 \
    --strengths 0.9 0.95 1.0
"$py" -m facial_recog.cli.eval_joint --config configs/eval/joint_controlnet_organs512_subset384.yaml \
    --selection "$report/selection.json" --predictions "$report/joint.npz"
export PYTHONPATH="$PWD/src:$assets/vendor_v2:$assets/timm0916"
"$py" scripts/eval/external/controlnet_subset384.py score
