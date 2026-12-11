#!/usr/bin/env bash
# Run from the remote repository in screen; baseline and checkpoints are read-only.
set -euo pipefail
export HF_HOME=/root/autodl-tmp/.cache/huggingface
export TORCH_HOME=/root/autodl-tmp/.cache/torch
export PIP_CACHE_DIR=/root/autodl-tmp/.cache/pip
export XDG_CACHE_HOME=/root/autodl-tmp/.cache/xdg
export TMPDIR=/root/autodl-tmp/tmp
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYTHONUNBUFFERED=1
PYTHON=/root/miniconda3/bin/python
REPORT=outputs/reports/val/controlnet_sampling
"$PYTHON" scripts/eval/audit_controlnet_sampling.py preflight
for variant in negative prompt_negative cfg2 cfg4p5 end0p75 align_color; do
  "$PYTHON" -m facial_recog.cli.generate_controlnet \
    --config "configs/anonymizer/controlnet_sampling_${variant}.yaml" \
    --checkpoint checkpoints/anonymizer/controlnet_v1/best --split val \
    --batch-size 8 --workers 8
  "$PYTHON" -m facial_recog.cli.eval_joint \
    --config "configs/eval/joint_controlnet_sampling_${variant}.yaml" \
    --predictions "$REPORT/$variant/joint.npz"
  "$PYTHON" -m facial_recog.cli.eval_au \
    --config "configs/eval/joint_controlnet_sampling_${variant}.yaml" \
    --output "$REPORT/$variant/au.json" --batch-size 96 --workers 8 \
    --reference-report outputs/reports/val/cgan_paired/pins_au_comparison.json \
    --reference-arrays outputs/reports/val/cgan_paired/paired_predictions.npz
done
"$PYTHON" -m facial_recog.cli.eval_quality --config configs/eval/quality_controlnet_sampling.yaml
"$PYTHON" scripts/eval/audit_controlnet_sampling.py complete
