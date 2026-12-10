#!/usr/bin/env bash
# Run from the remote repository in screen; all artifacts stay on persistent storage.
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
REPORT=outputs/reports/val/controlnet_v1
IMAGES=outputs/val/anonymized/controlnet_v1

if [[ "${1:-}" == "--resume-baseline" ]]; then
  "$PYTHON" scripts/eval/audit_controlnet_val.py resume
  missing=$("$PYTHON" - <<'PY'
from pathlib import Path
from facial_recog.models.anonymizer.controlnet import strength_run_name
root = Path("outputs/val/anonymized/controlnet_v1")
print(" ".join(str(s) for s in (0, .25, .5, .75, 1)
               if not (root / strength_run_name(s) / "manifest.json").exists()))
PY
  )
else
  "$PYTHON" scripts/eval/audit_controlnet_val.py preflight
  missing="0 0.25 0.5 0.75 1"
fi
if [[ -n "$missing" ]]; then
  read -r -a missing_strengths <<< "$missing"
  "$PYTHON" -m facial_recog.cli.generate_controlnet \
  --config configs/anonymizer/controlnet_v1.yaml --split val \
  --checkpoint checkpoints/anonymizer/controlnet_v1/best \
  --output "$IMAGES" --batch-size 8 --workers 8 --strengths "${missing_strengths[@]}"
fi

evaluate_phase() {
  local phase="$1"
  "$PYTHON" -m facial_recog.cli.eval_joint \
    --config "configs/eval/joint_controlnet_val_${phase}.yaml" \
    --predictions "$REPORT/$phase/joint.npz"
  "$PYTHON" -m facial_recog.cli.eval_au \
    --config "configs/eval/joint_controlnet_val_${phase}.yaml" \
    --output "$REPORT/$phase/au.json" --batch-size 96 --workers 8 \
    --reference-report outputs/reports/val/cgan_paired/pins_au_comparison.json \
    --reference-arrays outputs/reports/val/cgan_paired/paired_predictions.npz
  "$PYTHON" -m facial_recog.cli.eval_quality \
    --config "configs/eval/quality_controlnet_val_${phase}.yaml"
  "$PYTHON" scripts/eval/audit_controlnet_val.py "$phase"
}

evaluate_phase baseline
"$PYTHON" -m facial_recog.cli.generate_controlnet \
  --config configs/anonymizer/controlnet_v1.yaml --split val \
  --checkpoint checkpoints/anonymizer/controlnet_v1/best \
  --output "$IMAGES" --batch-size 8 --workers 8 \
  --strengths 0.6 0.65 0.7 0.8 0.85 0.9 0.95
evaluate_phase dense_band
