#!/usr/bin/env bash
# Run on the compute host after the three training epochs have completed.
set -euo pipefail
export HF_HOME=/root/autodl-tmp/.cache/huggingface
export TORCH_HOME=/root/autodl-tmp/.cache/torch
export PIP_CACHE_DIR=/root/autodl-tmp/.cache/pip
export XDG_CACHE_HOME=/root/autodl-tmp/.cache/xdg
export TMPDIR=/root/autodl-tmp/tmp
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
py=/root/miniconda3/bin/python
config=configs/anonymizer/controlnet_organs512.yaml
report=outputs/reports/val/controlnet_organs512
"$py" - <<'PY'
import json
import math
import re
from pathlib import Path

import torch

folder = Path("checkpoints/anonymizer/controlnet_organs512")
history = Path("outputs/logs/controlnet_organs512_train.log").read_text()
epochs = re.findall(r"controlnet epoch=(\d+)/3 train=([\d.]+) validation=([\d.]+)", history)
if [int(e) for e, _, _ in epochs] != [1, 2, 3]:
    raise ValueError("Incomplete three-epoch training history")
best_loss = min(float(v) for _, _, v in epochs)
for name in ("best", "last"):
    checkpoint = folder / name
    if not (checkpoint / "controlnet/diffusion_pytorch_model.safetensors").stat().st_size:
        raise ValueError(f"Empty {name} model")
    meta = json.loads((checkpoint / "metadata.json").read_text())
    epoch = meta["epoch"]
    if not (0 <= epoch < 3 and meta["effective_batch_size"] == 32
            and meta["global_step"] == (epoch + 1) * (meta["train_samples"] // 32)
            and math.isclose(meta["best_validation_loss"], best_loss, abs_tol=5.1e-7)):
        raise ValueError(f"Inconsistent {name} checkpoint metadata")
    if name == "best" and meta["validation_loss"] != meta["best_validation_loss"]:
        raise ValueError("Best weights differ from the minimum validation loss")
state = torch.load(folder / "last/training_state.pt", map_location="meta", weights_only=True)
if meta["epoch"] != 2 or state["epoch"] != 2 or state["global_step"] != meta["global_step"]:
    raise ValueError("Last checkpoint has incomplete training progress")
print("Verified three fresh epochs, best/last weights and final optimizer step", flush=True)
PY
"$py" -m facial_recog.cli.generate_controlnet --config "$config" --split val --batch-size 8
"$py" -m facial_recog.cli.eval_joint --config configs/eval/joint_controlnet_organs512.yaml \
    --predictions "$report/joint.npz"
assets=/root/autodl-tmp/m3_external_assets
export PYTHONPATH="$PWD/src:$assets/vendor_v2:$assets/timm0916"
"$py" scripts/eval/external/controlnet_organs512.py
