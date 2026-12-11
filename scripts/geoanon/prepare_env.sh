#!/usr/bin/env bash
set -euo pipefail
source scripts/geoanon/environment.sh
assets=/root/autodl-tmp/geoanon
/root/miniconda3/bin/python -m venv --system-site-packages "$assets/env"
"$assets/env/bin/python" -m pip install -r scripts/geoanon/requirements.txt
"$assets/env/bin/python" scripts/geoanon/prepare_native.py
# The upstream parser initializes its backbone from this exact filename before loading 79999_iter.
mkdir -p "$TORCH_HOME/hub/checkpoints"
if [[ ! -e "$TORCH_HOME/hub/checkpoints/resnet18-5c106cde.pth" ]]; then
    ln -s "$assets/adapter/third_party/resnet18-5c106cde.pth" "$TORCH_HOME/hub/checkpoints/"
fi
