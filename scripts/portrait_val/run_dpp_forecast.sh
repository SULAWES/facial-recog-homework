#!/usr/bin/env bash
# Fit and validate the optional source-to-proxy ridge model on Train data only.
set -euo pipefail
umask 077
test "$(pwd -P)" = /root/autodl-tmp/facial-m2
test "$(git rev-parse --show-toplevel)" = "$(pwd -P)"
test "$(git branch --show-current)" = codex/geoanon
test -z "$(git status --porcelain)"
test "$#" -eq 1
git rev-parse HEAD
git status -sb
source scripts/geoanon/environment.sh
export PATH="/root/miniconda3/bin:$PATH" PYTHONPATH="$PWD/src:$PWD"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=""
for folder in data/processed checkpoints/anonymizer outputs/logs; do
    test "$(realpath -m "$folder/liveportrait_anon")" = "$PWD/$folder/liveportrait_anon"
done
python - <<'PY'
import importlib
from pathlib import Path
import sys

root = Path.cwd().resolve(strict=True)
print("Predictor interpreter", sys.executable, root)
for module in (
    "facial_recog", "facial_recog.core.config", "facial_recog.models.anonymizer.cgan",
    "facial_recog.preprocessing.face_geometry", "scripts.portrait_val.anon.partners",
    "scripts.portrait_val.anon.train", "scripts.portrait_val.dpp.bank",
    "scripts.portrait_val.dpp.priors", "scripts.portrait_val.dpp.forecast",
):
    real = Path(importlib.import_module(module).__file__).resolve(strict=True)
    print(module, real)
    expected = (root if module.startswith("scripts.") else root / "src").joinpath(*module.split("."))
    if real not in (expected.with_suffix(".py"), expected / "__init__.py"):
        raise SystemExit("Wrong source tree")
PY
exec python -u -m scripts.portrait_val.dpp.forecast "$1"
