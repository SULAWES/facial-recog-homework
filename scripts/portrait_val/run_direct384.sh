#!/usr/bin/env bash
set -euo pipefail
test "$(pwd -P)" = /root/autodl-tmp/facial-m2
test "$(git rev-parse --show-toplevel)" = "$(pwd -P)"
test "$(git branch --show-current)" = codex/geoanon
git status -sb
git rev-parse HEAD
export PATH="/root/miniconda3/bin:$PATH" PYTHONPATH="$PWD/src:$PWD"
source scripts/geoanon/environment.sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
report=outputs/reports/val/portrait_val384_direct
images=outputs/val/anonymized/portrait_val384_direct
for p in "$report" "$images" outputs/logs/direct384; do
    test "$(realpath -m "$p")" = "$PWD/$p"
done
python - <<'PY'
from pathlib import Path
import importlib, sys
root = Path.cwd()
print(sys.executable, root)
for name in ("facial_recog", "facial_recog.preprocessing.face_geometry",
             "scripts.portrait_val.direct_composite", "scripts.portrait_val.direct384"):
    p = Path(importlib.import_module(name).__file__).resolve(strict=True)
    print(name, p)
    if not p.is_relative_to(root / ("scripts" if name.startswith("scripts.") else "src")):
        raise SystemExit("Wrong source tree")
PY

case "${1:?ten, rest or evaluate}" in
    ten|rest)
        test ! -e "$report/frozen.json"
        python -u -m scripts.portrait_val.direct384 "$1" ;;
    evaluate)
        test -s "$report/frozen.json"
        assets=/root/autodl-tmp/m3_external_assets
        export PYTHONPATH="$PWD/src:$PWD:$assets/vendor_v2:$assets/timm0916"
        python -u -m scripts.portrait_val.score_direct384 ;;
    *) exit 2 ;;
esac
