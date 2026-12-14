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
report=outputs/reports/val/geoanon_guided384
for p in "$report" outputs/val/anonymized/geoanon_guided384 outputs/logs/guided384; do
    test "$(realpath -m "$p")" = "$PWD/$p"
done
case "${1:?ten, rest, evaluate or gallery}" in
    ten|rest)
        test ! -e "$report/frozen.json"
        py=/root/autodl-tmp/geoanon/env/bin/python
        cmd=(scripts.portrait_val.guided384 "$1") ;;
    evaluate|gallery)
        test -s "$report/frozen.json"
        assets=/root/autodl-tmp/m3_external_assets
        export PYTHONPATH="$PWD/src:$PWD:$assets/vendor_v2:$assets/timm0916"
        py=/root/miniconda3/bin/python
        cmd=(scripts.portrait_val.score_guided384)
        if [[ "$1" == gallery ]]; then cmd=(scripts.portrait_val.gallery_guided384); fi ;;
    *) exit 2 ;;
esac
"$py" - "${cmd[0]}" <<'PY'
from pathlib import Path
import importlib, sys
root = Path.cwd()
print(sys.executable, root)
for name in ("facial_recog", "facial_recog.core.config", "facial_recog.preprocessing.face_geometry",
             "facial_recog.models.anonymizer.geoanon", "scripts.portrait_val.direct384",
             "scripts.portrait_val.guided384", sys.argv[1]):
    p = Path(importlib.import_module(name).__file__).resolve(strict=True)
    print(name, p)
    if not p.is_relative_to(root / ("scripts" if name.startswith("scripts.") else "src/facial_recog")):
        raise SystemExit("Wrong source tree")
PY
exec "$py" -u -m "${cmd[@]}"
