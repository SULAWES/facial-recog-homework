#!/usr/bin/env bash
set -euo pipefail
umask 077
test "$(pwd -P)" = /root/autodl-tmp/facial-m2
test "$(git rev-parse --show-toplevel)" = "$(pwd -P)"
test "$(git branch --show-current)" = codex/geoanon
git status -sb
git rev-parse HEAD
source scripts/geoanon/environment.sh
export PATH="/root/miniconda3/bin:$PATH" PYTHONPATH="$PWD/src:$PWD"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
for d in data/processed checkpoints/anonymizer outputs/logs outputs/reports/val outputs/val/anonymized; do
    test "$(realpath -m "$d/liveportrait_anon")" = "$PWD/$d/liveportrait_anon"
done
case "${1:?choose a stage}" in
    bplus|pool|cache|render) ;;
    train)
        if [[ "${2:-}" != smoke ]]; then test -z "$(git status --porcelain)"; fi ;;
    score)
        assets=/root/autodl-tmp/m3_external_assets
        export PYTHONPATH="$PYTHONPATH:$assets/vendor_v2:$assets/timm0916" ;;
    *) exit 2 ;;
esac
module=scripts.portrait_val.anon.$1
shift
python - "$module" <<'PY'
import importlib, sys
from pathlib import Path
root = Path.cwd()
print(sys.executable, root)
names = ["facial_recog", "facial_recog.core.config", "facial_recog.preprocessing.face_geometry",
         "scripts.portrait_val.anon.fusion", sys.argv[1]]
if sys.argv[1].endswith(".train"):
    names += ["facial_recog.datasets.anonymizer", "facial_recog.models.anonymizer.au",
              "facial_recog.models.anonymizer.cgan", "scripts.portrait_val.adapter",
              "scripts.portrait_val.anon.cache", "scripts.portrait_val.anon.motion",
              "scripts.portrait_val.anon.objective", "scripts.portrait_val.anon.teachers",
              "scripts.portrait_val.anon.pool", "scripts.portrait_val.anon.content",
              "facial_recog.preprocessing.splits"]
for name in names:
    p = Path(importlib.import_module(name).__file__).resolve(strict=True)
    print(name, p)
    expected = (root if name.startswith("scripts.") else root / "src").joinpath(*name.split("."))
    if p not in (expected.with_suffix(".py"), expected / "__init__.py"):
        raise SystemExit("Wrong source tree")
PY
exec python -u -m "$module" "$@"
