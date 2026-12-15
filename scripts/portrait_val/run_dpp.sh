#!/usr/bin/env bash
# Use inside a dedicated, logged screen on the compute host.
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
for dir in data/processed checkpoints/anonymizer outputs/logs outputs/reports/val outputs/val/anonymized; do
    test "$(realpath -m "$dir/liveportrait_anon")" = "$PWD/$dir/liveportrait_anon"
done
case "${1:?choose a stage}" in
    fit)
        test -z "$(git status --porcelain)"
        test -s checkpoints/anonymizer/liveportrait_anon/model_clean/complete.json
        test -s checkpoints/anonymizer/liveportrait_anon/dpp_mesh/complete.json
        ;;
    targets|response|mesh|extend|sources) ;;
    *) exit 2 ;;
esac
module=scripts.portrait_val.dpp.$1
shift
python - "$module" <<'PY'
import importlib
from pathlib import Path
import sys

root = Path.cwd().resolve(strict=True)
print("Interpreter", sys.executable, root)
modules = ["facial_recog", "facial_recog.core.config", "facial_recog.preprocessing.face_geometry",
           "scripts.portrait_val.anon.fusion", sys.argv[1]]
if sys.argv[1].endswith(".fit"):
    modules.extend(["facial_recog.datasets.anonymizer", "facial_recog.models.anonymizer.au",
                    "facial_recog.models.anonymizer.cgan", "facial_recog.preprocessing.splits",
                    "scripts.portrait_val.adapter"])
    modules.extend("scripts.portrait_val.anon." + v for v in
                   "pool cache motion content objective teachers votes train render".split())
    modules.extend("scripts.portrait_val.dpp." + v for v in
                   "adapter signals mesh targets response".split())
for name in modules:
    source = Path(importlib.import_module(name).__file__).resolve(strict=True)
    print(name, source)
    base = root if name.startswith("scripts.") else root / "src"
    expected = base.joinpath(*name.split("."))
    if source not in (expected.with_suffix(".py"), expected / "__init__.py"):
        raise SystemExit("Source outside the intended worktree")
PY
exec python -u -m "$module" "$@"
