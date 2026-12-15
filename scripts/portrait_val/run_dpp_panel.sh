#!/usr/bin/env bash
# Run one named stage inside a logged screen. No automatic scoring or queueing.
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
pkg=scripts.portrait_val.dpp
assets=/root/autodl-tmp/m3_external_assets
ckpt=checkpoints/anonymizer/liveportrait_anon
base=outputs/reports/val/liveportrait_anon
for dir in "$ckpt" "$base" outputs/val/anonymized/liveportrait_anon data/processed/liveportrait_anon; do
    test "$(realpath -m "$dir")" = "$PWD/$dir"
done
stage=${1:?choose a stage}
shift
tag=${DPP_TAG:-dpp}
[[ "$tag" =~ ^[a-z][a-z0-9_]{0,24}$ ]]
if [[ "$stage" != album && $# -ne 0 ]]; then exit 2; fi
case "$stage" in
    check|correct|inputs|smoke-dev|rest-dev|smoke-more|rest-more|latency) ;;
    score-dev|score-more) export PYTHONPATH="$PYTHONPATH:$assets/vendor_v2:$assets/timm0916" ;;
    actions-dev|actions-more|album|review) export CUDA_VISIBLE_DEVICES="" ;;
    *) echo "Unknown stage" >&2; exit 2 ;;
esac

python - "$stage" <<'PY'
import importlib
from pathlib import Path
import sys

name = sys.argv[1]
root = Path.cwd().resolve(strict=True)
print("Interpreter", sys.executable, root, name)
if not name.startswith(("score-", "actions-")) and name not in {"album", "review"}:
    from scripts.portrait_val.anon import contract as c
    c.protect(training=name in {"check", "inputs", "correct"})
modules = ["facial_recog", "facial_recog.preprocessing.face_geometry"]
if name.startswith("score-"):
    modules += ["scripts.portrait_val.evaluate", "scripts.portrait_val.dpp.score"]
elif name in {"check", "correct", "inputs"}:
    modules += ["scripts.portrait_val.dpp." + k for k in
                "adapter fit ablate correction validate_correction signals mesh targets".split()]
elif name in {"review", "album"} or name.startswith("actions-"):
    modules += ["scripts.portrait_val.dpp." + k for k in "movement measure review album".split()]
else:
    modules += ["scripts.portrait_val.dpp." + k for k in
                "pipeline generate bank forecast correction rank fit latency".split()]
for mod in modules:
    file = Path(importlib.import_module(mod).__file__).resolve(strict=True)
    print(mod, file)
    target = (root if mod.startswith("scripts.") else root / "src").joinpath(*mod.split("."))
    if file not in {target.with_suffix(".py"), target / "__init__.py"}:
        raise SystemExit("Unexpected import path")
if name in {"check", "correct", "inputs"}:
    from scripts.portrait_val.dpp import fit
    from scripts.portrait_val.protocol import read
    model = c.local(c.CKPT / "dpp_main")
    if (model / "complete.json").is_file():
        result = fit.audit(model)
        assert result == read(model / "complete.json")
        print("Verified D++", result)
    elif name != "check":
        raise SystemExit("Unfinished training")
PY
std_dev=${tag}_std_dev
fast_dev=${tag}_fast_dev
scout_dev=${tag}_scout_dev
std_more=${tag}_std_more
fast_more=${tag}_fast_more
scout_more=${tag}_scout_more

# Completed stages are read-only. A resumed stage must verify the existing manifests.
function render_budget() {
    local operation=$1 dest=$2 mode=$3
    shift 3
    if [[ -s "$base/$dest/frozen.json" ]]; then
        python - "$dest" "$mode" <<'PY'
from scripts.portrait_val.anon import contract as c
c.protect()
import sys
from scripts.portrait_val.dpp import generate, sources
plan, rows = generate.reopen(sys.argv[1], sources.rows()[1])
assert plan["recipe"]["mode"] == sys.argv[2] and plan["recipe"]["model"] == "dpp_main"
print("Already sealed and verified", sys.argv[1], len(rows))
PY
    elif [[ "$operation" == smoke && -s "$base/$dest/smoke.json" ]]; then
        echo "Existing smoke for $dest. The rest stage verifies its content."
    else
        python -u -m "$pkg.generate" "$operation" "$dest" "$mode" "$@"
    fi
}

case "$stage" in
    check) exit 0 ;;
    correct) exec python -u -m "$pkg.validate_correction" dpp_correction ;;
    inputs) exec python -u -m "$pkg.ablate" dpp_inputs ;;
    smoke-*|rest-*)
        test -s "$ckpt/dpp_main/complete.json"
        test -s "$ckpt/dpp_forecast/complete.json"
        mode=$(python - "$ckpt/dpp_correction/complete.json" <<'PY'
import json
import sys
from pathlib import Path

value = json.loads(Path(sys.argv[1]).read_text())["eligible"]
if type(value) is not bool:
    raise SystemExit("Invalid calibration result")
print("refined" if value else "standard")
PY
)
        operation=${stage%-*}
        if [[ "$stage" == *-dev ]]; then
            render_budget "$operation" "$std_dev" "$mode"
            render_budget "$operation" "$fast_dev" fast
            render_budget "$operation" "$scout_dev" scout
        else
            test -s "$base/${tag}_dev/evaluation/completion.json"
            render_budget "$operation" "$std_more" "$mode" --prior "$std_dev"
            render_budget "$operation" "$fast_more" fast --prior "$fast_dev"
            render_budget "$operation" "$scout_more" scout --prior "$scout_dev"
        fi
        ;;
    score-dev)
        exec python -u -m "$pkg.score" "${tag}_dev" "$std_dev" "$fast_dev" "$scout_dev"
        ;;
    score-more)
        exec python -u -m "$pkg.score" "${tag}_full" "$std_more" "$fast_more" "$scout_more" \
            --prior "${tag}_dev"
        ;;
    latency)
        exec python -u -m "$pkg.latency" "${tag}_times" "$std_dev" "$fast_dev" "$scout_dev"
        ;;
    actions-dev)
        python -u -m "$pkg.measure" "${tag}_act_dev" --run "${tag}_dev"
        exec python -u -m "$pkg.movement" "${tag}_mov_dev" "${tag}_act_dev"
        ;;
    actions-more)
        python -u -m "$pkg.measure" "${tag}_act_more" --run "${tag}_full"
        exec python -u -m "$pkg.movement" "${tag}_mov_full" "${tag}_act_dev" "${tag}_act_more"
        ;;
    review)
        exec python -u -m "$pkg.review" "${tag}_audit" "${tag}_full" \
            "${tag}_act_dev" "${tag}_act_more"
        ;;
    album)
        exec python -u -m "$pkg.album" "${tag}_album" "${tag}_full" "${tag}_mov_full" \
            "${tag}_act_dev" "${tag}_act_more" "$@"
        ;;
esac
