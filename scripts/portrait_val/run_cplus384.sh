#!/usr/bin/env bash
set -euo pipefail
source scripts/geoanon/environment.sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
py=/root/miniconda3/bin/python
report=outputs/reports/val/portrait_val384_cplus
case "${1:?choose ten, generate, evaluate or all}" in
    ten|generate)
        test ! -e "$report/frozen.json"
        "$py" -u -m scripts.portrait_val.cplus384 "$1" ;;
    evaluate)
        test -s "$report/frozen.json"
        assets=/root/autodl-tmp/m3_external_assets
        PYTHONPATH="$PWD/src:$assets/vendor_v2:$assets/timm0916" \
            "$py" -u -m scripts.portrait_val.score_cplus384 ;;
    all)
        for stage in ten generate evaluate; do bash "$0" "$stage"; done ;;
    *) exit 2 ;;
esac
