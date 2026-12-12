#!/usr/bin/env bash
set -euo pipefail
source scripts/geoanon/environment.sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
py=/root/miniconda3/bin/python
report=outputs/reports/val/portrait_val384_swap224
case "${1:?choose assets, ten, rest, evaluate or blind}" in
    assets) "$py" -m scripts.portrait_val.fetch_swap224 ;;
    ten|rest)
        test ! -e "$report/frozen.json"
        for step in render screen; do "$py" -u -m scripts.portrait_val.swap384 "$1" "$step"; done ;;
    evaluate)
        test -s "$report/frozen.json"
        assets=/root/autodl-tmp/m3_external_assets
        PYTHONPATH="$PWD/src:$assets/vendor_v2:$assets/timm0916" \
            "$py" -u -m scripts.portrait_val.score_swap384 ;;
    blind)
        test -s "$report/evaluation/completion.json"
        "$py" -u -m scripts.portrait_val.swap_blind ;;
    *) exit 2 ;;
esac
