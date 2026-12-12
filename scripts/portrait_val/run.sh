#!/usr/bin/env bash
set -euo pipefail
source scripts/geoanon/environment.sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
py=/root/miniconda3/bin/python
report=outputs/reports/val/portrait_val
case "${1:?choose history, cache, ten, fifty or evaluate}" in
    history)
        mkdir "$report"
        for pool in abc full; do
            "$py" -m scripts.portrait_val.geoanon_ceiling --pool "$pool" > "$report/$pool.txt"
        done ;;
    cache|ten|fifty)
        "$py" -u -m scripts.portrait_val.generate "$1" ;;
    evaluate)
        test -s "$report/frozen.json"
        assets=/root/autodl-tmp/m3_external_assets
        PYTHONPATH="$PWD/src:$assets/vendor_v2:$assets/timm0916" \
            "$py" -u -m scripts.portrait_val.evaluate
        set -C
        "$py" -m scripts.portrait_val.geoanon_ceiling \
            --pilot "$report/evaluation/val_candidates.npz" > "$report/pilot.txt" ;;
    *) exit 2 ;;
esac
