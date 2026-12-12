#!/usr/bin/env bash
set -euo pipefail
source scripts/geoanon/environment.sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
py=/root/miniconda3/bin/python
report=outputs/reports/val/portrait_val384
case "${1:?choose smoke, generate or evaluate}" in
    smoke) "$py" -u -m scripts.portrait_val.subset384 smoke ;;
    generate)
        runner=("$py" -u -m scripts.portrait_val.subset384)
        "${runner[@]}" start
        pids=()
        for s in 0 1 2 3; do
            "${runner[@]}" "$s" > "outputs/logs/portrait_val384_$s.log" 2>&1 &
            pids+=("$!")
        done
        for pid in "${pids[@]}"; do wait "$pid"; done
        "${runner[@]}" freeze ;;
    evaluate)
        test -s "$report/frozen.json"
        assets=/root/autodl-tmp/m3_external_assets
        PYTHONPATH="$PWD/src:$assets/vendor_v2:$assets/timm0916" \
            "$py" -u -m scripts.portrait_val.score384 ;;
    *) exit 2 ;;
esac
