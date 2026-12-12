#!/usr/bin/env bash
set -euo pipefail
source scripts/geoanon/environment.sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
py=/root/miniconda3/bin/python
runner=("$py" -u -m scripts.portrait_val.motion384)
report=outputs/reports/val/portrait_val384_motion
case "${1:?choose prepare, ten, generate, evaluate or all}" in
    prepare|ten) "${runner[@]}" "$1" ;;
    generate)
        test -s "$report/check10.json" && test ! -e "$report/frozen.json" || exit 1
        mkdir -p outputs/logs
        pids=()
        for s in 0 1 2 3; do
            "${runner[@]}" "$s" > "outputs/logs/portrait_motion_$s.log" 2>&1 &
            pids+=("$!")
        done
        failed=0
        for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
        test "$failed" -eq 0
        "${runner[@]}" freeze ;;
    evaluate)
        test -s "$report/frozen.json"
        assets=/root/autodl-tmp/m3_external_assets
        PYTHONPATH="$PWD/src:$assets/vendor_v2:$assets/timm0916" \
            "$py" -u -m scripts.portrait_val.score_motion384 ;;
    all)
        for stage in prepare ten generate evaluate; do bash "$0" "$stage"; done ;;
    *) exit 2 ;;
esac
