#!/usr/bin/env bash
set -euo pipefail
source scripts/geoanon/environment.sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
py=/root/miniconda3/bin/python
case "${1:?choose smoke, select or evaluate}" in
    smoke|select) "$py" -u -m scripts.portrait_val.select_adaptive384 "$1" ;;
    evaluate)
        test -s outputs/reports/val/portrait_val384_adaptive/frozen.json
        "$py" -u -m scripts.portrait_val.score_adaptive384 ;;
    *) exit 2 ;;
esac
