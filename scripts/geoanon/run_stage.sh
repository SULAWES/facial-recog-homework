#!/usr/bin/env bash
# Run each stage after inspection of the preceding report.
set -euo pipefail
source scripts/geoanon/environment.sh
export MAX_JOBS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
stage=${1:?Specify pilot, paired or full}
reports=outputs/reports/val/geoanon_v1
images=outputs/val/anonymized/geoanon_v1
py=/root/autodl-tmp/geoanon/env/bin/python
cli=("$py" -u -m facial_recog.cli.generate_geoanon)
subset=()
diagnostics=()
case "$stage" in
    pilot)
        subset=(--selection "$reports/selections/selection10.json")
        modes=(null)
        diagnostics=(--diagnostics)
        ;;
    paired)
        subset=(--selection "$reports/selections/selection50.json")
        modes=(null donor)
        ;;
    full)
        case "${2:-}" in null|donor) modes=("$2");; *) echo "Specify selected null or donor"; exit 2;; esac
        ;;
    *) exit 2;;
esac
cache_report="$reports/cache_$stage"
"${cli[@]}" cache --output "$cache_report" "${subset[@]}"
for mode in "${modes[@]}"; do
    reuse=()
    if [[ "$stage" == paired && "$mode" == null ]]; then
        reuse=(--reuse "$images/pilot/geoanon_null")
    elif [[ "$stage" == full ]]; then
        reuse=(--reuse "$images/paired/geoanon_$mode")
    fi
    "${cli[@]}" generate --output "$images/$stage" --mode "$mode" "${subset[@]}" "${diagnostics[@]}" "${reuse[@]}"
done
if [[ "$stage" != pilot ]]; then
    /root/miniconda3/bin/python -u scripts/geoanon/evaluate.py --report "$reports/$stage" \
        --images "$images/$stage" --modes "${modes[@]}" "${subset[@]}"
    /root/miniconda3/bin/python scripts/geoanon/audit.py --report "$reports/$stage" "${subset[@]}"
fi
if [[ "$stage" == paired ]]; then
    /root/miniconda3/bin/python scripts/geoanon/compare_samples.py --report "$reports/$stage"
fi
