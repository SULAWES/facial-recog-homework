#!/usr/bin/env bash
# Execute each stage once in a new experiment directory, from the repository root.
set -euo pipefail
source scripts/geoanon/environment.sh
export MAX_JOBS=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
assets=/root/autodl-tmp/geoanon
py="$assets/env/bin/python"
eval_py=/root/miniconda3/bin/python
config=configs/anonymizer/geoanon_v2.yaml
reports=outputs/reports/val/geoanon_v2
images=outputs/val/anonymized/geoanon_v2/paired
selection=outputs/reports/val/geoanon_v1/selections/selection50.json
plan="$reports/plan50.json"
case "${1:?choose screen, bank, plan, generate, evaluate or report}" in
    screen)
        for range in 138:778 778:1098 1098:1418; do
            "$py" scripts/geoanon/screen_appearance_proxies.py --output "$reports" \
                --start "${range%:*}" --stop "${range#*:}"
        done
        ;;
    bank|plan)
        # Append the existing ONNX runtime only after the production environment.
        "$py" -c 'import runpy,sys
sys.path.extend(["scripts/geoanon",sys.argv.pop(1)])
runpy.run_path("scripts/geoanon/prepare_v2.py",run_name="__main__")' \
            "$assets/diagnostic_assets/crop_env/lib/python3.12/site-packages" "$1"
        ;;
    generate)
        test -s "$plan"
        cli=("$py" -u -m facial_recog.cli.generate_geoanon --config "$config" generate
             --selection "$selection" --mode null)
        "${cli[@]}" --output "$images/random"
        "${cli[@]}" --output "$images/compatible" --proxy-plan "$plan"
        ;;
    evaluate)
        "$eval_py" -u scripts/geoanon/evaluate.py --report "$reports/paired" --images "$images" \
            --selection "$selection" --v2-plan "$plan"
        "$eval_py" scripts/geoanon/audit.py --report "$reports/paired" --selection "$selection"
        ;;
    report)
        "$eval_py" scripts/geoanon/report_v2.py
        ;;
    *) exit 2 ;;
esac
