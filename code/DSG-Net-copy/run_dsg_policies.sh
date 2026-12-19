#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
batch="${1:?Output batch required}"
source="${2:?Source batch required}"
shift 2
mkdir -- "$batch"
git rev-parse HEAD > "$batch/commit.txt"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
python=/home/login/miniconda3/envs/sunfuxiang/bin/python
for pair in "$@"; do
    model="${pair%:*}"
    policy="${pair#*:}"
    calibration=()
    if [[ "$model" == *@* ]]; then
        calibration=(--calibration-source "${model#*@}")
        model="${model%@*}"
    fi
    for seed in 42 43 44; do
        if [[ -d "$source/weights" ]]; then
            weights="$source/weights/$model/seed$seed/model_best.pth"
        else
            weights="$source/training/$model/seed$seed/$model/model_best.pth"
        fi
        for split in val test; do
            "$python" run_dsg_trial.py "$model" "$seed" "$split" "$batch" --policy "$policy" --weights "$weights" "${calibration[@]}" \
                > "$batch/${model}_${policy}_${seed}_${split}.log" 2>&1
        done
        echo "PASS $model $policy $seed"
    done
done
echo COMPLETE
