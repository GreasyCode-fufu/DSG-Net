#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
batch="$1"
model="$2"
shift 2
py=/home/login/miniconda3/envs/sunfuxiang/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for seed in "$@"; do
    if test -s "$batch/$model/seed$seed/val/predictions.csv" && test -s "$batch/$model/seed$seed/test/predictions.csv"; then
        continue
    fi
    source="$batch/training/$model/seed$seed/$model"
    if ! test -d "$batch/training/$model/seed$seed"; then
        bash run_dsg_round3_trial.sh "$batch" "$model" "$seed"
        continue
    fi
    test -s "$source/model_best.pth"
    grep -q 'Training Summary' "$batch/$model.$seed.train.log"
    for split in val test; do
        if ! test -s "$batch/$model/seed$seed/$split/predictions.csv"; then
            "$py" run_dsg_trial.py "$model" "$seed" "$split" "$batch" --weights "$source/model_best.pth" \
                > "$batch/$model.$seed.$split.log" 2>&1
        fi
    done
    echo "PASS recovered evaluation $model $seed"
done
