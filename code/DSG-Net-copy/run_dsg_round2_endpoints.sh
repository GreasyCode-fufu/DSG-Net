#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
batch="$1"
source="$2"
model="$3"
mkdir -- "$batch"
git rev-parse HEAD > "$batch/commit.txt"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
python=/home/login/miniconda3/envs/sunfuxiang/bin/python
"$python" dsg_round2_endpoints.py "$source" "$model" "$batch"
for seed in 42 43 44; do
    prefix="$source/training/$model/seed$seed/$model"
    for endpoint in last ema anchor50; do
        case "$endpoint" in
            last) weight="$prefix/model_last.pth";;
            ema) weight="$prefix/model_epoch_ema.pth";;
            anchor50) weight="$batch/weights/seed$seed/model_best.pth";;
        esac
        for split in val test; do
            "$python" run_dsg_trial.py "$model" "$seed" "$split" "$batch" --result-name "$endpoint" \
                --weights "$weight" > "$batch/${endpoint}_${seed}_${split}.log" 2>&1
        done
        echo "PASS $endpoint $seed"
    done
done
echo COMPLETE
