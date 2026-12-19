#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
fraction="${1:?Fraction required}"
batch="${2:?Output required}"
shift 2
source="${1:-runs/full}"
if (( $# > 0 )); then shift; fi
if (( $# == 0 )); then set -- full_control full_joint; fi
mkdir -- "$batch"
git rev-parse HEAD > "$batch/commit.txt"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
python=/home/login/miniconda3/envs/sunfuxiang/bin/python
"$python" blend_dsg.py "$batch" "$fraction" --source "$source" --models "$@"
for architecture in "$@"; do
    for seed in 42 43 44; do
        for split in val test; do
            "$python" run_dsg_trial.py "$architecture" "$seed" "$split" "$batch" \
                --weights "$batch/weights/$architecture/seed$seed/model_best.pth" \
                > "$batch/${architecture}_${seed}_${split}.log" 2>&1
        done
        echo "PASS $architecture $seed"
    done
done
echo COMPLETE
