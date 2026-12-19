#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
batch="$1"
shift
test -d "$batch"
git rev-parse HEAD > "$batch/resume_commit.txt"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
python=/home/login/miniconda3/envs/sunfuxiang/bin/python
trial() {
    local model="$1" seed="$2"
    local checkpoint="$batch/training/$model/seed$seed/$model/model_best.pth"
    if [[ ! -s "$checkpoint" ]]; then
        "$python" train_dsg_trial.py "$model" "$seed" "$batch" > "$batch/${model}_${seed}.train.log" 2>&1 || return
    fi
    local split
    for split in val test; do
        if [[ ! -s "$batch/$model/seed$seed/$split/results.json" ]]; then
            "$python" run_dsg_trial.py "$model" "$seed" "$split" "$batch" --weights "$checkpoint" \
                > "$batch/${model}_${seed}.${split}.log" 2>&1 || return
        fi
    done
    echo "PASS $model $seed"
}
for model in "$@"; do
    for seed in 42 43 44; do
        if [[ -s "$batch/$model/seed$seed/val/results.json" && -s "$batch/$model/seed$seed/test/results.json" ]]; then
            continue
        fi
        while (( $(jobs -pr | wc -l) >= 2 )); do wait -n || true; done
        trial "$model" "$seed" &
    done
done
wait
for model in "$@"; do
    for seed in 42 43 44; do
        test -s "$batch/$model/seed$seed/val/results.json"
        test -s "$batch/$model/seed$seed/test/results.json"
    done
done
echo COMPLETE
