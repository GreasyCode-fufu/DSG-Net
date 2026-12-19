#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
batch="${1:?Output batch required}"
shift
mkdir -- "$batch"
git rev-parse HEAD > "$batch/commit.txt"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
python=/home/login/miniconda3/envs/sunfuxiang/bin/python
DSG_IMAGE_SIZE="${DSG_IMAGE_SIZE:-224}"
trial() {
    local model="$1" seed="$2" size="$DSG_IMAGE_SIZE"
    local weights="$batch/training/$model/seed$seed/$model/model_best.pth"
    if "$python" train_dsg_trial.py "$model" "$seed" "$batch" --img-size "$size" > "$batch/${model}_${seed}.train.log" 2>&1 &&
       "$python" run_dsg_trial.py "$model" "$seed" val "$batch" --weights "$weights" --img-size "$size" > "$batch/${model}_${seed}.val.log" 2>&1 &&
       "$python" run_dsg_trial.py "$model" "$seed" test "$batch" --weights "$weights" --img-size "$size" > "$batch/${model}_${seed}.test.log" 2>&1; then
        echo "PASS $model $seed"
    else
        echo "FAIL $model $seed"
    fi
}
for seed in 42 43 44; do
    for model in "$@"; do
        while (( $(jobs -pr | wc -l) >= ${DSG_TRAIN_SLOTS:-2} )); do wait -n || true; done
        trial "$model" "$seed" &
    done
done
wait
test "$(grep -c "^PASS " "$batch.log")" -eq "$(("$#" * 3))"
echo COMPLETE
