#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
batch="${1:?Output batch required}"
shift
(( $# > 0 ))
mkdir -p runs
mkdir -- "$batch"
git rev-parse HEAD > "$batch/commit.txt"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
python=/home/login/miniconda3/envs/sunfuxiang/bin/python
trial() {
    local model="$1" seed="$2"
    for split in val test; do
        if ! "$python" run_dsg_trial.py "$model" "$seed" "$split" "$batch" > "$batch/${model}_${seed}_${split}.log" 2>&1; then
            echo "FAIL $model $seed $split"
            return 1
        fi
    done
    echo "PASS $model $seed"
}
for model in "$@"; do
    for seed in 42 43 44; do
        while (( $(jobs -pr | wc -l) >= 2 )); do wait -n || true; done
        trial "$model" "$seed" &
    done
done
wait
test "$(grep -c "^PASS " "$batch.log")" -eq "$(("$#" * 3))"
echo COMPLETE
