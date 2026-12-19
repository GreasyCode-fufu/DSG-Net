#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
batch="$1"
model="$2"
seed="$3"
size="${4:-224}"
if (( $# >= 4 )); then
    shift 4
else
    shift 3
fi
if [[ "$batch" == runs/round4/* ]]; then
    # Single shared GPU. Limit the number of this experiment's concurrently trained seeds.
    capacity_dir=runs/round4/gpu_slots
    mkdir -p "$capacity_dir"
    locked=0
    until (( locked )); do
        for slot in 1 2 3 4; do
            exec {slot_fd}>"$capacity_dir/$slot.lock"
            if flock -n "$slot_fd"; then
                free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1)
                if (( free_mib >= 11000 )); then
                    locked=1
                    break
                fi
            fi
            exec {slot_fd}>&-
        done
        if (( !locked )); then
            sleep 8
        fi
    done
fi
mkdir -p "$batch"
git rev-parse HEAD > "$batch/$model.$seed.commit"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
py=/home/login/miniconda3/envs/sunfuxiang/bin/python
"$py" train_dsg_trial.py "$model" "$seed" "$batch" --img-size "$size" "$@" > "$batch/$model.$seed.train.log" 2>&1
for split in val test; do
    "$py" run_dsg_trial.py "$model" "$seed" "$split" "$batch" --weights "$batch/training/$model/seed$seed/$model/model_best.pth" --img-size "$size" > "$batch/$model.$seed.$split.log" 2>&1
done
echo "PASS $model $seed"
