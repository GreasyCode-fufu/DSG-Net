#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case_name="$1"
model="$2"
weights="$3"
size="$4"
interpolation="$5"
root=runs/round2
python=/home/login/miniconda3/envs/sunfuxiang/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
extra=()
if [[ -n "$weights" ]]; then extra=(--weights-template "$weights"); fi
"$python" dsg_round2_views.py "$root/${case_name}_stack_views" --model "$model" --size "$size" \
    --interpolation "$interpolation" --views raw rot_m10 rot_p10 flip_h "${extra[@]}"
"$python" dsg_round2_views.py "$root/${case_name}_stack_features" --model "$model" --size "$size" \
    --interpolation "$interpolation" --views raw --features --splits train val test "${extra[@]}"
"$python" dsg_round2_stack.py "$root/${case_name}_stack_views" "$root/${case_name}_stack_features" "$root/${case_name}_stack"
