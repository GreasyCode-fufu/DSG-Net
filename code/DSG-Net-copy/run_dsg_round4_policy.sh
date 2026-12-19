#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
model="$1"
training_root="$2"
bank="$3"
results="$4"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
py=/home/login/miniconda3/envs/sunfuxiang/bin/python
template="$training_root/training/$model/seed{seed}/$model/model_best.pth"
for seed in 42 43 44; do
    test -s "$training_root/$model/seed$seed/test/predictions.csv"
    test -s "$training_root/$model/seed$seed/val/predictions.csv"
done
mkdir -p "$bank"
git rev-parse HEAD > "$bank/commit.txt"
"$py" dsg_round2_views.py "$bank/train" --model "$model" --weights-template "$template" \
    --batch-size 32 --features --splits train --views raw rot_m10 rot_p10 flip_h
"$py" dsg_round2_views.py "$bank/eval" --model "$model" --weights-template "$template" \
    --batch-size 32 --features --splits val test \
    --views raw rot_m10 rot_p10 flip_h quarter_turn three_quarter_turn
"$py" dsg_round4_paired_policy.py "$model" "$bank/train" "$bank/eval" "$bank/eval" "$results"
