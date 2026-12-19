#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
blend="$1"
output="$2"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
py=/home/login/miniconda3/envs/sunfuxiang/bin/python
file="runs/round4/historical_blend_grid/$blend/seed{seed}/model_best.pth"
bank="runs/round4/$output.bank"
mkdir -p "$bank"
git rev-parse HEAD > "$bank/commit.txt"
"$py" dsg_round2_views.py "$bank/train" --model r4_dsg --weights-template "$file" \
    --batch-size 32 --features --splits train --views raw rot_m10 rot_p10 flip_h
"$py" dsg_round2_views.py "$bank/eval" --model r4_dsg --weights-template "$file" \
    --batch-size 32 --features --splits val test --views raw rot_m10 rot_p10 flip_h quarter_turn three_quarter_turn
"$py" dsg_round4_paired_policy.py "$blend" "$bank/train" "$bank/eval" "$bank/eval" "runs/round4/$output"
