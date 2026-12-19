#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
output="$1"
mkdir -- "$output"
git rev-parse HEAD > "$output/commit.txt"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
python=/home/login/miniconda3/envs/sunfuxiang/bin/python
"$python" dsg_round2_transfer.py "$output" > "$output/transfer.log" 2>&1
mapfile -t names < <("$python" dsg_round2_transfer.py --list)
trial() {
    local recipe="$1" seed="$2"
    for split in val test; do
        "$python" run_dsg_trial.py r2_tail "$seed" "$split" "$output" \
            --result-name "$recipe" --weights "$output/weights/$recipe/seed$seed/model_best.pth" \
            > "$output/${recipe}_${seed}_${split}.log" 2>&1
    done
    echo "PASS $recipe $seed"
}
for seed in 42 43 44; do
    for recipe in "${names[@]}"; do
        while (( $(jobs -pr | wc -l) >= 2 )); do wait -n || true; done
        trial "$recipe" "$seed" &
    done
done
wait
test "$(grep -c '^PASS ' "$output.log")" -eq "$(( "${#names[@]}" * 3 ))"
echo COMPLETE
