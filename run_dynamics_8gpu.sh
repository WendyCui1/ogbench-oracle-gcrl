#!/usr/bin/env bash
# Three successive rounds, one training process per GPU in each round.
set -euo pipefail
cd "$(dirname "$0")"
data=${DATA:-"$HOME/.ogbench/data"}
output=${OUTPUT:-runs/dynamics-delta}
mode=${1:-all}
if [[ $# -gt 1 || ! "$mode" =~ ^(all|q|c51|c201|--dry-run)$ ]]; then
    echo "Usage: bash run_dynamics_8gpu.sh [all|q|c51|c201|--dry-run]" >&2
    exit 2
fi
heads=(q c51 c201)
if [[ "$mode" != --dry-run ]]; then
    if [[ "$mode" != all ]]; then heads=("$mode"); fi
    for file in {antmaze-giant,humanoidmaze-medium}-navigate-v0{,-val}.npz; do
        [[ -s "$data/$file" ]] || { echo "Missing $data/$file" >&2; exit 1; }
    done
    mkdir -p "$output"
    logs=$(mktemp -d "$output/launch-XXXXXXXX")
    echo "Logs: $logs"
    export JAX_PLATFORMS=cuda,cpu
fi
for head in "${heads[@]}"; do
    # Use the same method ordering as the Python launcher and the progress tables.
    method_names=$(python -c 'from oracle import ROUNDS; import sys; print(*ROUNDS["dyn_"+sys.argv[1]])' "$head")
    read -r -a methods <<< "$method_names"
    if [[ "$mode" != --dry-run ]]; then
        for base in "$output" "$output/humanoidmaze-medium-navigate-oraclerep-v0"; do
            for method in "${methods[@]}"; do
                path="$base/oracle-1m/OGBench/$method"
                [[ ! -e "$path" ]] || { echo "Existing job at $path. Select another OUTPUT." >&2; exit 1; }
            done
        done
    fi
    gpu=0
    pids=()
    for env in antmaze humanoidmaze; do
        for method in "${methods[@]}"; do
            cmd=(python oracle.py "$method" --env "$env" --dataset-dir "$data" --output "$output")
            printf 'CUDA_VISIBLE_DEVICES=%s' "$gpu"
            printf ' %q' "${cmd[@]}"
            printf '\n'
            if [[ "$mode" != --dry-run ]]; then
                CUDA_VISIBLE_DEVICES=$gpu "${cmd[@]}" >"$logs/$env-$method.log" 2>&1 &
                pids+=("$!")
            fi
            gpu=$((gpu+1))
        done
    done
    if [[ "$mode" == --dry-run ]]; then continue; fi
    failed=0
    for pid in "${pids[@]}"; do
        wait "$pid" || failed=1
    done
    if (( failed )); then
        echo "Round $head failed. Check $logs" >&2
        exit 1
    fi
    python oracle.py "dyn_$head" --env both --output "$output" --summary-only
done
