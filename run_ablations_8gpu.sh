#!/usr/bin/env bash
# E0–E7 occupy GPUs 0–7. Run HumanoidMaze, then Puzzle.
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:-both}
if [[ $# -gt 1 || ! "$mode" =~ ^(both|humanoidmaze|puzzle|--dry-run)$ ]]; then
    echo "Usage: bash run_ablations_8gpu.sh [both|humanoidmaze|puzzle|--dry-run]" >&2
    exit 2
fi
data=${DATA:-"$HOME/.ogbench/data"}
output=${OUTPUT:-runs/ablations}
envs=(humanoidmaze puzzle)
if [[ "$mode" == humanoidmaze || "$mode" == puzzle ]]; then envs=("$mode"); fi
if [[ "$mode" != --dry-run ]]; then
    for env in "${envs[@]}"; do
        dataset=humanoidmaze-medium-navigate
        if [[ "$env" == puzzle ]]; then dataset=puzzle-3x3-play; fi
        for file in "$data/$dataset-v0"{,-val}.npz; do
            [[ -s "$file" ]] || { echo "Missing $file" >&2; exit 1; }
        done
        for job in "$output/$dataset-oraclerep-v0/oracle-1m/OGBench"/e{0..7}; do
            [[ ! -e "$job" ]] || { echo "Existing job at $job. Choose a new OUTPUT." >&2; exit 1; }
        done
    done
    mkdir -p "$output"
    logs=$(mktemp -d "$output/launch-XXXXXXXX")
    echo "Logs: $logs"
    export JAX_PLATFORMS=cuda,cpu MUJOCO_GL=disable
fi
for env in "${envs[@]}"; do
    pids=()
    for gpu in {0..7}; do
        cmd=(python oracle.py "e$gpu" --env "$env" --dataset-dir "$data" --output "$output")
        printf 'CUDA_VISIBLE_DEVICES=%s ' "$gpu"
        printf '%q ' "${cmd[@]}"
        echo
        if [[ "$mode" == --dry-run ]]; then continue; fi
        CUDA_VISIBLE_DEVICES=$gpu "${cmd[@]}" >"$logs/$env-e$gpu.log" 2>&1 &
        pids+=("$!")
    done
    if [[ "$mode" == --dry-run ]]; then continue; fi
    failed=0
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    if (( failed )); then echo "Round $env failed. Check $logs" >&2; exit 1; fi
    python oracle.py ablations --output "$output" --progress
done
if [[ "$mode" == both ]]; then
    python oracle.py ablations --output "$output" --summary-only
fi
