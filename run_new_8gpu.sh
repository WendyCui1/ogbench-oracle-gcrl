#!/usr/bin/env bash
# One process per GPU. Keep the four original jobs in each environment untouched.
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --dry-run ) ]]; then
    echo "Usage: bash run_new_8gpu.sh [--dry-run]" >&2
    exit 2
fi
data=${DATA:-"$HOME/.ogbench/data"}
output=${OUTPUT:-runs}
methods=(crl iql trl dcrl)
if [[ $# -eq 0 ]]; then
    for prefix in antmaze-giant-navigate-v0 humanoidmaze-medium-navigate-v0; do
        for suffix in .npz -val.npz; do
            file="$data/$prefix$suffix"
            [[ -s "$file" ]] || { echo "Missing $file" >&2; exit 1; }
        done
    done
    for root in "$output" "$output/humanoidmaze-medium-navigate-oraclerep-v0"; do
        for method in "${methods[@]}"; do
            path="$root/oracle-1m/OGBench/$method"
            [[ ! -e "$path" ]] || { echo "Existing job at $path. Choose another OUTPUT." >&2; exit 1; }
        done
    done
    mkdir -p "$output"
    logs=$(mktemp -d "$output/launch-XXXXXXXX")
    echo "Logs: $logs"
    export JAX_PLATFORMS=cuda,cpu
fi
gpu=0
pids=()
for env in antmaze humanoidmaze; do
    for method in "${methods[@]}"; do
        cmd=(python oracle.py "$method" --env "$env" --dataset-dir "$data" --output "$output")
        printf 'CUDA_VISIBLE_DEVICES=%s' "$gpu"
        printf ' %q' "${cmd[@]}"
        printf '\n'
        if [[ $# -eq 0 ]]; then
            CUDA_VISIBLE_DEVICES=$gpu "${cmd[@]}" >"$logs/$env-$method.log" 2>&1 &
            pids+=("$!")
        fi
        gpu=$((gpu+1))
    done
done
if [[ $# -eq 1 ]]; then exit 0; fi
failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
if [[ $failed -ne 0 ]]; then
    echo "At least one job failed. Check $logs" >&2
    exit 1
fi
python oracle.py new --env both --output "$output" --summary-only
