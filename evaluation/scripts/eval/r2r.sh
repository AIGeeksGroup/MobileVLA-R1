#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
MODEL_PATH="${1:?checkpoint directory (absolute or relative to evaluation/)}"
TOTAL_CHUNKS="${2:-1}"
IDX_START="${3:-0}"
IFS=',' read -ra GPULIST <<< "${4:-0}"
BENCHMARK="${BENCHMARK:-r2r}"
CONFIG="${CONFIG:-mobilevla}"
if (( IDX_START < 0 || IDX_START + ${#GPULIST[@]} > TOTAL_CHUNKS )); then
    echo "Invalid GPU/chunk assignment" >&2
    exit 1
fi
pids=()
for IDX in "${!GPULIST[@]}"; do
    CUDA_VISIBLE_DEVICES="${GPULIST[$IDX]}" python run.py \
        --exp-config "vlnce_baselines/config/${BENCHMARK}_baselines/${CONFIG}.yaml" \
        --run-type eval --num-chunks "$TOTAL_CHUNKS" --chunk-idx "$((IDX + IDX_START))" \
        EVAL_CKPT_PATH_DIR "$MODEL_PATH" "${@:5}" &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
