#!/usr/bin/env bash
# Evaluate a trained TWIN model on the FGVQA benchmark.
#
# Usage:
#   bash projects/TWIN/reproduction/evaluate_fgvqa.sh <checkpoint_path>
#   bash projects/TWIN/reproduction/evaluate_fgvqa.sh projects/TWIN/checkpoints/global_step_40
#   bash projects/TWIN/reproduction/evaluate_fgvqa.sh Qwen/Qwen3.5-4B  # baseline (untrained)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CHECKPOINT="${1:?Usage: $0 <checkpoint_path> [extra args...]}"
shift

python3 "${SCRIPT_DIR}/evaluate_fgvqa.py" \
    --model_path "${CHECKPOINT}" \
    --data_path /mnt/hdfs/yemingsi/data/vlms/FGVQA/data/test-00000-of-00001.parquet \
    --output_path "${SCRIPT_DIR}/eval_results.json" \
    --tensor_parallel_size 2 \
    --max_new_tokens 2048 \
    --max_image_side 512 \
    --gpu_memory_utilization 0.8 \
    "$@"
