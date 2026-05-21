#!/usr/bin/env bash
# Prepare TWIN dataset for verl GRPO training.
# Converts the raw HuggingFace parquet into the verl-compatible schema.
#
# Usage:
#   bash projects/TWIN/reproduction/prepare_data.sh
#   bash projects/TWIN/reproduction/prepare_data.sh --test_size 10000  # override defaults

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

python3 "${SCRIPT_DIR}/prepare_data.py" \
    --input_parquet /mnt/hdfs/yemingsi/data/vlms/TWIN/data/train-00000-of-00001.parquet \
    --images_dir    /mnt/hdfs/yemingsi/data/vlms/TWIN/images \
    --output_dir    "${SCRIPT_DIR}/data" \
    --test_size     5000 \
    --seed          42 \
    --max_image_side 512 \
    "$@"
