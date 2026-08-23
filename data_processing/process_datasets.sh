#!/bin/bash

# Example cache-generation script.
# Replace DATASET_PATHS with your local raw dataset roots before running.

set -e

DATASET_PATHS=(
    "./data/raw/deepfashion"
    "./data/raw/flux_batch1_5000"
    "./data/raw/THuman2.0"
    "./data/raw/2k2k"
)

OUTPUT_BASE_DIR="./processed_data"
MAX_VIDEOS=1000000

for DATASET_PATH in "${DATASET_PATHS[@]}"; do
    DATASET_NAME=$(basename "$DATASET_PATH")
    OUTPUT_DIR="${OUTPUT_BASE_DIR}"
    mkdir -p "$OUTPUT_DIR"

    # Synthetic data usually stores NDC cameras, while scan datasets usually
    # store world-to-camera matrices. Adjust this rule to your cache format.
    if [[ "$DATASET_NAME" == *"SIZER"* || "$DATASET_NAME" == *"THuman"* || "$DATASET_NAME" == *"2k2k"* ]]; then
        POSE_TYPE="w2c"
    else
        POSE_TYPE="ndc"
    fi

    echo "===== Processing ${DATASET_NAME} ====="
    echo "Source: ${DATASET_PATH}"
    echo "Output: ${OUTPUT_DIR}"
    echo "Camera pose type: ${POSE_TYPE}"

    python data_processing/prepare_cache.py \
        --video_dir "${DATASET_PATH}" \
        --output_dir "${OUTPUT_DIR}" \
        --prefix "${DATASET_NAME}" \
        --max_videos "${MAX_VIDEOS}" \
        --pose_type "${POSE_TYPE}"
done

echo "All dataset caches saved to ${OUTPUT_BASE_DIR}"
