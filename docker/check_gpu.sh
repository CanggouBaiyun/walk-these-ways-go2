#!/usr/bin/env bash
# This checks GPU passthrough only, not PyTorch kernels or Isaac Gym PhysX.
set -euo pipefail

WTW_CUDA_IMAGE="${WTW_CUDA_IMAGE:-nvidia/cuda:12.8.0-base-ubuntu22.04}"
docker run --rm --gpus all "${WTW_CUDA_IMAGE}" \
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
