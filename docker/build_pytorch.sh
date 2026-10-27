#!/usr/bin/env bash
# Source build and GPU checks. Run on the host, with sudo if needed.
set -euo pipefail

wtw_repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
WTW_TORCH_IMAGE="${WTW_TORCH_IMAGE:-wtw-go2:torch231-cu128-py38}"
WTW_MAX_JOBS="${WTW_MAX_JOBS:-4}"
if [[ ! ${WTW_MAX_JOBS} =~ ^[1-9][0-9]*$ ]]; then
    echo "WTW_MAX_JOBS must be a positive integer." >&2
    exit 2
fi
docker build --progress=plain --target pytorch \
    --build-arg "WTW_MAX_JOBS=${WTW_MAX_JOBS}" \
    --tag "${WTW_TORCH_IMAGE}" \
    --file "${wtw_repo_dir}/docker/Dockerfile" "${wtw_repo_dir}/docker"
docker run --rm --gpus all --shm-size=2g "${WTW_TORCH_IMAGE}" \
    python /opt/wtw/check_pytorch.py
