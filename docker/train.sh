#!/usr/bin/env bash
set -euo pipefail

wtw_repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
wtw_image="${WTW_ISAACGYM_IMAGE:-wtw-go2:isaacgym-p4-cu128-py38}"

mkdir -p "${wtw_repo_dir}/outputs"
mkdir -p "${wtw_repo_dir}/outputs/.cache/torch_extensions"

docker run --rm --gpus all --shm-size=2g \
    --env PYTHONDONTWRITEBYTECODE=1 \
    --env PYTHONUNBUFFERED=1 \
    --env TZ=Asia/Shanghai \
    --env MAX_JOBS=2 \
    --env TORCH_EXTENSIONS_DIR=/workspace/outputs/.cache/torch_extensions \
    --mount "type=bind,source=${wtw_repo_dir},target=/workspace,readonly" \
    --mount "type=bind,source=${wtw_repo_dir}/outputs,target=/workspace/outputs" \
    --workdir /workspace \
    "${wtw_image}" \
    python -m scripts.train "$@"
