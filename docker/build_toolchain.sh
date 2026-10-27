#!/usr/bin/env bash
# Run from the host. Use sudo if Docker requires it.
set -euo pipefail

wtw_repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
WTW_TOOLCHAIN_IMAGE="${WTW_TOOLCHAIN_IMAGE:-wtw-go2:toolchain-cu128-py38}"
docker build --progress=plain --target toolchain \
    --tag "${WTW_TOOLCHAIN_IMAGE}" \
    --file "${wtw_repo_dir}/docker/Dockerfile" "${wtw_repo_dir}/docker"
docker run --rm --gpus all "${WTW_TOOLCHAIN_IMAGE}" \
    bash /opt/wtw/check_toolchain_env.sh
