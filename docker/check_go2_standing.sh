#!/usr/bin/env bash
# Inspect and actuate the simulated Go2 in the verified Isaac Gym image.
set -euo pipefail
wtw_repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
wtw_isaacgym_image="${WTW_ISAACGYM_IMAGE:-wtw-go2:isaacgym-p4-cu128-py38}"
mkdir -p "${wtw_repo_dir}/outputs/diagnostics"
wtw_log_file="$(mktemp "${wtw_repo_dir}/outputs/diagnostics/go2-standing.XXXXXX.log")"
chmod a+r "${wtw_log_file}"
echo "Go2 standing check log: ${wtw_log_file}"
docker run --rm --gpus all --shm-size=2g \
    --hostname "$(hostname)" \
    --env DISPLAY="${DISPLAY}" \
    --env XAUTHORITY=/tmp/wtw.xauth \
    --env NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,display \
    --mount type=bind,source=/tmp/.X11-unix,target=/tmp/.X11-unix,readonly \
    --mount "type=bind,source=${XAUTHORITY},target=/tmp/wtw.xauth,readonly" \
    --env PYTHONDONTWRITEBYTECODE=1 \
    --mount "type=bind,source=${wtw_repo_dir},target=/workspace,readonly" \
    --workdir /workspace "${wtw_isaacgym_image}" \
    python -m scripts.diagnostics.check_go2_standing 2>&1 | tee "${wtw_log_file}"
