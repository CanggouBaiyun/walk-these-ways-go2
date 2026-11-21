#!/usr/bin/env bash
# Inspect and actuate the simulated Go2 in the verified Isaac Gym image.
set -euo pipefail
wtw_repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
wtw_isaacgym_image="${WTW_ISAACGYM_IMAGE:-wtw-go2:isaacgym-p4-cu128-py38}"
mkdir -p "${wtw_repo_dir}/outputs/diagnostics"
wtw_log_file="$(mktemp "${wtw_repo_dir}/outputs/diagnostics/go2-joints.XXXXXX.log")"
chmod a+r "${wtw_log_file}"
echo "Go2 joint check log: ${wtw_log_file}"
docker run --rm --gpus all --shm-size=2g \
    --env PYTHONDONTWRITEBYTECODE=1 \
    --mount "type=bind,source=${wtw_repo_dir},target=/workspace,readonly" \
    --workdir /workspace "${wtw_isaacgym_image}" \
    python -m scripts.diagnostics.check_go2_joints 2>&1 | tee "${wtw_log_file}"
