#!/usr/bin/env bash
# Use the verified Python/PyTorch image for the M1 learning exercise.
set -euo pipefail
wtw_repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
wtw_image="${WTW_ISAACGYM_IMAGE:-wtw-go2:isaacgym-p4-cu128-py38}"
mkdir -p "${wtw_repo_dir}/outputs/diagnostics"
wtw_log_file="$(mktemp "${wtw_repo_dir}/outputs/diagnostics/ppo-study.XXXXXX.log")"
chmod a+r "${wtw_log_file}"
echo "M1 PPO study log: ${wtw_log_file}"
docker run --rm --gpus all --shm-size=2g \
    --env PYTHONDONTWRITEBYTECODE=1 --env PYTHONUNBUFFERED=1 \
    --mount "type=bind,source=${wtw_repo_dir},target=/workspace,readonly" \
    --workdir /workspace "${wtw_image}" \
    python -m scripts.diagnostics.study_ppo --device cuda:0 "$@" 2>&1 | tee "${wtw_log_file}"
