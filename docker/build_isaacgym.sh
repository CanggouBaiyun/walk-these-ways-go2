#!/usr/bin/env bash
# Run on the host. The NVIDIA package must already have been obtained locally.
set -euo pipefail

wtw_repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
wtw_isaacgym_dir="${WTW_ISAACGYM_DIR:-${wtw_repo_dir}/resources/local/downloads/IsaacGym_Preview_4_Package/isaacgym}"
wtw_torch_image="${WTW_TORCH_IMAGE:-wtw-go2:torch231-cu128-py38}"
wtw_isaacgym_image="${WTW_ISAACGYM_IMAGE:-wtw-go2:isaacgym-p4-cu128-py38}"
for wtw_required_file in python/setup.py python/LICENSE.txt \
    docs/_sources/release-notes.rst.txt \
    python/isaacgym/_bindings/linux-x86_64/gym_38.so \
    python/isaacgym/_bindings/linux-x86_64/libPhysXGpu_64.so; do
    if [[ ! -f "${wtw_isaacgym_dir}/${wtw_required_file}" ]]; then
        echo "Missing Isaac Gym file: ${wtw_isaacgym_dir}/${wtw_required_file}" >&2
        echo "Set WTW_ISAACGYM_DIR to the extracted isaacgym directory." >&2
        exit 2
    fi
done
if ! grep -Fq '1.0.preview4' "${wtw_isaacgym_dir}/docs/_sources/release-notes.rst.txt"; then
    echo "The local package does not identify itself as Preview 4." >&2
    exit 2
fi
if ! docker image inspect "${wtw_torch_image}" >/dev/null 2>&1; then
    echo "Local base image missing: ${wtw_torch_image}. Run docker/build_pytorch.sh first." >&2
    exit 2
fi
wtw_isaacgym_dir="$(realpath -- "${wtw_isaacgym_dir}")"
docker build --progress=plain --pull=false \
    --build-arg "WTW_TORCH_IMAGE=${wtw_torch_image}" \
    --build-context "isaacgym=${wtw_isaacgym_dir}" \
    --tag "${wtw_isaacgym_image}" \
    --file "${wtw_repo_dir}/docker/Dockerfile.isaacgym" "${wtw_repo_dir}/docker"

mkdir -p "${wtw_repo_dir}/outputs/diagnostics"
wtw_log_file="$(mktemp "${wtw_repo_dir}/outputs/diagnostics/isaacgym-build.XXXXXX.log")"
chmod a+r "${wtw_log_file}"
echo "GPU simulation log: ${wtw_log_file}"
# Separate Python processes isolate PhysX teardown between environment counts;
# gymtorch's build cache is reused inside this one temporary container.
docker run --rm --gpus all --shm-size=2g "${wtw_isaacgym_image}" \
    bash -c 'set -euo pipefail; for wtw_count in 1 16 128; do python /opt/wtw/check_isaacgym.py --num-envs "$wtw_count"; done' \
    2>&1 | tee "${wtw_log_file}"
