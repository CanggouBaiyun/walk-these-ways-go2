#!/usr/bin/env bash
set -euo pipefail

wtw_repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
wtw_image="${WTW_ISAACGYM_IMAGE:-wtw-go2:isaacgym-p4-cu128-py38}"

wtw_use_gamepad=false
wtw_headless=false
wtw_gamepad_device="${WTW_GAMEPAD_DEVICE:-}"
wtw_play_args=()
while (($#)); do
    case "$1" in
        --headless)
            wtw_headless=true
            wtw_play_args+=("$1")
            shift
            ;;
        --gamepad)
            wtw_use_gamepad=true
            wtw_play_args+=("$1")
            shift
            ;;
        --gamepad-device)
            if (($# < 2)); then
                echo "--gamepad-device requires a host input-device path" >&2
                exit 2
            fi
            wtw_gamepad_device="$2"
            shift 2
            ;;
        --gamepad-device=*)
            wtw_gamepad_device="${1#*=}"
            shift
            ;;
        *)
            wtw_play_args+=("$1")
            shift
            ;;
    esac
done

wtw_graphics_args=(--env NVIDIA_DRIVER_CAPABILITIES=compute,utility)
if ! "$wtw_headless"; then
    wtw_graphics_args=(
        --hostname "$(hostname)"
        --env "DISPLAY=${DISPLAY:?DISPLAY is required for the viewer}"
        --env XAUTHORITY=/tmp/wtw.xauth
        --env NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,display
        --mount type=bind,source=/tmp/.X11-unix,target=/tmp/.X11-unix,readonly
        --mount "type=bind,source=${XAUTHORITY:?XAUTHORITY is required for the viewer},target=/tmp/wtw.xauth,readonly"
    )
fi

wtw_device_args=()
if "$wtw_use_gamepad"; then
    if [[ -z "$wtw_gamepad_device" ]]; then
        wtw_gamepad_device="$(python3 "$wtw_repo_dir/go2_gym/utils/gamepad.py" --find-device)"
    fi
    if [[ ! -c "$wtw_gamepad_device" ]]; then
        echo "Gamepad device is not a character device: $wtw_gamepad_device" >&2
        exit 1
    fi
    wtw_device_args+=(--device "$wtw_gamepad_device:/dev/input/gamepad:r")
    wtw_play_args+=(--gamepad-device /dev/input/gamepad)
fi

mkdir -p "${wtw_repo_dir}/outputs"

docker run --rm --gpus all --shm-size=2g \
    "${wtw_device_args[@]}" \
    "${wtw_graphics_args[@]}" \
    --env PYTHONDONTWRITEBYTECODE=1 \
    --env PYTHONUNBUFFERED=1 \
    --mount "type=bind,source=${wtw_repo_dir},target=/workspace,readonly" \
    --mount "type=bind,source=${wtw_repo_dir}/outputs,target=/workspace/outputs" \
    --workdir /workspace \
    "${wtw_image}" \
    python -m scripts.play "${wtw_play_args[@]}"
