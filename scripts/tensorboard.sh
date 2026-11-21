#!/usr/bin/env bash
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
runtime_python="${WTW_TENSORBOARD_PYTHON:-python3}"
compat="${WTW_TENSORBOARD_COMPAT:-}"
if [[ -n "$compat" ]]; then
    export PYTHONPATH="$compat${PYTHONPATH:+:$PYTHONPATH}"
fi
mkdir -p "$repo/resources/local/tensorboard"
sync_pid="$repo/resources/local/tensorboard/sync.pid"
if ! test -s "$sync_pid" || ! kill -0 "$(cat "$sync_pid")" 2>/dev/null; then
    nohup "$runtime_python" "$repo/scripts/live_tensorboard.py" --prepare-references \
        > "$repo/resources/local/tensorboard/sync.log" 2>&1 < /dev/null &
    echo "$!" > "$sync_pid"
fi
exec "$runtime_python" -m tensorboard.main \
    --logdir "$repo/resources/local/tensorboard/events" \
    --host 127.0.0.1 --port 6006 --reload_interval 5 \
    --samples_per_plugin scalars=20000 "$@"
