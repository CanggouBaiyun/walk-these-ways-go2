#!/usr/bin/env bash
# Runs inside the toolchain image, after the host grants GPU access.
set -euo pipefail

python -c 'import sys, numpy; assert sys.version_info[:2] == (3, 8); print("Python:", sys.version.split()[0]); print("NumPy:", numpy.__version__)'
nvcc --version
wtw_check_dir="$(mktemp -d)"
trap 'rm -rf "${wtw_check_dir}"' EXIT
nvcc -arch=sm_120 /opt/wtw/cuda_smoke.cu -o "${wtw_check_dir}/cuda_smoke"
"${wtw_check_dir}/cuda_smoke"
