#!/usr/bin/env bash
# Rulează din Ubuntu WSL cu mediul separat, fără a schimba Pythonul de sistem.
set -euo pipefail
SSC_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SSC_PYTHON="${SSC_PYTHON:-$HOME/.venvs/ssc-yolo26/bin/python}"
if [[ ! -x "$SSC_PYTHON" ]]; then
    echo "Mediul WSL nu există: $SSC_PYTHON" >&2
    exit 1
fi
export PATH="/usr/local/cuda/bin:$PATH"
cd "$SSC_ROOT"
if [[ $# -eq 0 ]]; then
    set -- src/inference/seg_pipeline.py
fi
exec "$SSC_PYTHON" "$@"
