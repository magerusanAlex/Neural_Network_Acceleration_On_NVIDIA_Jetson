#!/usr/bin/env bash
# Rulează din Ubuntu WSL cu mediul separat, fără a schimba Pythonul de sistem.
set -euo pipefail
YOLO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
YOLO_PYTHON="${YOLO_PYTHON:-$HOME/.venvs/yolo26/bin/python}"
if [[ ! -x "$YOLO_PYTHON" ]]; then
    echo "Mediul WSL nu există: $YOLO_PYTHON" >&2
    exit 1
fi
export PATH="/usr/local/cuda/bin:$PATH"
cd "$YOLO_ROOT"
if [[ $# -eq 0 ]]; then
    set -- src/inference/seg_pipeline.py
fi
exec "$YOLO_PYTHON" "$@"
