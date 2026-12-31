#!/usr/bin/env bash
# Pregătește mediul utilizatorului. Nu instalează drivere și nu folosește sudo.
set -euo pipefail
YOLO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
YOLO_UV_DIR="$HOME/.local/share/yolo-bootstrap"
YOLO_ENV="$HOME/.venvs/yolo26"
if [[ ! -x "$YOLO_UV_DIR/bin/uv" ]]; then
    python3 -m pip install --target "$YOLO_UV_DIR" uv
fi
"$YOLO_UV_DIR/bin/uv" python install 3.11
if [[ ! -x "$YOLO_ENV/bin/python" ]]; then
    "$YOLO_UV_DIR/bin/uv" venv --python 3.11 --seed "$YOLO_ENV"
fi
"$YOLO_UV_DIR/bin/uv" pip install --python "$YOLO_ENV/bin/python" \
    torch==2.6.0+cu124 torchvision==0.21.0+cu124 --index https://pypi.org/simple \
    --default-index https://download.pytorch.org/whl/cu124 --index-strategy unsafe-best-match
mkdir -p "$HOME/tmp-pip"
TMPDIR="$HOME/tmp-pip" "$YOLO_ENV/bin/python" -m pip install --no-cache-dir \
    --extra-index-url https://pypi.nvidia.com -r "$YOLO_ROOT/requirements/wsl.txt"
"$YOLO_ENV/bin/python" -c 'import torch, tensorrt; print("PyTorch:", torch.__version__); print("TensorRT:", tensorrt.__version__); assert torch.cuda.is_available(); print("GPU:", torch.cuda.get_device_name(0))'
echo "Mediu pregătit. Folosește bash scripts/run_wsl.sh din proiect."
