#!/usr/bin/env bash
# Installs the environment with uv and checks that PyTorch sees the GPU.
set -euo pipefail
cd "$(dirname "$0")"
command -v uv >/dev/null || { echo "uv not found: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }
uv sync
uv run python - <<'PY'
import torch, onnxruntime as ort
print("torch", torch.__version__, "| GPU:", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
print("onnxruntime providers:", ort.get_available_providers())
PY
