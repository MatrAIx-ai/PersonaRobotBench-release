#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == '--help' || "${1:-}" == '-h' ]]; then
    echo 'Usage: bash install_isaacsim.sh'
    echo 'Installs Python 3.12, PyTorch 2.11.0/CUDA 12.8, and Isaac Sim 6.0.0.1 in this repository.'
    echo 'Requires Linux x86_64, python3 with pip, internet, disk space, and an NVIDIA driver.'
    exit 0
fi
if (( $# )); then echo 'Usage: bash install_isaacsim.sh' >&2; exit 2; fi
if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
    echo 'This installer supports Linux x86_64. For other systems use the official Isaac Sim installation instructions.' >&2
    exit 1
fi
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
mkdir -p installation_logs
exec > >(tee -a installation_logs/isaacsim-install.log) 2>&1
unset PYTHONPATH PYTHONHOME
export UV_PYTHON_INSTALL_DIR="$ROOT/.runtime/python"
export UV_CACHE_DIR="$ROOT/.runtime/uv-cache"
export UV_HTTP_TIMEOUT=300
export UV_LINK_MODE=copy
UV="$ROOT/.isaacsim-tools/bin/uv"
PYTHON_LAUNCHER="$ROOT/.venv-isaacsim/bin/python"
if [[ ! -x "$UV" ]]; then
    python3 -m pip install --target "$ROOT/.isaacsim-tools" 'uv==0.12.20'
fi
if [[ ! -x "$PYTHON_LAUNCHER" ]]; then
    "$UV" python install 3.12
    "$UV" venv --python 3.12 --seed "$ROOT/.venv-isaacsim"
fi
"$UV" pip install --python "$PYTHON_LAUNCHER" -r "$ROOT/requirements-torch.txt"
"$PYTHON_LAUNCHER" -m pip install --timeout 300 -r "$ROOT/requirements-isaacsim.txt"
"$PYTHON_LAUNCHER" -m pip check
"$PYTHON_LAUNCHER" -c 'from importlib.metadata import version; print("Isaac Sim:", version("isaacsim")); import torch; print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda)'
echo 'Installation complete. Run bash open_task.sh --task desk. Review the NVIDIA license prompt on first launch.'
