#!/usr/bin/env bash
# Restore the local parts of the B11 runtime that a new container loses: EGL, Isaac, walking assets.
set -euo pipefail
ROOT="$(git rev-parse --show-toplevel)"; cd "$ROOT"
VENV=/opt/prb/.venv-isaac6-v2d
apt-get install -y --no-install-recommends libegl1 libopengl0  # NVIDIA's Vulkan entry point needs libEGL.so.1
if [ ! -x "$VENV/bin/python" ]; then
    export UV_PYTHON_INSTALL_DIR=/opt/prb/python UV_CACHE_DIR=/opt/prb/uv-cache UV_HTTP_TIMEOUT=300 UV_LINK_MODE=copy
    uv python install 3.12
    uv venv --python 3.12 --seed "$VENV"
    uv pip install --python "$VENV/bin/python" -r requirements-torch.txt
    "$VENV/bin/python" -m pip install --timeout 300 -r requirements-isaacsim.txt
    "$VENV/bin/python" -m pip install -r success_check/requirements.txt
fi
[ -f outputs/v2d_tasks/_g1_walk_dev/assets/manifest.json ] || "$VENV/bin/python" scripts/v2d_g1_fetch.py
cat <<EOF
export PRB_ISAAC_PYTHON=$ROOT/.venv-isaac6-v2d/bin/python PRB_RUNTIME_ROOT=$ROOT PRB_RUNTIME_DEPS=none PYTHONPATH=scripts:. V2D_OWNER=rain305f
export PATH=\$(dirname "\$(ls -d /root/.vscode-server/extensions/openai.chatgpt-*/bin/linux-x86_64/codex | tail -1)"):\$PATH
EOF
