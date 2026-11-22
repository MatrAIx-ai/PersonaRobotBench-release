#!/usr/bin/env bash
# Standalone Isaac replay on R595/Blackwell; separate from V2D's Isaac 5.1 env.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
UV="${PRB_UV:-$ROOT/.tools/bin/uv}"
V2D="${V2D_ROOT:-$ROOT/../video_to_data}"
VENV="${PRB_ISAAC_VENV:-$ROOT/.venv-isaac6-v2d}"
if [[ ! -x "$UV" ]]; then
    echo 'Set PRB_UV to an installed uv executable.' >&2
    exit 1
fi
if [[ ! -f "$V2D/robotic_grounding/README.md" ]]; then
    echo 'Set V2D_ROOT to a separate nvidia-isaac/video_to_data checkout.' >&2
    exit 1
fi
mkdir -p "$ROOT/reports/logs"
"$UV" venv --python 3.12 --seed --allow-existing "$VENV"
"$UV" pip install --python "$VENV/bin/python" \
    'isaacsim[all,extscache]==6.0.1.0' pyarrow scipy imageio imageio-ffmpeg \
    --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match
export PATH="$ROOT/.tools/bin:$PATH"
git -C "$V2D" lfs install --local
git -C "$V2D" lfs pull --include='robotic_grounding/source/robotic_grounding/robotic_grounding/assets/human_motion_data/ego_recon/**,robotic_grounding/source/robotic_grounding/robotic_grounding/assets/meshes/sharpa_wave/**'
"$UV" pip check --python "$VENV/bin/python"
echo "Replay interpreter: $VENV/bin/python"
echo 'Run scripts/replay_v2d_isaac6.py --help for the bounded playback command.'
