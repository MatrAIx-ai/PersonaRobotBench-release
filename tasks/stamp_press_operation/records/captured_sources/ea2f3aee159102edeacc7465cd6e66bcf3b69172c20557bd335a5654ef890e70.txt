#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -n "${ISAACSIM_PYTHON:-}" ]]; then
    PYTHON_LAUNCHER="$ISAACSIM_PYTHON"
elif [[ -n "${ISAACSIM_ROOT:-}" ]]; then
    PYTHON_LAUNCHER="$ISAACSIM_ROOT/python.sh"
else
    PYTHON_LAUNCHER="$ROOT/.venv-isaacsim/bin/python"
fi
if [[ ! -x "$PYTHON_LAUNCHER" ]]; then
    echo 'Isaac Sim Python was not found. Run bash install_isaacsim.sh, or set ISAACSIM_PYTHON/ISAACSIM_ROOT.' >&2
    exit 1
fi
if ! command -v nvidia-smi >/dev/null || ! nvidia-smi >/dev/null 2>&1; then
    echo 'An active NVIDIA driver is required. Check nvidia-smi and the README system requirements.' >&2
    exit 1
fi
unset PYTHONPATH PYTHONHOME
exec "$PYTHON_LAUNCHER" "$@"
