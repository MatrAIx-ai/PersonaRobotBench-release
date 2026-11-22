#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"
for argument in "$@"; do
    if [[ "$argument" == "--validate-only" || "$argument" == "--help" || "$argument" == "-h" ]]; then
        exec python3 scripts/run_scene_set.py "$@"
    fi
done
# Reuse an existing local Isaac launcher when the installer-managed venv is
# absent. Explicit ISAACSIM_PYTHON / ISAACSIM_ROOT always take precedence.
if [[ -z "${ISAACSIM_PYTHON:-}" && -z "${ISAACSIM_ROOT:-}" && ! -x "$REPO_ROOT/.venv-isaacsim/bin/python" && -x "$REPO_ROOT/.runtime/isaacsim-python" ]]; then
    export ISAACSIM_PYTHON="$REPO_ROOT/.runtime/isaacsim-python"
fi
exec bash scripts/isaac_python.sh scripts/run_scene_set.py "$@"
