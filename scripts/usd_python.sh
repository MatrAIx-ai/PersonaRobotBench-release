#!/usr/bin/env bash
# Use USD without starting SimulationApp or requiring a GPU.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -n "${USD_PYTHON:-}" ]]; then
    exec "$USD_PYTHON" "$@"
fi
for CANDIDATE in "${ISAACSIM_PYTHON:-}" "$ROOT/.venv-preview/bin/python" "$ROOT/.venv-isaacsim/bin/python"; do
    if [[ -x "$CANDIDATE" ]] && "$CANDIDATE" -c 'from pxr import Usd' >/dev/null 2>&1; then
        exec "$CANDIDATE" "$@"
    fi
done
if python3 -c 'from pxr import Usd' >/dev/null 2>&1; then
    exec python3 "$@"
fi
# Binary installations ship a Python/ABI-matched USD library. Explicit selection
# wins; the sibling search supports a repository beside an unpacked installation.
shopt -s nullglob
for INSTALL in "${ISAACSIM_ROOT:-}" "$ROOT"/../isaacsim-* "$ROOT"/../isaac-sim*; do
    [[ -n "$INSTALL" && -x "$INSTALL/kit/python/bin/python3" ]] || continue
    for USD_LIB in "$INSTALL"/extscache/omni.usd.libs-*; do
        [[ -d "$USD_LIB/pxr" && -d "$USD_LIB/bin" ]] || continue
        USD_ENV_PATH="$USD_LIB/bin:$INSTALL/kit${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        if env PYTHONPATH="$USD_LIB" LD_LIBRARY_PATH="$USD_ENV_PATH" "$INSTALL/kit/python/bin/python3" -c 'from pxr import Usd' >/dev/null 2>&1; then
            exec env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$USD_LIB" LD_LIBRARY_PATH="$USD_ENV_PATH" "$INSTALL/kit/python/bin/python3" "$@"
        fi
    done
done
echo 'USD Python not found. Set USD_PYTHON to a Python with pxr, or ISAACSIM_ROOT to an existing Isaac Sim binary installation.' >&2
exit 1
