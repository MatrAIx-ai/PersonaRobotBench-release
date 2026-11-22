#!/usr/bin/env bash
# Use an installed Isaac Sim build's ABI-matched OpenUSD imaging libraries.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
shopt -s nullglob
for INSTALL in "${ISAACSIM_ROOT:-}" "$ROOT"/../isaacsim-* "$ROOT"/../isaac-sim*; do
    [[ -n "$INSTALL" && -x "$INSTALL/kit/python/bin/python3" ]] || continue
    for USD_LIB in "$INSTALL"/extscache/omni.usd.libs-*; do
        [[ -f "$USD_LIB/pxr/UsdImagingGL/__init__.py" ]] || continue
        exec env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$USD_LIB" \
            LD_LIBRARY_PATH="$USD_LIB/bin:$INSTALL/kit${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
            PXR_WORK_THREAD_LIMIT=4 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 \
            "$INSTALL/kit/python/bin/python3" "$@"
    done
done
echo 'OpenUSD imaging Python not found. Set ISAACSIM_ROOT to an Isaac Sim binary installation.' >&2
exit 1
