#!/usr/bin/env bash
# Reuse the configured runtime Python for offline NumPy/checker dependencies.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
exec "$PRB_RUN_PYTHON" scripts/v2d_rescore_archive.py "$@"
