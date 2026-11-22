#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
exec "$PRB_RUN_PYTHON" scripts/persona_run/summarize.py "$@"
