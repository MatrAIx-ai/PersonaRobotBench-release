#!/usr/bin/env bash
# Default: the original task100 profile/memory workflow.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
exec "$PRB_RUN_PYTHON" -m persona_bridge.run "$@"
