#!/usr/bin/env bash
# Memory mapping by default; add --policy to execute the existing robot runner.
set -euo pipefail
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/run.sh" --subtask task100 "$@"
