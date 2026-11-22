#!/usr/bin/env bash
# Exact121 auxiliary controls only; never model inference or source replay.
set -euo pipefail
if [[ $# -ne 3 || $1 != --execute-controls ]]; then
  echo "Usage: bash scripts/qualify_food121_controls.sh --execute-controls PRODUCER_CHECKOUT FRESH_OUTPUT" >&2
  exit 2
fi
prb_recipe=$(cd -- "$(dirname -- "$0")" && pwd)
exec bash "$prb_recipe/qualify_food_native_controls.sh" --execute-controls 121 "$2" "$3"
