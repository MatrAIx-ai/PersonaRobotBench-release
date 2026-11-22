#!/usr/bin/env bash
set -euo pipefail
if [[ $# -eq 0 || "${1:-}" == '-h' || "${1:-}" == '--help' ]]; then
  printf 'Usage: bash scripts/persona_run/prepare.sh CLIP_ID [V2D options]\nFreeze/check one package without model inference or Isaac startup.\n'
  exit 0
fi
clip_id="$1"; shift
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/v2d.sh" "$clip_id" --prepare-only "$@"
