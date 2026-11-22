#!/usr/bin/env bash
set -euo pipefail
if [[ $# -eq 0 || "${1:-}" == '-h' || "${1:-}" == '--help' ]]; then
  printf 'Usage: bash scripts/persona_run/v2d.sh CLIP_ID [persona_bridge.run options]\nExample: bash scripts/persona_run/v2d.sh 602 --source-persona-criteria reports/v2d_tasks/interface_snapshots/20261107/clip_602/criteria.json\nPaths are relative to the repository. Omit --output for an automatically unique run directory.\n'
  exit 0
fi
clip_id="$1"; shift
if [[ ! "$clip_id" =~ ^[1-9][0-9]*$ ]]; then
  printf 'CLIP_ID must be a positive integer.\n' >&2; exit 2
fi
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/run.sh" --subtask v2d --clip-id "$clip_id" "$@"
