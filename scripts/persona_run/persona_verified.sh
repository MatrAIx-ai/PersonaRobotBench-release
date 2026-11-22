#!/usr/bin/env bash
# Two bounded source-persona episodes, followed by instruction-aligned scoring.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
if [[ $# != 1 ]]; then
  printf 'Usage: bash scripts/persona_run/persona_verified.sh /absolute/fresh/output\n' >&2
  exit 2
fi
PRB_VERIFIED_OUTPUT="$1"
if [[ "$PRB_VERIFIED_OUTPUT" != /* ]]; then
  printf 'Provide an absolute fresh output directory.\n' >&2
  exit 2
fi
"$PRB_RUN_PYTHON" scripts/persona_run/batch.py \
  --cases configs/persona_run/v2d_persona_verified.json \
  --output-root "$PRB_VERIFIED_OUTPUT" --no-render
"$PRB_RUN_PYTHON" scripts/summarize_v2d_persona_smoke.py \
  --runs "$PRB_VERIFIED_OUTPUT/001_clip658_persona" "$PRB_VERIFIED_OUTPUT/002_clip651_persona" \
  --out "$PRB_VERIFIED_OUTPUT/review"
