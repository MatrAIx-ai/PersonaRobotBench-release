#!/usr/bin/env bash
# Reproduce Task 82 with the repository's configurable USD/Isaac launchers.
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

run_sim() {
  local script="$1"
  shift
  if [[ -n "${TASK82_GPU:-}" ]]; then
    bash scripts/isaac_python.sh "$script" --gpu "$TASK82_GPU" "$@"
  else
    bash scripts/isaac_python.sh "$script" "$@"
  fi
}

case "${1:-preview}" in
  build)
    bash scripts/usd_python.sh masonry_workbench/build_scene.py
    bash scripts/usd_python.sh masonry_workbench/validate.py
    ;;
  preview)
    run_sim scripts/inspect_document_tasks.py \
      --task 82 --layout all --camera Overview TopDown \
      --output outputs/task82_worksite --watchdog-timeout 300 --load-timeout 300
    ;;
  physics)
    OUTPUT_DIR="outputs/task82_physics/$(date -u +%Y%m%dT%H%M%SZ)"
    mkdir -p "$OUTPUT_DIR"
    for LAYOUT in initial A B; do
      PERSONA="$LAYOUT"
      [[ "$LAYOUT" != initial ]] || PERSONA=A
      run_sim masonry_workbench/run_task.py \
        --mode simulate --headless --steps 240 \
        --initial-layout "$LAYOUT" --persona "$PERSONA" \
        --report "$OUTPUT_DIR/$LAYOUT.json" --capture "$OUTPUT_DIR/$LAYOUT-rgb"
    done
    printf 'Physics reports: %s/%s\n' "$REPO_ROOT" "$OUTPUT_DIR"
    ;;
  gui)
    run_sim masonry_workbench/run_task.py --mode inspect
    ;;
  *)
    printf 'Usage: bash masonry_workbench/run_worksite.sh {build|preview|physics|gui}\n' >&2
    exit 2
    ;;
esac
