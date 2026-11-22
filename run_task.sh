#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TASK="desk"
ARGS=()
while (( $# )); do
    case "$1" in
        --task)
            if (( $# < 2 )); then echo '--task needs a value' >&2; exit 2; fi
            TASK="$2"; shift 2 ;;
        *) ARGS+=("$1"); shift ;;
    esac
done
DIRECTORY="$(python3 "$ROOT/scripts/task_registry.py" "$TASK")"
PUBLIC_INSTRUCTION=0
for ARG in "${ARGS[@]}"; do
    if [[ "$ARG" == '--instruction-file' || "$ARG" == --instruction-file=* ]]; then
        PUBLIC_INSTRUCTION=1
    fi
done
for ARG in "${ARGS[@]}"; do
    if [[ "$ARG" == '--help' || "$ARG" == '-h' ]]; then
        if (( PUBLIC_INSTRUCTION )); then
            exec python3 "$ROOT/scripts/run_persona_bridge_task.py" --task "$TASK" "${ARGS[@]}"
        fi
        exec python3 "$ROOT/tasks/$DIRECTORY/run_task.py" --help
    fi
done
if (( PUBLIC_INSTRUCTION )); then
    # Validate binding and required sensors before checking or starting Isaac/GPU.
    python3 "$ROOT/scripts/run_persona_bridge_task.py" --task "$TASK" --validate-only "${ARGS[@]}"
    exec bash "$ROOT/scripts/isaac_python.sh" "$ROOT/scripts/run_persona_bridge_task.py" --task "$TASK" "${ARGS[@]}"
fi
exec bash "$ROOT/scripts/isaac_python.sh" "$ROOT/tasks/$DIRECTORY/run_task.py" "${ARGS[@]}"
