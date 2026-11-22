#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
for ARG in "$@"; do
    if [[ "$ARG" == '--help' || "$ARG" == '-h' ]]; then
        exec python3 "$ROOT/view_scene.py" --help
    fi
done
exec bash "$ROOT/scripts/isaac_python.sh" "$ROOT/view_scene.py" "$@"
