#!/usr/bin/env bash
# Shared by the launchers. Paths passed to them are relative to the repository.
set -euo pipefail
PRB_REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
export PRB_REPO_ROOT
PRB_ENV_FILE="${PRB_ENV_FILE:-$PRB_REPO_ROOT/.env.persona_run.sh}"
if [[ -f "$PRB_ENV_FILE" ]]; then
  # This is your local shell configuration, never a downloaded remote script.
  source "$PRB_ENV_FILE"
fi
cd -- "$PRB_REPO_ROOT"
if [[ -z "${PRB_RUN_PYTHON:-}" ]]; then
  if [[ -n "${PRB_ISAAC_PYTHON:-}" ]]; then
    PRB_RUN_PYTHON="$PRB_ISAAC_PYTHON"
  elif [[ -x "${PRB_RUNTIME_ROOT:-$PRB_REPO_ROOT}/.venv-isaac6-v2d/bin/python" ]]; then
    PRB_RUN_PYTHON="${PRB_RUNTIME_ROOT:-$PRB_REPO_ROOT}/.venv-isaac6-v2d/bin/python"
  else
    PRB_RUN_PYTHON="$(command -v python3 || true)"
  fi
fi
if [[ -z "$PRB_RUN_PYTHON" ]] || ! command -v -- "$PRB_RUN_PYTHON" >/dev/null 2>&1; then
  printf 'Python not found: set PRB_RUN_PYTHON or PRB_ISAAC_PYTHON in %s\n' "$PRB_ENV_FILE" >&2
  exit 2
fi
export PRB_RUN_PYTHON
