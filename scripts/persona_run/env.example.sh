# Copy to .env.persona_run.sh at the repository root, then edit these paths.
# This file is sourced by scripts/persona_run/*.sh.
# Default Codex backend uses included-plan login; API mode requires its own key.
# Default: runtime and data are installed inside this checkout.
export PRB_RUNTIME_ROOT="${PRB_RUNTIME_ROOT:-$PRB_REPO_ROOT}"
export PRB_DATA_ROOT="${PRB_DATA_ROOT:-$PRB_REPO_ROOT}"
export PRB_ISAAC_PYTHON="${PRB_ISAAC_PYTHON:-$PRB_RUNTIME_ROOT/.venv-isaac6-v2d/bin/python}"
export PRB_RUN_PYTHON="${PRB_RUN_PYTHON:-$PRB_ISAAC_PYTHON}"
export PRB_GPU_INDEX="${PRB_GPU_INDEX:-0}"
# Shared installation example on PaperMachine:
# export PRB_RUNTIME_ROOT=/home/haichao/code/PersonaRobotBench
# export PRB_DATA_ROOT=/home/haichao/code/persona_pilot_staging
# export PRB_ISAAC_PYTHON="$PRB_RUNTIME_ROOT/.venv-isaac6-v2d/bin/python"
# export PRB_RUN_PYTHON="${PRB_RUN_PYTHON:-$PRB_ISAAC_PYTHON}"
# Optional: an existing driver-library launcher, dependency directory, shared lock.
# export PRB_ISAAC_WRAPPER=/absolute/path/to/run_with_local_driver.sh
# export PRB_RUNTIME_DEPS=/absolute/path/to/python_deps
# export PRB_ISAAC_LOCK="$PRB_RUNTIME_ROOT/outputs/scale100/isaac_queue.lock"
# Use the literal 'none' to disable automatic wrapper/dependency discovery.
# API mode: choose --backend api on the doctor/runner. Keep actual credentials
# in the caller's exported environment or an untracked private environment file.
# Never put a credential in a URL or command-line argument.
# export PRB_ASTRA_BACKEND=api
# export PRB_ASTRA_API_KEY_ENV=OPENAI_API_KEY
# export PRB_ASTRA_API_BASE_URL_ENV=OPENAI_BASE_URL
# export OPENAI_BASE_URL=https://api.openai.com/v1
# For a Chat Completions-only service, use its /v1 base and explicitly select:
# export PRB_ASTRA_API_PROTOCOL=chat_completions
# export PRB_ASTRA_API_MAX_COMPLETION_TOKENS=4096
# Optional pre-created, persistent request cap (never contains a credential):
# export PRB_ASTRA_API_BUDGET_FILE=/absolute/path/to/run/api_budget.json
# Export OPENAI_API_KEY privately before live execution; doctor checks presence
# only and makes no API request. CPU --prepare-only does not require a key.
# Optional existing native walking/gesture inputs outside this checkout.
# Controls must validate the current unchanged driver/checker; no auto-generation.
# export PRB_WALKING_CONTROLS=/absolute/path/to/walking_controls.json
# export PRB_WALKING_ASSETS=/absolute/path/to/g1_walking_assets
# export PRB_GESTURE_CONTROLS=/absolute/path/to/gesture_controls.json
# export PRB_GESTURE_ASSETS=/absolute/path/to/g1_sharpa_assets
