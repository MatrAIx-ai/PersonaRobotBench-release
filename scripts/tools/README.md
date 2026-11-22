# WLASL sign tools

Helpers around the sign adapter (`scripts/components_sign_humanoid*.py`). Run every script from the worktree root; they resolve paths from the current directory.

- `make_*_contract.py`: write a gloss's base contract from the MOTHER template and the ASL-LEX release; refuse to overwrite. By-clip contracts are derived with `scripts/build_wlasl_yes_clip_contract.py`.
- `emulate_controls.py <contract> <new scene dir> [mode ...]`: run a contract's scripted controls on the CPU kinematic emulator and compare with `controls_required` (exit 1 on a mismatch). Every batch below ran this before any physical run.
- `summarize_sign_runs.py <run dir name> ...` and `wlasl_summary.py <out.md>`: report-ready summaries read from stored records; nothing is rescored.
- `postprocess_sign.py <run dir> [label]`: the inference-and-action audit and the measured replay render of a finished episode, with the job's frozen scripts.
- `batches/`: the batch scripts as they ran (host paths included). Each runs the sign tests first, then the physical controls, and makes a model request only for contracts whose controls matched; a Codex usage-limit error stops the batch.
