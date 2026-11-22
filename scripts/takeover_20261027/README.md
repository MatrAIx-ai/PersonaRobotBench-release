# Takeover operator tools (2026-10-27/28)

Exact copies of the operator scripts that finished the 150-ID B09/B12/B13 plan after the
coordinator takeover. They were executed from `outputs/claims/full_plan_20261022/takeover_20261027/`
(the evidence bundle keeps the same files; `final_reports_v2.py` records their hashes in
`evidence_manifest.json`). Paths are bound to the execution host checkout
`/home/yixuan41/prb-B12-20261019`; they are provenance for review, not a portable tool.

| Script | Role |
|---|---|
| `class_queue.py` | Sequential distinct first attempts for one validated signing class. Re-validates the frozen contract, semantic control gate and class physical gate before every episode, then runs the inference audit, frozen checker, dense hand/body guard, saved-state render and raw contact sheet. Usage-limit failures pause as infrastructure; it never marks a visual review or adopts a PASS. |
| `pending_reviews.py`, `wait_ready.sh`, `make_sheets.py` | List episodes awaiting review, wait until render and raw sheet exist, and tile the near/raw review sheets that are actually viewed. |
| `adopt_pass.py` | After an actual image review: asserts every frozen term and the guard passed, writes `visual_review.json` and calls `scripts/full_plan_adopt_sign.py`. |
| `build_failure_input.py`, `close_failure.py` | Measured failure evidence (failed terms, metrics, guard, Cartesian readback, committed model actions, class positive control) plus the reviewer's causal sentence; closes the ID as `TASK_FAIL_DIAGNOSED` with assessed repairs. |
| `close_runtime_failure.py` | Closes episodes whose model-selected action was rejected by the bounded solver, from the failed-execution receipt audit. |
| `score_controls.py` | Scores already executed physical controls under a frozen checker and guard for class gates. |
| `b09_upstream_source_evidence.py` | Read-only `git show` reconciliation of B09 source-resource gaps against `origin/pilot/real-human-persona`. |
| `final_reports_v2.py` | Rebuilds every handoff table and draft from the locked ledger without changing any disposition. |
| `finalize_state.py` | After every ID is terminal: records disposed class states (prior summaries kept) and final progress counts. |

No thresholds, checkers or contracts are defined here; those are the versioned `scripts/signing_*.py`
modules and the frozen contracts in the evidence bundle.
