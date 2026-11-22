# Bounded Codex request identity retry

This policy is disabled by default. For a **new** unified clip17 walking,
clip77 stepping, or clip338 signing job only, prefix its existing launch command with
`PRB_CODEX_IDENTITY_RETRIES=1`. Direct broker callers may use `--identity-retries 1`.
Do not set the environment variable for a whole cohort. With this opt-in, any task
other than `v2d_g1_clip17_walking`, `v2d_clip77_step_in_place`, or
`v2d_clip338_sign_deaf_humanoid` is rejected
before inference. API requests retain their existing behavior.

One additional fresh Codex inference is eligible only when a completed model
message matches the saved response, the response has a nonempty wrong request ID,
and every other original schema/model/effort check passes. Malformed JSON,
missing IDs, wrong models, invalid actions and failed calls remain terminal.
The second invocation receives byte-identical request, observation, prompt and
schema. Only its output path changes. No model output ID is repaired, and no
response or error is published while the retry is pending. The complete original
schema and provenance checks must pass before the selected output is delivered.

The original request deadline, stopping/draining state and quota check still
apply. A durable locked reservation ledger counts both attempts against the
existing `--max-requests` limit; that limit is never increased. A recovery can
therefore leave fewer calls available for later decisions. Reservations survive
restarts, and incomplete attempts fail closed instead of being launched again.
Budget rejection before invocation counts zero calls. Started invocations count
even if they fail; successful two-attempt recovery counts two calls and one
accepted simulator decision.

Both attempt snapshots live under `identity_attempts/0` and `identity_attempts/1`.
Each retains its raw response, event stream, stderr, inputs and invocation receipt.
The canonical receipt selects attempt1 and binds every evidence file hash plus
both usage records and their total. Successful-delivery retries reuse those bytes.
A second invalid response retains both attempts and publishes a terminal error.
It cannot pass the execution auditors.

The unified native provider audit, walking evidence audit and component/sign
inference audit verify both snapshots and report actual invocation counts.
The lossless `v2d_action_archive.py` archive retains both snapshots and marks the
rejected response as unauthorized. A response alone never proves execution.
Legacy standalone exporters that equate decisions with calls are outside this
policy's supported review path; use the updated unified audits and lossless
archive. ARCTIC, contact and unrelated task contracts are intentionally excluded
until their distinct accounting contracts are updated and tested.

Validation is CPU-only with synthetic completions and HTTP mocks. It covers
successful correction, second rejection, identity-only eligibility, expiry,
draining, missing completion evidence, immutable replay, cap exhaustion, accurate
counts, unsupported task preflight, API behavior, audit tampering and archive
preservation. No task success, physical validity or source-persona score is implied.

Clip77 was added after a retained fourth response omitted one character from
its request ID. Three prior model decisions had already executed. That original
attempt remains ERROR and contributes no valid task/persona execution. New gait
reports preserve accepted decisions even on exceptions and include the original
broker error plus invocation accounting. The retry changes neither gait actions
nor its fixed task/history criteria; both inference attempts consume the existing
eight-call cap. Other B10 IDs are not opted in.
