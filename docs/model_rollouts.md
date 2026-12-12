# Compare model skill planners on the 100 release tasks

This interface lets another researcher supply their own API credentials and run
Gemini 4 Argon, Claude Opus 5.5, and Claude Fable 5.1 on the current release task
packages. Planning and reporting work without API keys. **Only `run` makes paid
API calls.** The [archived results](../results/README.md) document earlier cohorts
and their own settings. The `fable5.1` CLI profile specifies Fable 5.1, while the
archived Fable cohort used Fable 5.2.

| CLI profile | Official API model | Credential environment |
|---|---|---|
| `gemini4` | `gemini-4-argon` | `GEMINI_API_KEY` |
| `opus5.5` | `claude-opus-5-5` | `ANTHROPIC_API_KEY` |
| `fable5.1` | `claude-fable-5-1` | `ANTHROPIC_API_KEY` |

These IDs and payloads follow the [Gemini model documentation](https://ai.google.dev/gemini-api/docs/models/gemini-4-argon),
[Opus 5.5 documentation](https://platform.claude.com/docs/en/models/opus-5-5/overview),
and [Fable 5.1 documentation](https://platform.claude.com/docs/en/models/fable-5-1/whats-new-fable-5-1).
Account access and quotas belong to the person running the comparison.

## What is evaluated

The model receives the same structured instruction, persona conditioning,
measured simulator state, available skill schemas and **privileged reference
goals**. It chooses skill arguments and replans from measured execution feedback.
Existing IK/RRT and native joint controllers execute those choices in real
PhysX; the original task evaluator grades the recorded episode.

Label the result **privileged assisted skill planning**. It is not an RGB-only,
end-to-end motor policy or a test of discovering hidden persona goals. Walking,
grasp, fixture and task-specific motion assists are disclosed in the RPC request
and recording. Some native tasks use parameterized motion profiles, so controller
capability remains part of the measured system. Original scenes and success
thresholds are preserved. No model writes scene state or changes an evaluator.

A new run of this CLI freezes all 100 current task packages and all authored
personas, with **10 seeds per persona per model**. Each model gets the same seeds,
`high` effort label, 10 model decisions, 64 executed actions and 32,768 output
tokens per decision. Effort labels and tokenizers differ between providers;
equal labels are not equal compute. Native task time limits remain active.
Seeds 100–109 are existing training/development layouts, so this comparison does
not establish held-out generalization. The result does not include visual review.

## Install and configure

Use Linux, a supported NVIDIA driver and the repository's Isaac Sim 6 installation
described in the [main setup instructions](../README.md). The HTTP broker uses
Python's standard library; there is no Google or Anthropic SDK dependency.

```bash
python3 -m venv .venv-models
source .venv-models/bin/activate
pip install -r requirements-benchmark.txt

# Copy this template outside the repository, edit it, then load it locally.
cp configs/model_rollouts.env.example "$HOME/prb-models.env"
# Edit $HOME/prb-models.env with your own API keys and Isaac python.sh path.
source "$HOME/prb-models.env"
```

Keys are read only from the broker environment and are removed from the Isaac
worker environment. They are never CLI arguments or recorded request headers.
Do not commit a filled credential file. This interface uses the official Google
and Anthropic endpoints; it does not require the benchmark author's accounts.

## Freeze, inspect, run, resume

Finish source edits before creating the plan. Code, native criteria, specs,
metadata and scene text are hash-bound to it. Planning requires no credentials
and does not start Isaac Sim.

```bash
python scripts/model_rollouts.py plan --out runs/models-release
python scripts/model_rollouts.py doctor --plan runs/models-release/plan.json

# First run a single slot as a local API + simulator smoke check.
python scripts/model_rollouts.py run \
  --plan runs/models-release/plan.json --isaac-python "$ISAACSIM_PYTHON" \
  --models gemini4 --tasks 18 --max-episodes 1

# Continue all planned models/tasks. Completed successes AND failures are skipped.
python scripts/model_rollouts.py run \
  --plan runs/models-release/plan.json --isaac-python "$ISAACSIM_PYTHON"
```

For one model, use `plan --models opus5.5 --out runs/opus-release`. Select tasks
or models in `run` to execute in stages; the fixed full denominator is retained.
An incomplete cohort's headline success rate remains null. After changing model
budgets or source code, create a new plan/output directory and do not pool it
with the previous cohort.

Episodes run serially in fresh Isaac processes, without cameras or RTX rendering.
The existing guard limits process-tree RSS to 6.5 GiB, reserves 3 GiB of host
memory and applies the frozen wall limit (default 7,200 seconds). These are guard
limits, not guaranteed peak usage. The supervisor uses a per-GPU lock for other
instances of this interface. Avoid running another simulator on the same GPU.

API credential, quota, transport, simulator and resource failures stop execution
as **unscored infrastructure errors**. Fix the cause and explicitly pass
`--retry-infra-errors`; the old attempt is archived under `infra_attempts/`.
Completed model-policy failures are never rerun to seek a success. A process
interruption can leave a `running` slot: inspect the logs and terminate orphaned
workers before making a deliberate recovery; it is never silently overwritten.
Then use `recover --plan runs/models-release/plan.json --attempt ATTEMPT_ID`.
Recovery checks recorded process identities and the broker lock, preserves the
old status, and classifies surviving evidence without calling a model. If the
result is `infra_error`, an explicit `run --retry-infra-errors ...` archives it
before retrying. An already completed success or failure cannot be recovered or
resampled.
Only HTTP 429/5xx transport responses receive bounded retries. Refusals, malformed
actions and token-budget truncation are model-policy failures, not retryable API
outages. An API timeout may already have incurred provider charges.

## Generate success-rate reports

```bash
python scripts/model_rollouts.py report --plan runs/models-release/plan.json
```

JSON, CSV and Markdown reports include model/task/persona coverage, goal success,
physical fidelity, process validity, timeouts and infrastructure/policy failures.
The primary successful slot requires:

```text
real physics AND not an evaluation fixture AND personalized goal success
AND process validity AND no failed process preference check
AND faithful execution AND no timeout AND no controller error
```

A refusal or invalid policy after a real model response fails its planned slot.
Infrastructure errors and missing slots leave the cohort incomplete. For each
complete model cohort, compute each persona's successes/10, average personas
within each task, then average the 100 task means. Also retain the episode-level
micro average; tasks with more personas receive more weight in that secondary
metric. Partial/covered-subset statistics are labelled separately and must not be
reported as the benchmark's full-100-task average.

Every counted completion retains `episode.npz`, the native `result.json`, the
task/persona/seed/plan binding, controller requests/responses, sanitized official
API bodies, provider request IDs, usage and SHA-256 receipts. Reporting checks
these bindings and hashes; it rejects edited artifacts or another model's result.
Reports do not import historical scripted-expert scores or selected Astra demos.
Provider-reported model IDs are retained; this is provenance from the API, not
cryptographic attestation of provider internals.
An API-reported model ID must match the configured ID. A provider can still
update the internals behind an unchanged alias; an ID alone does not guarantee
an immutable weights snapshot. Store the run date and provider response metadata
with any published result.

## Implementation and validation scope

`scripts/model_rollouts.py` owns frozen planning, process supervision and reports;
`scripts/model_broker.py` services the existing file-RPC controller. All models
use the same prompt and small JSON envelope, with the complete task-local action
schema validated locally. The envelope avoids provider union/schema limits
without weakening robot action validation. Claude uses adaptive thinking and
does not force tool calls; Gemini uses `generateContent` JSON output.

Offline tests cover provider requests, model identity, HTTP/error classification,
evidence hashes, fixed denominators and source binding. CPU task loading is
checked across the 100 current packages. Live paid API calls and a full physical
100-task run remain the responsibility of the researcher deploying the interface;
successful offline preflight is not evidence that a task has been physically
completed by one of these models.

The [interface validation record](../validation/model_rollout_interface.json)
records the completed offline checks and remaining physical runtime uncertainty,
including Task20 contact filtering and Task36 receiver-hand behavior. Run a
small local API/simulator smoke cohort before starting the full comparison.
