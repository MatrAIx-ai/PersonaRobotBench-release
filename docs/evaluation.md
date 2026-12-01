# Evaluation guide

PersonaRobotBench contains **100 registered tasks (IDs 1–100) and 217 authored
persona cases**. Each task uses a shared initial scene and request; the selected
persona changes what counts as correct behavior. Cases A, B, C and D are local
to a task, not persistent people shared across the benchmark. See the
[task index](tasks.md) for the current packages and case IDs. Development
backups are excluded from these totals.

## What a score means

The task's native evaluator checks the selected persona's requirements. These
can concern object choice, placement, a setting, or the way an action is
performed. Some tasks require trajectory or contact evidence even when all
personas want the same final state.

**Personalized success** means satisfying the selected user's requirements.
General task progress, where provided by the task, is a separate diagnostic:
delivering a bottle can make progress while delivering the wrong drink still
fails the persona. A reference goal scene or passing geometry check alone does
not establish physical robot completion. Consult each package's evaluation and
evidence sections in the [task index](tasks.md).

## Choose the evaluation interface

| Interface | Policy inputs and outputs | Scope |
|---|---|---|
| [Current model comparison](model_rollouts.md#what-is-evaluated) | Structured simulator state, persona conditioning, explicit privileged reference goals and available skill schemas; the model selects assisted skills | **Privileged assisted skill planning**. Existing IK/RRT and task controllers execute the selected actions in PhysX. |
| [Public robot-policy interface](persona_policy_interface.md#run-through-the-public-policy-interface) | Compiled instruction, actual RGB observations and measured robot joints; a model adapter returns named joint targets | Supports sensor-based policy integration. Each model needs its own preprocessing, action decoder and robot mapping. |

These interfaces expose different information and control responsibilities.
For a joint-target robot policy, see [Evaluating a robot policy](policy_evaluation.md).
The Isaac task runner evaluates the authored layout and has no seed argument;
multi-seed scores come from the benchmark backend.
Report the interface, conditioning, controller assists, source revision and
simulator version with every result. The assisted comparison is not an RGB-only
or end-to-end motor-policy score. The public policy API excludes hidden persona
records, reference goal poses and scoring results; it is not a filesystem sandbox.

## Models and planned coverage

The primary research targets are **Astra, Opus 5.5, Fable 5.1 and Gemini 4**.
Current execution paths differ:

| Target | Current repository path |
|---|---|
| Astra | Evaluated through a separate Astra cohort; not a profile in the unified official-API comparison CLI |
| Opus 5.5 | `opus5.5` in the [model rollout CLI](model_rollouts.md) |
| Fable 5.1 | `fable5.1` in the [model rollout CLI](model_rollouts.md) |
| Gemini 4 | `gemini4` in the [model rollout CLI](model_rollouts.md) |

The comparison plans **10 trials per persona: 2,170 slots per model**. The
current three-profile CLI therefore plans 6,510 slots. Evaluating all four
research targets under the same protocol would require 8,680 slots; historical
Astra demos do not fill those slots. Default seeds 100–109 are development
layouts and do not establish held-out generalization.

The primary aggregate averages trials within each persona, personas within each
task, then the 100 task means. Reports also retain an episode-level micro
average. A counted success requires verified physical execution, the persona's
goal, process validity and faithful execution, without a timeout or controller
error. Model-policy failures remain failures; missing and infrastructure-error
slots leave the full cohort incomplete. **An incomplete run is not a full
benchmark score or leaderboard result.** Selected successful videos and scripted
controllers are evidence for their recorded scope, not substitute model trials.
See the [reporting protocol](model_rollouts.md#generate-success-rate-reports).

## Start with offline checks

From the repository root, list the catalog and check package layout, local links,
instruction compilation and persona bindings without starting Isaac Sim:

```bash
python3 -m persona_bridge catalog
python3 scripts/validate_task_layout.py
```

After installing the [benchmark requirements](../requirements-benchmark.txt),
freeze and inspect a comparison plan without API credentials:

```bash
python3 scripts/model_rollouts.py plan --out runs/models-release
python3 scripts/model_rollouts.py doctor --plan runs/models-release/plan.json
```

Follow [model setup](model_rollouts.md#install-and-configure) and
[run/resume instructions](model_rollouts.md#freeze-inspect-run-resume) to configure
your own credentials and Isaac installation, then begin with one smoke episode.
The `run` command makes paid API calls and starts physical simulation. Generate
JSON, CSV and Markdown reports from retained evidence with:

```bash
python3 scripts/model_rollouts.py report --plan runs/models-release/plan.json
```

## Current validation boundaries

- Catalog and interface checks establish package consistency, not successful
  policy execution across all 100 tasks. The new runtime adapters have not had a
  fresh all-task GPU smoke run. Task 20 contact filtering and Task 36's receiver
  hand still need first-run validation; see the
  [interface validation scope](model_rollouts.md#implementation-and-validation-scope)
  and [recorded limitations](../validation/model_rollout_interface.json).
- [Imported Tasks 20–21](../tasks/README.md#imported-branch-tasks) retain differences
  from their source designs and incomplete validation. Task 20's historical
  manipulation attempt achieved 0/5 lifts; Task 21 does not implement the source
  design's disease/context inference requirements. Neither import establishes
  learned-policy completion.
- The [evaluation summaries](../results/README.md) bundle recorded scores and persona-level tables for each cohort. These rollouts predate the November scene revision and use the listed seeds, controller interfaces and transports.
- The [release validation notes](release_validation.md) describe the November scenes and the scripted Task 100 check. Consult the [task guides](tasks.md) for task-local score definitions and validation scope.
