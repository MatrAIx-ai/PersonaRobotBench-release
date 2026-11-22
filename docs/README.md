# PersonaRobotBench documentation

**100 registered tasks · 217 task-local persona cases · Isaac Sim 6 · Unitree G1**

| Goal | Guide |
|---|---|
| Explore all 100 tasks and their persona cases | [Task index](tasks.md) |
| Install Isaac Sim and inspect a scene | [Running tasks](running_tasks.md) |
| Understand success criteria, metrics, and verification signals | [Evaluation protocol](evaluation.md) |
| Supply preferences or connect a robot policy | [Persona-to-policy interface](persona_policy_interface.md) |
| Evaluate a joint-target robot policy end to end | [Policy evaluation](policy_evaluation.md) |
| Read the task design catalog | [Task design catalog](task_catalog.md) |
| Inspect scene backgrounds and contexts | [Background contexts](background_contexts.md) |
| Run a model comparison | [Model rollouts](model_rollouts.md) |
| Check third-party terms | [Third-party notices](../THIRD_PARTY_NOTICES.md) |

## Which files define the benchmark?

The task registry [`scripts/task_registry.py`](../scripts/task_registry.py) determines release membership.
Each registered folder under `tasks/` contains the shared request, authored persona cases, scene, evaluator, and task-specific documentation.
The [task index](tasks.md) links to these packages.
Persona labels A/B/C/D identify local cases, not a persistent user shared across tasks.

This release contains only the 100 registered packages.
Development backups, retired designs, top-level reports, and experiment outputs are not included; task-local validation records remain where a task's documentation references them.

## Before interpreting a result

Read the [evaluation protocol](evaluation.md) and the task's own checks.
A static reference image, a scripted physics check, a selected model recording, and a complete frozen model cohort establish different levels of evidence.
