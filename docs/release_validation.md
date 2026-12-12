# Release scene version and validation

Task100 v1 is the room and asset revision recorded on November 26, 2026. The [v1 public snapshot](https://github.com/MatrAIx-ai/PersonaRobotBench-release/tree/a38c2925e04f179dd936de0d317f107e76753493) imports original task sources at `e267a05dc680a9b1a89c8f504cf3477d53be2a74`. The [source scorecard](../artifacts/audit/SCORECARD.md) reports 100/100 static checks and 100/100 Isaac scene-rest probes. A rest probe loads the scene and lets it settle without running a policy.

Task100 v2 restores four original source textures and ships the [same 100 initial-scene renders](../previews/task_overview_100/README.md) as the public website. The v2 changes affect assets, previews and documentation. v2 inherits v1 scene geometry, task definitions, controllers and scoring.

The [homepage Task 1 examples](https://matraix-ai.github.io/PersonaRobotBench-website/#overview) replay two recorded Astra executions on the v1 task with v2 visual assets. The [rollout gallery](https://matraix-ai.github.io/PersonaRobotBench-website/#rollouts) and [historical Stage 2 results](../results/README.md) cover pre-v1 task snapshots.

Task 100 includes an anchored yaw joint, a hold drive for tilt and a minimum-jerk operating profile. The [source Isaac Sim receipt](../artifacts/verify/task100-execution-20261126-rebuild.json) records a completed assisted run for Persona A, seed 0, with the monitor reaching yaw 0° and tilt −5°. It measures the fixture angles in a scripted episode using the benchmark's supported base and contact-handle skill.

## v1 release checkout checks

- The [full layout report](../artifacts/verify/release-layout-20261130.json) verifies IDs 1–100, 217 persona bindings, local documentation links, and 317 composed USD layers. The Task 100 and fleet CPU tests passed.
- The [Isaac Sim desk probe](../artifacts/verify/release-desk-rest-20261130.json) recorded stationary objects through 240 physics steps.
- The [Isaac Sim Task 100 rerun](../artifacts/verify/release-task100-execution-20261130.json) passed the native outcome check for Persona A, seed 0. It measured yaw 0° and tilt −5° with the scripted assisted controller.

## Verify a clean checkout

After installing the dependencies in the [running guide](running_tasks.md), run the layout and persona binding check. The optional USD check uses the `usd-core` Python package and composes the shipped initial and goal layers.

```bash
python3 scripts/validate_task_layout.py
python3 scripts/validate_task_layout.py --usd
```

Use the installed Isaac Sim Python launcher to inspect a representative initial scene and run the Task 100 scripted baseline. Run the two commands separately on one GPU.

```bash
mkdir -p outputs/release-check
bash scripts/isaac_python.sh scripts/isaac_rest_probe.py --task desk --output outputs/release-check/desk.json
bash scripts/isaac_python.sh tasks/monitor_adjustment/isaac_execution.py --persona A --seed 0 --output outputs/release-check/task100.json
```
