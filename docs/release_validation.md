# Release scene version and validation

This release imports the November 26, 2026 room and asset revision from [the benchmark source](https://github.com/HHD000EXE/PersonaRobotBench/commit/e267a05dc680a9b1a89c8f504cf3477d53be2a74). The [100-task source scorecard](../artifacts/audit/SCORECARD.md) records 100/100 static checks and 100/100 Isaac rest probes. Rest probes load and settle the scene without a policy. The public galleries use October 25 initial-scene captures, and their recorded trials precede the room update. The revision dates are shown on the [personal site](https://hhd000exe.github.io/PersonaRobotBench-website/) and the [MatrAIx site](https://matraix-ai.github.io/PersonaRobotBench-website/). See [historical evaluation results](../results/README.md).

Task 100 includes an anchored yaw joint, a hold drive for tilt and a minimum-jerk operating profile. The [source Isaac Sim receipt](../artifacts/verify/task100-execution-20261126-rebuild.json) records a completed assisted run for Persona A, seed 0, with the monitor reaching yaw 0° and tilt −5°. It measures the fixture angles in a scripted episode using the benchmark's supported base and contact-handle skill.

## Release checkout checks (November 30, 2026)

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
