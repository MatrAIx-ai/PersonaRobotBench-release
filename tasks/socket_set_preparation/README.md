# Task 30: Personalized Socket Set Preparation

<!-- task-previews:start -->
![Native tool-workshop context — static Isaac Sim RTX initial capture](previews/context_initial.png)

[Shared initial scene and authored persona references — Isaac Sim RTX](previews/context_persona_comparison.jpg)

[Capture provenance](previews/context_capture_manifest.json) · [Comparison assembly](previews/context_comparison_manifest.json) · [Room context and checks](../../docs/background_contexts.md)

The room is composed into this task's native scene. These are paused reference captures, not robot execution or task-completion evidence.
<!-- task-previews:end -->

Shared instruction: **“Prepare the socket tools.”** The initial scene and instruction are identical for every persona.

- **A:** Put the blue-banded 12, 14 and 16 mm sockets upright in the pickup tray and lay the ratchet flat behind them. Leave the orange-banded 22, 24 and 26 mm sockets at their original positions; my small fasteners use the smaller set.
- **B:** Put the orange-banded 22, 24 and 26 mm sockets upright in the pickup tray and lay the ratchet flat behind them. Leave the blue-banded 12, 14 and 16 mm sockets at their original positions; my large fasteners use the larger set.

## Build and inspect

From the repository root:

```bash
bash scripts/usd_python.sh tasks/socket_set_preparation/build_scene.py
bash scripts/usd_python.sh tasks/socket_set_preparation/validate.py
bash open_task.sh --task 30
bash open_task.sh --task 30 --scene B
bash run_task.sh --task 30 --persona A --mode simulate --headless --steps 240
```

The shared initial stage is `scenes/socket_set_preparation_g1.usda`; `scenes/goal_<persona>.usda` contains directly authored example outcomes. These reference layouts are not executed robot demonstrations. Keep the repository together so the existing licensed G1 asset and shared helpers resolve locally.

## Evaluation and assumptions

Both personas share one ratchet, one pickup tray and all six labelled sockets. Socket nominal bore diameters are 12/14/16/22/24/26 mm, with primitive circular openings standing in for hexagonal bores; no fastener fit or torque transfer is simulated. Coloured bands identify the two sets. Separate nonoverlapping tray regions put the upright selected sockets in front and the flat ratchet behind. Every unselected socket must retain its initial pose. Selecting a tool is an endpoint placement task, not evidence of insertion, fastening or torque control.

Success requires all of the selected persona's placement, orientation and fixture criteria. Runtime scoring additionally requires measured final linear and angular speeds below 0.015 m/s and 0.1 rad/s. This is a single final stationarity sample; support is geometric, and contact forces and a stability duration are not measured. Offline scoring uses `evaluate(state, persona, require_contacts=False)` and cannot establish physical execution.

Progress is independent of the selected persona. For each persona's complete layout, it computes the fraction of object and fixture work units completed, excluding units already satisfied initially for that layout; the reported score is the largest of these fractions. A mixed layout can have partial progress while failing every persona. The same state always receives the same progress for all users. Complete layouts must fail the other persona's success check.

Metres and Z-up are used throughout. The user faces +Y: left is -X, right is +X, front is -Y. Dimensions, tolerances and these persona profiles are explicit new benchmark design choices; this task is not attributed to the supplied PDF. Object semantics and scene state are available as simulator ground truth. A robot policy supplies joint targets through the existing runner's `--policy module:factory` interface.

Build and validation status is recorded in [the task catalog](../../docs/task_catalog.md). Current offline checks do not establish physical completion. No trained controller is included.

## Recorded checks

The current package passes authored USD, geometry and evaluator checks. The integrated benchmark runner includes a scripted controller and preserves the original randomized-layout seeds. Historical assisted physical runs contain completed episodes for both personas; they were not rerun on this checkout. Scripted successes were A 10/10 and B 10/10. See the [source, controller assists and validation limits](../../validation/task_replacements_20261017/README.md).
