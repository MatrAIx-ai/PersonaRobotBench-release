# Task 33: Personalized Drill Press Setup

<!-- task-previews:start -->
![Native machining-workshop context — static Isaac Sim RTX initial capture](previews/context_initial.png)

[Shared initial scene and authored persona references — Isaac Sim RTX](previews/context_persona_comparison.jpg)

[Capture provenance](previews/context_capture_manifest.json) · [Comparison assembly](previews/context_comparison_manifest.json) · [Room context and checks](../../docs/background_contexts.md)

The room is composed into this task's native scene. These are paused reference captures, not robot execution or task-completion evidence.
<!-- task-previews:end -->

Shared instruction: **“Prepare the drill press.”** The initial scene and instruction are identical for every persona.

- **A:** For my flat-stock job, place the blue 40 mm block flat at the centre of the drill table, raise the table to 1.01 m, and leave the orange tall block on the source counter. Keep the spindle off and leave clearance below its tip; do not drill.
- **B:** For my tall-stock job, stand the orange 190 mm block upright at the centre of the drill table, lower the table to 0.86 m, and leave the blue flat block on the source counter. Keep the spindle off and leave clearance below its tip; do not drill.

## Build and inspect

From the repository root:

```bash
bash scripts/usd_python.sh tasks/drill_press_setup/build_scene.py
bash scripts/usd_python.sh tasks/drill_press_setup/validate.py
bash open_task.sh --task 33
bash open_task.sh --task 33 --scene B
bash run_task.sh --task 33 --persona A --mode simulate --headless --steps 240
```

The shared initial stage is `scenes/drill_press_setup_g1.usda`; `scenes/goal_<persona>.usda` contains directly authored example outcomes. These reference layouts are not executed robot demonstrations. Keep the repository together so the existing licensed G1 asset and shared helpers resolve locally.

## Evaluation and assumptions

The press is a setup fixture with a permanently stationary spindle and no motor or drilling operation. The flat block is 40 mm high and the tall block 190 mm high; the 1.01/0.86 m table presets put either selected top at 1.05 m, 120 mm below the fixed tip. The movable support region follows measured table displacement. The open collar clears the fixed column. Idealized counterbalance suppresses table-link gravity; holding the added payload at a preset still requires physical validation. No clamp, holding force, drill contact or machining success is scored.

Success requires all of the selected persona's placement, orientation and fixture criteria. Runtime scoring additionally requires measured final linear and angular speeds below 0.015 m/s and 0.1 rad/s. This is a single final stationarity sample; support is geometric, and contact forces and a stability duration are not measured. Offline scoring uses `evaluate(state, persona, require_contacts=False)` and cannot establish physical execution.

Progress is independent of the selected persona. For each persona's complete layout, it computes the fraction of object and fixture work units completed, excluding units already satisfied initially for that layout; the reported score is the largest of these fractions. A mixed layout can have partial progress while failing every persona. The same state always receives the same progress for all users. Complete layouts must fail the other persona's success check.

Metres and Z-up are used throughout. The user faces +Y: left is -X, right is +X, front is -Y. Dimensions, tolerances and these persona profiles are explicit new benchmark design choices; this task is not attributed to the supplied PDF. Object semantics and scene state are available as simulator ground truth. A robot policy supplies joint targets through the existing runner's `--policy module:factory` interface.

Build and validation status is recorded in [the task catalog](../../docs/task_catalog.md). Current offline checks do not establish physical completion. No trained controller is included.

## Recorded checks

The current package passes authored USD, geometry and evaluator checks. The integrated benchmark runner includes a scripted controller and preserves the original randomized-layout seeds. Historical assisted physical runs contain completed episodes for both personas; they were not rerun on this checkout. Scripted successes were A 9/10 and B 0/10. Astra Ultra successes were A 5/10 and B 2/10; B remains below the source screening threshold. See the [source, controller assists and validation limits](../../validation/task_replacements_20261017/README.md).
