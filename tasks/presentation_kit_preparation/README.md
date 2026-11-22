# Task 89: Presentation Tool Kit

<!-- task-previews:start -->
![Native presentation-workspace context — static Isaac Sim RTX initial capture](previews/context_initial.png)

[Shared initial scene and authored persona references — Isaac Sim RTX](previews/context_persona_comparison.jpg)

[Capture provenance](previews/context_capture_manifest.json) · [Comparison assembly](previews/context_comparison_manifest.json) · [Room context and checks](../../docs/background_contexts.md)

The room is composed into this task's native scene. These are paused reference captures, not robot execution or task-completion evidence.
<!-- task-previews:end -->

Shared instruction: **“Prepare my presentation kit.”** The initial scene and instruction are identical for every persona.

- **A:** Put the wireless slide remote and cue cards in the kit; leave the laser pointer and notebook in their source positions.
- **B:** Put the laser pointer and notebook in the kit; leave the slide remote and cue cards in their source positions.

## Build and inspect

From the repository root:

```bash
bash scripts/usd_python.sh tasks/presentation_kit_preparation/build_scene.py
bash scripts/usd_python.sh tasks/presentation_kit_preparation/validate.py
bash open_task.sh --task 89
bash open_task.sh --task 89 --scene B
bash run_task.sh --task 89 --persona A --mode simulate --headless --steps 240
```

The shared initial stage is `scenes/presentation_kit_preparation_g1.usda`; `scenes/goal_<persona>.usda` contains directly authored example outcomes. These reference layouts are not executed robot demonstrations. Keep the repository together so the existing licensed G1 asset and shared helpers resolve locally.

## Evaluation and assumptions

The profiles define explicit mechanical and geometric setup preferences. They do not assert measured comfort, lighting, sound quality or process performance.
The task scores selection and supported placement of actual tool-shaped rigid objects. Buttons and pointer markings are visual identifiers; wireless control and laser emission are not simulated.

Success requires all of the selected persona's placement, orientation and fixture criteria. Runtime scoring additionally requires measured final linear and angular speeds below 0.015 m/s and 0.1 rad/s. This is a single final stationarity sample; support is geometric, and contact forces and a stability duration are not measured. Offline scoring uses `evaluate(state, persona, require_contacts=False)` and cannot establish physical execution.

Progress is independent of the selected persona. For each persona's complete layout, it computes the fraction of object and fixture work units completed, excluding units already satisfied initially for that layout; the reported score is the largest of these fractions. A mixed layout can have partial progress while failing every persona. The same state always receives the same progress for all users. Complete layouts must fail the other persona's success check.

Metres and Z-up are used throughout. The user faces +Y: left is -X, right is +X, front is -Y. Dimensions, tolerances and these persona profiles are explicit new benchmark design choices; this task is not attributed to the supplied PDF. Object semantics and scene state are available as simulator ground truth. A robot policy supplies joint targets through the existing runner's `--policy module:factory` interface.

Build and validation status is recorded in [the task catalog](../../docs/task_catalog.md). Current offline checks do not establish physical completion. No trained controller is included.

## Recorded checks

The current package passes authored USD, geometry and evaluator checks. The integrated benchmark runner includes a scripted controller and preserves the original randomized-layout seeds. Historical assisted physical runs contain completed episodes for both personas; they were not rerun on this checkout. Scripted successes were A 9/10 and B 10/10. See the [source, controller assists and validation limits](../../validation/task_replacements_20261017/README.md).
