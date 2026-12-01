# Task 100: Articulated Monitor Viewing

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/monitor_adjustment_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/monitor_adjustment_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/monitor_adjustment_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/monitor_adjustment_B.jpg) · [Persona C](../../home_backgrounds/previews/4k/monitor_adjustment_C.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#monitor_adjustment)

From the repository root: `bash open_task.sh --task 100 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

<!-- task-previews:start -->
![Initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial and persona reference layouts — Isaac Sim renders](previews/isaac_persona_comparison.png)

[Capture provenance](previews/isaac_capture_manifest.json)

Static renders show directly authored reference layouts; robot execution is unverified.
<!-- task-previews:end -->

Shared instruction: **“Position the monitor for me.”** The initial scene and instruction are identical for every persona.

- **A:** Face the screen directly toward my seated position with a slight upward tilt.
- **B:** Turn the screen toward the collaborator on my right, keeping a slight upward tilt.
- **C:** Face the screen forward and tilt it farther upward for my standing review.

## Build and inspect

From the repository root:

```bash
bash scripts/usd_python.sh tasks/monitor_adjustment/build_scene.py
bash scripts/usd_python.sh tasks/monitor_adjustment/validate.py
bash open_task.sh --task 100
bash open_task.sh --task 100 --scene B
bash run_task.sh --task 100 --persona A --mode simulate --headless --steps 240
```

The shared initial stage is `scenes/monitor_adjustment_g1.usda`; `scenes/goal_<persona>.usda` contains directly authored example outcomes. These reference layouts are not executed robot demonstrations. Keep the repository together so the existing licensed G1 asset and shared helpers resolve locally.

## Evaluation and assumptions

The profiles define explicit mechanical and geometric setup preferences. They do not assert measured comfort, lighting, sound quality or process performance.
This task changes articulated yaw and tilt on a fixed-height mount, distinct from task74's monitor/riser placement. Display content is decorative; screen readability and ergonomic outcomes are not inferred.

Success requires all of the selected persona's placement, orientation and fixture criteria. Runtime scoring additionally requires measured final linear and angular speeds below 0.015 m/s and 0.1 rad/s. This is a single final stationarity sample; support is geometric, and contact forces and a stability duration are not measured. Offline scoring uses `evaluate(state, persona, require_contacts=False)` and cannot establish physical execution.

Progress is independent of the selected persona. For each persona's complete layout, it computes the fraction of object and fixture work units completed, excluding units already satisfied initially for that layout; the reported score is the largest of these fractions. A mixed layout can have partial progress while failing every persona. The same state always receives the same progress for all users. Complete layouts must fail the other persona's success check.

Metres and Z-up are used throughout. The user faces +Y: left is -X, right is +X, front is -Y. Dimensions, tolerances and these persona profiles are explicit new benchmark design choices; this task is not attributed to the supplied PDF. Object semantics and scene state are available as simulator ground truth. A robot policy supplies joint targets through the existing runner's `--policy module:factory` interface.

Build and validation status is recorded in [the full task catalog](../../docs/task_catalog.md). Physical reachability and successful robot execution remain unvalidated; no trained controller is included.

## Recorded Astra demonstration: batch 3

[Persona A (40.5s)](https://github.com/HHD000EXE/PersonaRobotBench/blob/e267a05dc680a9b1a89c8f504cf3477d53be2a74/docs/assets/astra_batch3_demos/videos/task100_A_full.mp4)

See the [batch 3 guide](https://github.com/HHD000EXE/PersonaRobotBench/blob/e267a05dc680a9b1a89c8f504cf3477d53be2a74/docs/astra_batch3_demos.md) for controller assumptions, scene adjustments, native scoring and reproducible evidence. These recordings use Astra decisions with calibrated motor skills and a fixed-base G1. Recording coverage is limited to the listed personas and pinned presentation layers; see the guide for the exact source snapshot.
