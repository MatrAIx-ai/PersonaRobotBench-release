# Task 32: Greeting

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/greeting_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/greeting_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/greeting_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/greeting_B.jpg) · [Persona C](../../home_backgrounds/previews/4k/greeting_C.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#greeting)

From the repository root: `bash open_task.sh --task 32 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

<!-- task-previews:start -->
![Initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial and persona reference layouts — Isaac Sim renders](previews/isaac_persona_comparison.png)

[Capture provenance](previews/isaac_capture_manifest.json)

Static renders show directly authored reference layouts; robot execution is unverified.
<!-- task-previews:end -->

Shared instruction: **Greet me.**

- **A:** Greet me with a wave.
- **B:** Greet me with a salute.
- **C:** Greet me with a hand-over-heart gesture.

All personas use the same initial physical scene. Persona information changes the requested behavior. This package provides procedural scene assets, robot integration, trajectory/event scoring and synthetic evaluator fixtures. The integrated native `greet` skill commands the robot joints and records measured joint history; see the repair record below for physical execution evidence.

```bash
bash scripts/usd_python.sh tasks/greeting/build_scene.py
bash scripts/usd_python.sh tasks/greeting/validate.py
bash open_task.sh --task 32
bash run_task.sh --task 32 --persona A --mode simulate --steps 240 --headless
```

`scenes/<task>_g1.usda` is the common initial scene; `goal_A/B/C.usda` are directly authored visual reference fixtures, including only the personas configured here. A static reference scene cannot establish temporal success. The `config/synthetic_evidence.json` data is deterministic test input, never a runtime observation.

The runtime records actual object, fixture, robot-joint and pelvis trajectories through `record_step(dt)`. `record_event(event)` is for separately implemented trusted instrumentation; the joint-target action interface never consumes event or success fields. Additional sensor/process evidence remains unavailable until an extractor supplies it. See [EVIDENCE.md](EVIDENCE.md) for the task-specific contract and limitations.

## Integrated repair (2026-10-17)

Task 32's checked repair and benchmark execution dependencies are integrated under `tasks/`. See the [integration record, source commits, reproduction and remaining limitations](../../validation/task_repairs_20261017.md). The upstream physical results below are historical ten-seed checks, separate from the local integration smoke runs: A: 10/10, B: 10/10, C: 10/10.

## Recorded Astra demonstration: batch 3

[Persona A (20.1s)](https://github.com/HHD000EXE/PersonaRobotBench/blob/e267a05dc680a9b1a89c8f504cf3477d53be2a74/docs/assets/astra_batch3_demos/videos/task32_A_full.mp4)

See the [batch 3 guide](https://github.com/HHD000EXE/PersonaRobotBench/blob/e267a05dc680a9b1a89c8f504cf3477d53be2a74/docs/astra_batch3_demos.md) for controller assumptions, scene adjustments, native scoring and reproducible evidence. These recordings use Astra decisions with calibrated motor skills and a fixed-base G1. Recording coverage is limited to the listed personas and pinned presentation layers; see the guide for the exact source snapshot.
