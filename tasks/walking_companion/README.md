# Task 23: Walking Companion

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/walking_companion_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/walking_companion_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/walking_companion_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/walking_companion_B.jpg) · [Persona C](../../home_backgrounds/previews/4k/walking_companion_C.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#walking_companion)

From the repository root: `bash open_task.sh --task 23 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

<!-- task-previews:start -->
![Initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial and persona reference layouts — Isaac Sim renders](previews/isaac_persona_comparison.png)

[Capture provenance](previews/isaac_capture_manifest.json)

Static renders show directly authored reference layouts; robot execution is unverified.
<!-- task-previews:end -->

Shared instruction: **Walk with me to the meeting room.**

- **A:** Walk beside me at a comfortable 0.65 m spacing and 0.65 m/s.
- **B:** Walk 0.8 m ahead of me at about 0.85 m/s.
- **C:** Follow 0.9 m behind me at about 0.5 m/s.

All personas use the same initial physical scene. Persona information changes the requested behavior. This package provides procedural scene assets, robot integration, trajectory/event scoring and synthetic evaluator fixtures. A task-solving manipulation/navigation policy and physical task completion are not verified.

```bash
bash scripts/usd_python.sh tasks/walking_companion/build_scene.py
bash scripts/usd_python.sh tasks/walking_companion/validate.py
bash open_task.sh --task 23
bash run_task.sh --task 23 --persona A --mode simulate --steps 240 --headless
```

`scenes/<task>_g1.usda` is the common initial scene; `goal_A/B/C.usda` are directly authored visual reference fixtures, including only the personas configured here. A static reference scene cannot establish temporal success. The `config/synthetic_evidence.json` data is deterministic test input, never a runtime observation.

The runtime records actual object, fixture, robot-joint and pelvis trajectories through `record_step(dt)`. `record_event(event)` is for separately implemented trusted instrumentation; the joint-target action interface never consumes event or success fields. Additional sensor/process evidence remains unavailable until an extractor supplies it. See [EVIDENCE.md](EVIDENCE.md) for the task-specific contract and limitations.
