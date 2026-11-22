# Task 27: Object Inspection

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/object_inspection_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/object_inspection_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/object_inspection_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/object_inspection_B.jpg) · [Persona C](../../home_backgrounds/previews/4k/object_inspection_C.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#object_inspection)

From the repository root: `bash open_task.sh --task 27 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

<!-- task-previews:start -->
![Initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial and persona reference layouts — Isaac Sim renders](previews/isaac_persona_comparison.png)

[Capture provenance](previews/isaac_capture_manifest.json)

Static renders show directly authored reference layouts; robot execution is unverified.
<!-- task-previews:end -->

Shared instruction: **Show me this case.**

- **A:** Rotate the closed case to show its exterior.
- **B:** Open the lid and present the internal compartments.
- **C:** Turn the case over to show its underside product label.

All personas use the same initial physical scene. Persona information changes the requested behavior. This package provides procedural scene assets, robot integration, trajectory/event scoring and synthetic evaluator fixtures. A task-solving manipulation/navigation policy and physical task completion are not verified.

```bash
bash scripts/usd_python.sh tasks/object_inspection/build_scene.py
bash scripts/usd_python.sh tasks/object_inspection/validate.py
bash open_task.sh --task 27
bash run_task.sh --task 27 --persona A --mode simulate --steps 240 --headless
```

`scenes/<task>_g1.usda` is the common initial scene; `goal_A/B/C.usda` are directly authored visual reference fixtures, including only the personas configured here. A static reference scene cannot establish temporal success. The `config/synthetic_evidence.json` data is deterministic test input, never a runtime observation.

The runtime records actual object, fixture, robot-joint and pelvis trajectories through `record_step(dt)`. `record_event(event)` is for separately implemented trusted instrumentation; the joint-target action interface never consumes event or success fields. Additional sensor/process evidence remains unavailable until an extractor supplies it. See [EVIDENCE.md](EVIDENCE.md) for the task-specific contract and limitations.
