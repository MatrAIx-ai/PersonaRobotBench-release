# Task 22: Personalized Xylophone Performance

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/xylophone_performance_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/xylophone_performance_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/xylophone_performance_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/xylophone_performance_B.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#xylophone_performance)

From the repository root: `bash open_task.sh --task 22 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

![Initial scene after 240 physics steps, rendered in Isaac Sim](previews/isaac_initial.png)

Shared instruction: **“Play a melody for me.”**

Status: Isaac Sim 5.1 initial-scene physics, RGB and joint smoke validated; task completion remains unverified.

## Success condition

Pick up the mallet and produce the selected opening phrase with the exact notes and configured inter-onset timing through measured key contacts. Extra or missing notes fail.

## Build and inspect

From the repository root:

```bash
.venv-preview/bin/python tasks/xylophone_performance/build_scene.py
.venv-preview/bin/python scripts/validate_mengzhao_drafts.py
# On an existing Isaac Sim 6.0 GPU environment:
bash scripts/isaac_python.sh tasks/xylophone_performance/run_task.py --persona A --mode inspect
```

The opening phrase versions and timing parameters are in config/personas.json. config/strike_fixtures.json is synthetic data. Isaac contact, release/grasp detection and audio extraction remain unimplemented.

The runtime adapter retains the existing joint-target policy interface and reads poses and joints. It does not synthesize missing evidence, so the current three draft adapters cannot report full task success. Reference goal scenes are direct placement fixtures.

Its assumptions, provisional thresholds, scoring semantics and validation boundaries were recorded with the original four-task draft and are not reproduced here; the evaluator implementation in this package is authoritative. The G1 assets are shared from beverage_selection; keep the repository together.

## Runtime evidence and limits

[Runtime report](runtime_report.json) records the existing Isaac Sim 5.1 run on RealHand01: 43 G1 joints, 240 physics steps, a 640x480 RTX frame and elbow target error approximately 0.00013 rad (tolerance 0.02 rad). The frame above was visually inspected. [Capture manifest](previews/isaac_capture_manifest.json) records image/source hashes. The report's task success is false; the joint smoke policy does not solve the task.

The 5.1 runner supplies actual RGB, proprioception and persona through the existing policy protocol. The 5.1 smoke validation was recorded with the original four-task draft and is not reproduced here; no new core interface is required. The normal task runner targets 6.0. This package is an initial implementation, with manipulation policies and full reachability validation still pending.

[Offline USD and scoring checks](../../validation/mengzhao_drafts_report.json) are separate from the runtime report.
