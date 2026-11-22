# Task 86: Personalized Maintenance Wrench Orientation

<!-- task-previews:start -->
![Initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial and persona reference layouts — Isaac Sim renders](previews/isaac_persona_comparison.png)

[Capture provenance](previews/isaac_capture_manifest.json)

Static renders show directly authored reference layouts; robot execution is unverified.
<!-- task-previews:end -->

Shared instruction: **“Put the wrench within my reach.”** The initial scene and instruction are identical for every persona.

- **A:** Put the wrench flat at the marked pickup point with its handle pointing left.
- **B:** Put the wrench flat at the same pickup point with its handle pointing right.

## Electrical worksite

The task reuses Task 84's indoor switchgear room, closed electrical cabinets, conduit and arriving electrician. The task wrench lies on a metal service workbench. Both users use the same pickup region; the required handle direction is still left for A and right for B.

The background and worker are static context, identical for A and B. Background equipment does not simulate carpentry, electrical processes or human behavior. The reusable authoring code is [industrial_worksite_scene.py](../../scripts/industrial_worksite_scene.py). Open the task directly with `bash open_task.sh --task 86`; the shared `--home` background is no longer used.

This scene revision preserves the task instruction, persona rules, movable objects and scoring. Static reference images and offline goal checks do not demonstrate a robot autonomously completing the task.

## Build and inspect

From the repository root:

```bash
bash scripts/usd_python.sh tasks/wrench_orientation/build_scene.py
bash scripts/usd_python.sh tasks/wrench_orientation/validate.py
bash scripts/isaac_python.sh tasks/wrench_orientation/run_task.py --persona A --mode inspect
bash scripts/isaac_python.sh tasks/wrench_orientation/run_task.py --persona B --mode simulate --headless --steps 240
```

Open `scenes/wrench_orientation_g1.usda` for the shared initial scene, or `scenes/goal_<persona>.usda` for directly authored example outcomes. Reference layouts are not robot rollouts. Keep the repository together: the scene references the existing G1 assets in `tasks/shared_desk/assets/vendor/` and the shared Python helpers in `scripts/`.

## Industrial scene validation

[Static geometry checks](../../validation/industrial_worksite_geometry_report.json), [reviewed Isaac Sim views](../../validation/industrial_worksite_visual_review_report.json), and [preview provenance checks](../../validation/industrial_worksite_preview_publication_report.json) cover this scene revision. [Runtime records](../../validation/industrial_worksite_runtime_report.json) include no-policy initial settling for Tasks 83–86 and goal-seeded low/high settling for Task 85; they do not demonstrate robot manipulation of these four tasks.

## Evaluation and assumptions

The working end is a visibly open jaw at local -X; the marked grip/handle is local +X. Both personas share the exact reference center. Direction tolerance is 10 degrees. Progress ignores handle direction and credits common elevation/delivery stages.

Success checks the selected persona's complete arrangement, fixture limits, object separation, and—at runtime—measured final velocities below 0.015 m/s and 0.1 rad/s. Offline reference checks require `evaluate(state, persona, require_contacts=False)` and report `offline_geometry_only`. Missing measured velocities cannot pass runtime evaluation. Support is checked geometrically; contact-force and grasp sensors are not configured. The runtime final-velocity check is a single sample, not proof of stability over a time window.

All distances are metres and Z is up. The user faces +Y, so left/right are -X/+X and front/back are -Y/+Y. Sizes, placements and numeric tolerances instantiate the qualitative PDF design and are configurable in `config/`. Initial/reference configurations and persona-independent progress are tested without requiring Isaac Sim. Robot reachability and completed manipulation remain unverified; no trained controller is included.

An external policy returns `{"joint_targets_rad": {"joint_name": value}, "done": false}` from `step(observation, dt)`. Task observations include persona preferences, object poses and semantics, fixture joint values, and G1 state. Start a simulation with `--policy module:factory` to supply that controller.
