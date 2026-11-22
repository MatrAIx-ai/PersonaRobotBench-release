# Task 83: Personalized Carpenter Marking Tool Preparation

<!-- task-previews:start -->
![Initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial and persona reference layouts — Isaac Sim renders](previews/isaac_persona_comparison.png)

[Capture provenance](previews/isaac_capture_manifest.json)

Static renders show directly authored reference layouts; robot execution is unverified.
<!-- task-previews:end -->

Shared instruction: **“Prepare my marking tools.”** The initial scene and instruction are identical for every persona.

- **A:** Put the carpenter's pencil and straight ruler in the tray; leave the marker and square at their original positions.
- **B:** Put the marker and carpenter's square in the tray; leave the pencil and ruler at their original positions.

## Carpentry worksite

An unfinished construction room has exposed timber studs, noggins and top/bottom plates, with no plasterboard or wall sheathing. A static carpenter works at a timber offcut behind the task. Stacked lumber and clamps provide context. The marking tools sit on a timber joinery bench with a thick wooden top, lower shelf and side vice. Task 85 uses the same background builder.

The background and worker are static context, identical for A and B. Background equipment does not simulate carpentry, electrical processes or human behavior. The reusable authoring code is [industrial_worksite_scene.py](../../scripts/industrial_worksite_scene.py). Open the task directly with `bash open_task.sh --task 83`; the shared `--home` background is no longer used.

This scene revision preserves the task instruction, persona rules, movable objects and scoring. Static reference images and offline goal checks do not demonstrate a robot autonomously completing the task.

## Build and inspect

From the repository root:

```bash
bash scripts/usd_python.sh tasks/marking_tool_preparation/build_scene.py
bash scripts/usd_python.sh tasks/marking_tool_preparation/validate.py
bash scripts/isaac_python.sh tasks/marking_tool_preparation/run_task.py --persona A --mode inspect
bash scripts/isaac_python.sh tasks/marking_tool_preparation/run_task.py --persona B --mode simulate --headless --steps 240
```

Open `scenes/marking_tool_preparation_g1.usda` for the shared initial scene, or `scenes/goal_<persona>.usda` for directly authored example outcomes. Reference layouts are not robot rollouts. Keep the repository together: the scene references the existing G1 assets in `tasks/shared_desk/assets/vendor/` and the shared Python helpers in `scripts/`.

## Industrial scene validation

[Static geometry checks](../../validation/industrial_worksite_geometry_report.json), [reviewed Isaac Sim views](../../validation/industrial_worksite_visual_review_report.json), and [preview provenance checks](../../validation/industrial_worksite_preview_publication_report.json) cover this scene revision. [Runtime records](../../validation/industrial_worksite_runtime_report.json) include no-policy initial settling for Tasks 83–86 and goal-seeded low/high settling for Task 85; they do not demonstrate robot manipulation of these four tasks.

## Evaluation and assumptions

Exactly the preferred pair must be in the tray. The unselected tools must stay within 8 mm and 2 degrees of their original poses. Persona-independent progress counts any settled tools in the tray, capped at two.

Success checks the selected persona's complete arrangement, fixture limits, object separation, and—at runtime—measured final velocities below 0.015 m/s and 0.1 rad/s. Offline reference checks require `evaluate(state, persona, require_contacts=False)` and report `offline_geometry_only`. Missing measured velocities cannot pass runtime evaluation. Support is checked geometrically; contact-force and grasp sensors are not configured. The runtime final-velocity check is a single sample, not proof of stability over a time window.

All distances are metres and Z is up. The user faces +Y, so left/right are -X/+X and front/back are -Y/+Y. Sizes, placements and numeric tolerances instantiate the qualitative PDF design and are configurable in `config/`. Initial/reference configurations and persona-independent progress are tested without requiring Isaac Sim. Robot reachability and completed manipulation remain unverified; no trained controller is included.

An external policy returns `{"joint_targets_rad": {"joint_name": value}, "done": false}` from `step(observation, dt)`. Task observations include persona preferences, object poses and semantics, fixture joint values, and G1 state. Start a simulation with `--policy module:factory` to supply that controller.
