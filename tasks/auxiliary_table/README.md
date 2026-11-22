# Task 85: Personalized Woodworking Auxiliary Table Height

<!-- task-previews:start -->
![Initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial and persona reference layouts — Isaac Sim renders](previews/isaac_persona_comparison.png)

[Capture provenance](previews/isaac_capture_manifest.json)

Static renders show directly authored reference layouts; robot execution is unverified.
<!-- task-previews:end -->

Shared instruction: **“Set the auxiliary table to my usual height.”** The initial scene and instruction are identical for every persona.

- **A:** Set my auxiliary table to the low 0.68 m preset and keep the wood block supported.
- **B:** Set my auxiliary table to the high 1.04 m preset and keep the wood block supported.

## Carpentry worksite

The task reuses Task 83's unfinished timber-framed room, static carpenter and lumber supplies. There is no plasterboard or wall sheathing. The task surface remains its height-adjustable woodworking support table: a wooden top with apron and vice details on a telescopic base. Its existing prismatic joint, support surface, wood block and low/high presets are retained.

The background and worker are static context, identical for A and B. Background equipment does not simulate carpentry, electrical processes or human behavior. The reusable authoring code is [industrial_worksite_scene.py](../../scripts/industrial_worksite_scene.py). Open the task directly with `bash open_task.sh --task 85`; the shared `--home` background is no longer used.

This scene revision preserves the task instruction, persona rules, movable objects and scoring. Static reference images and offline goal checks do not demonstrate a robot autonomously completing the task.

## Build and inspect

From the repository root:

```bash
bash scripts/usd_python.sh tasks/auxiliary_table/build_scene.py
bash scripts/usd_python.sh tasks/auxiliary_table/validate.py
bash scripts/isaac_python.sh tasks/auxiliary_table/run_task.py --persona A --mode inspect
bash scripts/isaac_python.sh tasks/auxiliary_table/run_task.py --persona B --mode simulate --headless --steps 240
```

Open `scenes/auxiliary_table_g1.usda` for the shared initial scene, or `scenes/goal_<persona>.usda` for directly authored example outcomes. Reference layouts are not robot rollouts. Keep the repository together: the scene references the existing G1 assets in `tasks/shared_desk/assets/vendor/` and the shared Python helpers in `scripts/`.

## Industrial scene validation

[Static geometry checks](../../validation/industrial_worksite_geometry_report.json), [reviewed Isaac Sim views](../../validation/industrial_worksite_visual_review_report.json), and [preview provenance checks](../../validation/industrial_worksite_preview_publication_report.json) cover this scene revision. [Runtime records](../../validation/industrial_worksite_runtime_report.json) include no-policy initial settling for Tasks 83–86 and goal-seeded low/high settling for Task 85; they do not demonstrate robot manipulation of these four tasks.

## Evaluation and assumptions

The tabletop starts at 0.86 m, between 0.68/1.04 m presets. A passive prismatic joint and hollow telescoping guide represent lift assistance. The idealized counterbalance only suppresses gravity on the moving link; payload weight can still back-drive the joint, and no payload-compensating brake is implemented. Stable holding at a preset therefore remains a runtime validation requirement. The wood block must remain upright with its entire footprint supported on the moving tabletop; progress measures distance toward either preset while supported.

Success checks the selected persona's complete arrangement, fixture limits, object separation, and—at runtime—measured final velocities below 0.015 m/s and 0.1 rad/s. Offline reference checks require `evaluate(state, persona, require_contacts=False)` and report `offline_geometry_only`. Missing measured velocities cannot pass runtime evaluation. Support is checked geometrically; contact-force and grasp sensors are not configured. The runtime final-velocity check is a single sample, not proof of stability over a time window.

All distances are metres and Z is up. The user faces +Y, so left/right are -X/+X and front/back are -Y/+Y. Sizes, placements and numeric tolerances instantiate the qualitative PDF design and are configurable in `config/`. Initial/reference configurations and persona-independent progress are tested without requiring Isaac Sim. Robot reachability and completed manipulation remain unverified; no trained controller is included.

An external policy returns `{"joint_targets_rad": {"joint_name": value}, "done": false}` from `step(observation, dt)`. Task observations include persona preferences, object poses and semantics, fixture joint values, and G1 state. Start a simulation with `--policy module:factory` to supply that controller.
