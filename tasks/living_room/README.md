# Task 12: Living Room Setup

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/living_room_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/living_room_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/living_room_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/living_room_B.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#living_room)

From the repository root: `bash open_task.sh --task 12 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

![Initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial and User A/B example outcomes](previews/isaac_persona_comparison.png)

Both users receive the same instruction, **“Set up the living room for me.”**, and the same initial USD scene. Only the persona supplied to the task adapter changes. A places remote on the sofa right, folded blanket on the armrest, and drink on the coffee table. B places remote on the coffee table, blanket on the sofa, and drink on the side table.

Open the common initial scene with `bash open_task.sh --task living` from the repository root. Add `--scene A` or `--scene B` to view directly authored reference layouts. The four USD layers are `scenes/living_room.usda`, `scenes/living_room_g1.usda`, `scenes/goal_A.usda`, and `scenes/goal_B.usda`. Keep the entire repository together so the shared task code and relative robot assets resolve.

Run physics with `bash run_task.sh --task living --persona A --mode simulate --steps 240 --headless --report /tmp/living_room.json`. A custom controller module in this task folder can be supplied with `--policy module:factory`. It receives simulator ground-truth object poses and robot joint positions/velocities; `step(observation, dt)` returns named joint targets in radians. The G1 has 43 revolute joints, three-finger hands, and a fixed pelvis by default. `--free-base` requires external balance control. No trained grasp, motion-planning, or task-solving policy is bundled.

Success is scored from the resulting physical object poses and low object velocities. `config/personas.json` defines user preferences, `config/reference_goals.json` stores examples for visualization and offline tests, and `task_logic.py` evaluates outcomes by placement regions rather than requiring exact reference coordinates. A goal scene is direct placement, not a robot demonstration.

The objects are simplified rigid collision models. The blanket is modeled as a pre-folded rigid stack; a folding motion is outside this task version. Fluid, deformable fabric, robot RGB/depth, IMU, tactile, and LiDAR policy streams are not modeled. The cameras provide viewing and RGB capture.

To regenerate a scene, use Isaac Sim Python on `build_scene.py`, then run `validate.py`. `validation_report.json` records offline checks; `previews/isaac_capture_manifest.json` records actual Isaac Sim rendered image hashes. Robot USD assets are bundled under `assets/vendor/` with their original license and provenance; see `THIRD_PARTY_NOTICES.md`.
