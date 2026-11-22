# Task 11: Personalized Handover

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/mug_handover_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/mug_handover_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/mug_handover_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/mug_handover_B.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#mug_handover)

From the repository root: `bash open_task.sh --task 11 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

![Initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial and User A/B example outcomes](previews/isaac_persona_comparison.png)

Both users receive the same instruction, **“Hand me the mug.”**, and the same initial USD scene. Only the persona supplied to the task adapter changes. A receives the mug on the left with its handle facing left. B receives it on the right with the handle facing right.

Open the common initial scene with `bash open_task.sh --task handover` from the repository root. Add `--scene A` or `--scene B` to view directly authored reference layouts. The four USD layers are `scenes/mug_handover.usda`, `scenes/mug_handover_g1.usda`, `scenes/goal_A.usda`, and `scenes/goal_B.usda`. Keep the entire repository together so the shared task code and relative robot assets resolve.

Run physics with `bash run_task.sh --task handover --persona A --mode simulate --steps 240 --headless --report /tmp/mug_handover.json`. A custom controller module in this task folder can be supplied with `--policy module:factory`. It receives simulator ground-truth object poses and robot joint positions/velocities; `step(observation, dt)` returns named joint targets in radians. The G1 has 43 revolute joints, three-finger hands, and a fixed pelvis by default. `--free-base` requires external balance control. No trained grasp, motion-planning, or task-solving policy is bundled.

Success is scored from the resulting physical object poses and low object velocities. `config/personas.json` defines user preferences, `config/reference_goals.json` stores examples for visualization and offline tests, and `task_logic.py` evaluates outcomes by placement regions rather than requiring exact reference coordinates. A goal scene is direct placement, not a robot demonstration.

The objects are simplified rigid collision models. The receiver has two fixed palm pads, representing a handover location; there is no animated human grasp or transfer detector. Fluid, deformable fabric, robot RGB/depth, IMU, tactile, and LiDAR policy streams are not modeled. The cameras provide viewing and RGB capture.

To regenerate a scene, use Isaac Sim Python on `build_scene.py`, then run `validate.py`. `validation_report.json` records offline checks; `previews/isaac_capture_manifest.json` records actual Isaac Sim rendered image hashes. Robot USD assets are bundled under `assets/vendor/` with their original license and provenance; see `THIRD_PARTY_NOTICES.md`.
