# Task 29: Personalized Fan Adjustment

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/fan_adjustment_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/fan_adjustment_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/fan_adjustment_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/fan_adjustment_B.jpg) · [Persona C](../../home_backgrounds/previews/4k/fan_adjustment_C.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#fan_adjustment)

From the repository root: `bash open_task.sh --task 29 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

<!-- task-previews:start -->
![Initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial and persona reference layouts — Isaac Sim renders](previews/isaac_persona_comparison.png)

[Capture provenance](previews/isaac_capture_manifest.json)

Static renders show directly authored reference layouts; robot execution is unverified.
<!-- task-previews:end -->

Shared instruction: **“Adjust the fan for me.”** The initial scene and instruction are identical for every persona.

- **A:** Aim the fan directly toward my seat, with a slight upward tilt and oscillation off.
- **B:** Aim the fan away from my seat for indirect circulation; keep oscillation off.
- **C:** Aim centrally and enable side-to-side oscillation.

## Build and inspect

From the repository root:

```bash
bash scripts/usd_python.sh tasks/fan_adjustment/build_scene.py
bash scripts/usd_python.sh tasks/fan_adjustment/validate.py
bash scripts/isaac_python.sh tasks/fan_adjustment/run_task.py --persona A --mode inspect
bash scripts/isaac_python.sh tasks/fan_adjustment/run_task.py --persona B --mode simulate --headless --steps 240
```

Open `scenes/fan_adjustment_g1.usda` for the shared initial scene, or `scenes/goal_<persona>.usda` for directly authored example outcomes. Reference layouts are not robot rollouts. Keep the repository together: the scene references the existing G1 assets in `tasks/shared_desk/assets/vendor/` and the shared Python helpers in `scripts/`.

## Evaluation and assumptions

Seat is at -Y. Direct yaw is 0 degrees; indirect yaw is 145 degrees; oscillation selector is 0/off or 90/on. Yaw and tilt are serial physical joints. The selector is an operating-mode proxy: powered airflow and automatic oscillation are not simulated.

Success checks the selected persona's complete arrangement, fixture limits, object separation, and—at runtime—measured final velocities below 0.015 m/s and 0.1 rad/s. Offline reference checks require `evaluate(state, persona, require_contacts=False)` and report `offline_geometry_only`. Missing measured velocities cannot pass runtime evaluation. Support is checked geometrically; contact-force and grasp sensors are not configured. The runtime final-velocity check is a single sample, not proof of stability over a time window.

All distances are metres and Z is up. The user faces +Y, so left/right are -X/+X and front/back are -Y/+Y. Sizes, placements and numeric tolerances instantiate the qualitative PDF design and are configurable in `config/`. Initial/reference configurations and persona-independent progress are tested without requiring Isaac Sim. Robot reachability and completed manipulation remain unverified; no trained controller is included.

An external policy returns `{"joint_targets_rad": {"joint_name": value}, "done": false}` from `step(observation, dt)`. Task observations include persona preferences, object poses and semantics, fixture joint values, and G1 state. Start a simulation with `--policy module:factory` to supply that controller.
