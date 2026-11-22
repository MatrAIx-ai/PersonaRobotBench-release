# Task 44: Personalized Window Blind Adjustment

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/window_blind_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/window_blind_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/window_blind_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/window_blind_B.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#window_blind)

From the repository root: `bash open_task.sh --task 44 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

<!-- task-previews:start -->
![Initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial and persona reference layouts — Isaac Sim renders](previews/isaac_persona_comparison.png)

[Capture provenance](previews/isaac_capture_manifest.json)

Static renders show directly authored reference layouts; robot execution is unverified.
<!-- task-previews:end -->

Shared instruction: **“Adjust the blind for me.”** The initial scene and instruction are identical for every persona.

- **A:** Fully raise the blind for maximum daylight and an unobstructed outside view.
- **B:** Fully lower the blind and set the slats to the partially open privacy angle.

## Build and inspect

From the repository root:

```bash
bash scripts/usd_python.sh tasks/window_blind/build_scene.py
bash scripts/usd_python.sh tasks/window_blind/validate.py
bash scripts/isaac_python.sh tasks/window_blind/run_task.py --persona A --mode inspect
bash scripts/isaac_python.sh tasks/window_blind/run_task.py --persona B --mode simulate --headless --steps 240
```

Open `scenes/window_blind_g1.usda` for the shared initial scene, or `scenes/goal_<persona>.usda` for directly authored example outcomes. Reference layouts are not robot rollouts. Keep the repository together: the scene references the existing G1 assets in `tasks/shared_desk/assets/vendor/` and the shared Python helpers in `scripts/`.

## Evaluation and assumptions

Raise travel is 1.15 m and the privacy slat setting is 55 degrees. Thirteen physical slats rotate about their own horizontal hinges. The central `slats` joint remains the tilt control; twelve follower joints use force-limited angular drives whose targets follow its measured angle before each physics step and on reset, representing a 1:1 tilt linkage. Raising translates the full rigid array into an oversized, open-bottom upper housing: thin front/back/side panels and a cap clear its entire raise/tilt sweep. The housing sides meet the window frame. This deliberate storage-recess abstraction does not model cords or slat compression/stacking. A's slat tilt is unconstrained when fully raised. Idealized counterbalance suppresses link gravity; external contacts can still back-drive the raise joint, so stable holding requires measured runtime validation.

Success checks the selected persona's complete arrangement, fixture limits, object separation, and—at runtime—measured final velocities below 0.015 m/s and 0.1 rad/s. Offline reference checks require `evaluate(state, persona, require_contacts=False)` and report `offline_geometry_only`. Missing measured velocities cannot pass runtime evaluation. Support is checked geometrically; contact-force and grasp sensors are not configured. The runtime final-velocity check is a single sample, not proof of stability over a time window.

All distances are metres and Z is up. The user faces +Y, so left/right are -X/+X and front/back are -Y/+Y. Sizes, placements and numeric tolerances instantiate the qualitative PDF design and are configurable in `config/`. Initial/reference configurations and persona-independent progress are tested without requiring Isaac Sim. Robot reachability and completed manipulation remain unverified; no trained controller is included.

An external policy returns `{"joint_targets_rad": {"joint_name": value}, "done": false}` from `step(observation, dt)`. Task observations include persona preferences, object poses and semantics, fixture joint values, and G1 state. Start a simulation with `--policy module:factory` to supply that controller.
