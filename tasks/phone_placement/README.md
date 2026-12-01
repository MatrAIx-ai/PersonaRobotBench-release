# Task 49: Personalized Phone Placement

<!-- furnished-preview:start -->
![Historical furnished capture — 4K Isaac Sim render](../../home_backgrounds/previews/4k/phone_placement_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/phone_placement_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/phone_placement_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/phone_placement_B.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#phone_placement)

From the repository root: `bash open_task.sh --task 49 --home`.
These furnished captures predate the current task geometry. Use the current task previews below.
<!-- furnished-preview:end -->

<!-- task-previews:start -->
![Current initial scene rendered with OpenUSD Storm](previews/usd_initial.png)

[Initial and persona reference layouts — OpenUSD Storm](previews/usd_persona_comparison.png)

[Current scene capture provenance](previews/usd_capture_manifest.json)

Static renders show authored geometry and reference layouts; they do not demonstrate robot task completion.
<!-- task-previews:end -->

![Personalized Phone Placement initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial scene and both persona outcomes](previews/isaac_persona_comparison.png)

Both users start from the same USD scene and receive the exact instruction **“Put my phone down.”** The persona supplied to the task adapter changes the goal:

- **User A:** Put the phone on the wireless charging pad with the screen facing up.
- **User B:** Put the phone in the tray with the screen facing down.

Movable objects: `phone`. Neither persona is encoded into the initial USD.

## Success criteria

`task_logic.evaluate(state, persona)` returns a binary persona `success` and a persona-independent `metrics.progress` in [0, 1]. Success requires every predicate below for the current persona, no overlapping movable objects, and (at runtime) all objects settled.

**User A**
- the centre of `phone` lies inside `pad_zone`
- `phone` rests on `pad_surface` (support height within 1.5 cm)
- `phone` local Z axis points along [0, 0, 1] (cos >= 0.95)

**User B**
- `phone` rests on `tray_interior` (support height within 1.5 cm)
- `phone` local Z axis points against [0, 0, 1] (cos <= -0.95)

`progress` counts, for either persona, the fraction of objects and fixtures that have been moved from their initial state into that persona's required configuration, and reports the better of the two; it is 0 in the initial scene and 1 for either complete outcome.

## Open and run

From the repository root, use Isaac Sim 6.0:

```bash
bash open_task.sh --task phone
bash open_task.sh --task phone --scene A
bash open_task.sh --task phone --scene B
bash run_task.sh --task phone --persona A --mode simulate --steps 240 --report outputs/phone_A.json
```

Task number `49` is an alias for `phone`. Directly open `scenes/phone_placement_g1.usda` for the common initial scene, `scenes/phone_placement.usda` for the environment without G1, and `scenes/goal_A.usda` or `goal_B.usda` for directly authored example layouts. Keep the entire repository together so robot assets and shared task code in `scripts/` resolve.

A custom controller can be passed as `--policy module:factory`. It receives exact simulator object poses, fixture joint values, region definitions, the persona preferences, plus G1 joint names, positions, and velocities. Its `step(observation, dt)` returns named joint-position targets in radians. Objects have rigid-body mass and collision; fixture joints are passive with friction and damping; PhysX runs at 120 Hz. The robot has 43 revolute joints, three-finger hands, and a fixed pelvis by default. No task-solving grasp or motion policy is bundled.

Run `build_scene.py` with Isaac Sim Python to regenerate the four USD layers, then `validate.py` for offline checks. The PNG files in `previews/` are actual Isaac Sim RTX captures; `isaac_capture_manifest.json` records their source and image hashes. `validation_report.json` records composition, robot, persona, negative-case, and vendor-asset checks; `runtime_report.json` records the Isaac Sim smoke test and the physics-settled A/B goal fixtures. Example goals show directly authored arrangements, not robot manipulation demonstrations.

The package includes its required G1 USD dependencies under `assets/vendor/` with the original vendor license and provenance; see `THIRD_PARTY_NOTICES.md`.

## Integrated scene corrections

The phone starts farther forward on the work surface, at y = -0.20 m. The tray, its interior region and persona-B target move forward together to y = -0.05 m. The benchmark adapter, layout seed, obstacle and camera caches are integrated on main. Fresh package and runtime-interface checks are recorded in [the PR18 integration audit](../../validation/repository_triage_20261017/pr18_integration.json). These checks do not establish a completed robot rollout.

## Recorded Astra demonstration: batch 3

[Persona A (134.3s)](https://github.com/HHD000EXE/PersonaRobotBench/blob/e267a05dc680a9b1a89c8f504cf3477d53be2a74/docs/assets/astra_batch3_demos/videos/task49_A_full.mp4)

See the [batch 3 guide](https://github.com/HHD000EXE/PersonaRobotBench/blob/e267a05dc680a9b1a89c8f504cf3477d53be2a74/docs/astra_batch3_demos.md) for controller assumptions, scene adjustments, native scoring and reproducible evidence. These recordings use Astra decisions with calibrated motor skills and a fixed-base G1. Recording coverage is limited to the listed personas and pinned presentation layers; see the guide for the exact source snapshot.
