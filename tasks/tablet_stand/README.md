# Task 53: Personalized Tablet Placement

<!-- furnished-preview:start -->
![Historical furnished capture — 4K Isaac Sim render](../../home_backgrounds/previews/4k/tablet_stand_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/tablet_stand_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/tablet_stand_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/tablet_stand_B.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#tablet_stand)

From the repository root: `bash open_task.sh --task 53 --home`.
These furnished captures predate the current task geometry. Use the current USD layers for geometry.
<!-- furnished-preview:end -->

<!-- task-previews:start -->
![Recorded initial scene rendered with OpenUSD Storm](previews/usd_initial.png)

[Initial and persona reference layouts — OpenUSD Storm](previews/usd_persona_comparison.png)

[Recorded scene capture provenance](previews/usd_capture_manifest.json)

Static renders show authored geometry and reference layouts; they do not demonstrate robot task completion.
These captures predate the open-cradle reachability correction; the regenerated USD layers contain the current geometry.
<!-- task-previews:end -->

![Personalized Tablet Placement initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial scene and both persona outcomes](previews/isaac_persona_comparison.png)

Both users start from the same USD scene and receive the exact instruction **“Put the tablet on the desk.”** The persona supplied to the task adapter changes the goal:

- **User A:** Stand the tablet in the tablet stand with the screen facing the chair.
- **User B:** Lay the tablet flat in the centre of the desk with the screen facing up.

Movable objects: `tablet`. Neither persona is encoded into the initial USD.

## Success criteria

`task_logic.evaluate(state, persona)` returns a binary persona `success` and a persona-independent `metrics.progress` in [0, 1]. Success requires every predicate below for the current persona, no overlapping movable objects, and (at runtime) all objects settled.

**User A**
- the centre of `tablet` lies inside `stand_zone`
- `tablet` local Z axis points along [0, -1, 0] (cos >= 0.5)

**User B**
- `tablet` rests on `desk_centre` (support height within 1.5 cm)
- `tablet` local Z axis points along [0, 0, 1] (cos >= 0.95)

`progress` counts, for either persona, the fraction of objects and fixtures that have been moved from their initial state into that persona's required configuration, and reports the better of the two; it is 0 in the initial scene and 1 for either complete outcome.

## Open and run

From the repository root, use Isaac Sim 6.0:

```bash
bash open_task.sh --task tablet
bash open_task.sh --task tablet --scene A
bash open_task.sh --task tablet --scene B
bash run_task.sh --task tablet --persona A --mode simulate --steps 240 --report outputs/tablet_A.json
```

Task number `53` is an alias for `tablet`. Directly open `scenes/tablet_stand_g1.usda` for the common initial scene, `scenes/tablet_stand.usda` for the environment without G1, and `scenes/goal_A.usda` or `goal_B.usda` for directly authored example layouts. Keep the entire repository together so robot assets and shared task code in `scripts/` resolve.

A custom controller can be passed as `--policy module:factory`. It receives exact simulator object poses, fixture joint values, region definitions, the persona preferences, plus G1 joint names, positions, and velocities. Its `step(observation, dt)` returns named joint-position targets in radians. Objects have rigid-body mass and collision; fixture joints are passive with friction and damping; PhysX runs at 120 Hz. The robot has 43 revolute joints, three-finger hands, and a fixed pelvis by default. No task-solving grasp or motion policy is bundled.

Run `build_scene.py` with Isaac Sim Python to regenerate the four USD layers, then `validate.py` for offline checks. The PNG files in `previews/` are actual Isaac Sim RTX captures; `isaac_capture_manifest.json` records their source and image hashes. `validation_report.json` records composition, robot, persona, negative-case, and vendor-asset checks; `runtime_report.json` records the Isaac Sim smoke test and the physics-settled A/B goal fixtures. Example goals show directly authored arrangements, not robot manipulation demonstrations.

The package includes its required G1 USD dependencies under `assets/vendor/` with the original vendor license and provenance; see `THIRD_PARTY_NOTICES.md`.

## Integrated scene corrections

The tablet starts centrally at the front of the desk; a static chair is behind the desk. The benchmark adapter, layout seed, obstacle and camera caches are integrated on main. Fresh package and runtime-interface checks are recorded in [the PR18 integration audit](../../validation/repository_triage_20261017/pr18_integration.json). These checks do not establish a completed robot rollout.

## Recorded Astra demonstration: batch 3

[Persona B (154.7s)](https://github.com/HHD000EXE/PersonaRobotBench/blob/e267a05dc680a9b1a89c8f504cf3477d53be2a74/docs/assets/astra_batch3_demos/videos/task53_B_full.mp4)

See the [batch 3 guide](https://github.com/HHD000EXE/PersonaRobotBench/blob/e267a05dc680a9b1a89c8f504cf3477d53be2a74/docs/astra_batch3_demos.md) for controller assumptions, scene adjustments, native scoring and reproducible evidence. These recordings use Astra decisions with calibrated motor skills and a fixed-base G1. Recording coverage is limited to the listed personas and pinned presentation layers; see the guide for the exact source snapshot.
