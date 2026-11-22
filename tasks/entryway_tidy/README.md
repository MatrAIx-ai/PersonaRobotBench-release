# Task 62: Personalized Entryway Tidying

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/entryway_tidy_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/entryway_tidy_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/entryway_tidy_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/entryway_tidy_B.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#entryway_tidy)

From the repository root: `bash open_task.sh --task 62 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

![Personalized Entryway Tidying initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial scene and both persona outcomes](previews/isaac_persona_comparison.png)

Both users start from the same USD scene and receive the exact instruction **“Tidy the entryway.”** The persona supplied to the task adapter changes the goal:

- **User A:** Stand the umbrella in the umbrella stand, put the hat on the upper shelf, and put the handbag on the bench.
- **User B:** Lay the umbrella on the bench, put the hat in the wall cubby, and put the handbag on the upper shelf.

Movable objects: `umbrella`, `hat`, `handbag`. Neither persona is encoded into the initial USD.

## Success criteria

`task_logic.evaluate(state, persona)` returns a binary persona `success` and a persona-independent `metrics.progress` in [0, 1]. Success requires every predicate below for the current persona, no overlapping movable objects, and (at runtime) all objects settled.

**User A**
- `umbrella` rests on `stand_floor` (support height within 5 cm)
- the centre of `umbrella` lies inside `stand_zone`
- `umbrella` local Z axis points along [0, 0, 1] (cos >= 0.6)
- `hat` rests on `upper_shelf` (support height within 2 cm)
- `handbag` rests on `bench` (support height within 2 cm)

**User B**
- `umbrella` rests on `bench` (support height within 2 cm)
- `umbrella` local Z axis is perpendicular to [0, 0, 1] (|cos| <= 0.17)
- `hat` is fully inside `cubby_interior`
- `handbag` rests on `upper_shelf` (support height within 2 cm)

`progress` counts, for either persona, the fraction of objects and fixtures that have been moved from their initial state into that persona's required configuration, and reports the better of the two; it is 0 in the initial scene and 1 for either complete outcome.

## Open and run

From the repository root, use Isaac Sim 6.0:

```bash
bash open_task.sh --task entryway
bash open_task.sh --task entryway --scene A
bash open_task.sh --task entryway --scene B
bash run_task.sh --task entryway --persona A --mode simulate --steps 240 --report outputs/entryway_A.json
```

Task number `62` is an alias for `entryway`. Directly open `scenes/entryway_tidy_g1.usda` for the common initial scene, `scenes/entryway_tidy.usda` for the environment without G1, and `scenes/goal_A.usda` or `goal_B.usda` for directly authored example layouts. Keep the entire repository together so robot assets and shared task code in `scripts/` resolve.

A custom controller can be passed as `--policy module:factory`. It receives exact simulator object poses, fixture joint values, region definitions, the persona preferences, plus G1 joint names, positions, and velocities. Its `step(observation, dt)` returns named joint-position targets in radians. Objects have rigid-body mass and collision; fixture joints are passive with friction and damping; PhysX runs at 120 Hz. The robot has 43 revolute joints, three-finger hands, and a fixed pelvis by default. No task-solving grasp or motion policy is bundled.

Run `build_scene.py` with Isaac Sim Python to regenerate the four USD layers, then `validate.py` for offline checks. The PNG files in `previews/` are actual Isaac Sim RTX captures; `isaac_capture_manifest.json` records their source and image hashes. `validation_report.json` records composition, robot, persona, negative-case, and vendor-asset checks; `runtime_report.json` records the Isaac Sim smoke test and the physics-settled A/B goal fixtures. Example goals show directly authored arrangements, not robot manipulation demonstrations.

The package includes its required G1 USD dependencies under `assets/vendor/` with the original vendor license and provenance; see `THIRD_PARTY_NOTICES.md`.

## Integrated repair (2026-10-17)

Task 62's checked repair and benchmark execution dependencies are integrated under `tasks/`. See the [integration record, source commits, reproduction and remaining limitations](../../validation/task_repairs_20261017.md). The upstream physical results below are historical ten-seed checks, separate from the local integration smoke runs: A: 8/10, B: 8/10.

Imported task-local previews and runtime reports retain their original capture provenance. Furnished backgrounds and 4K images may predate this layout; use the ordinary task scene for reproducing these checks.
The benchmark usable count is 8/10 per user; adding the dataset builder's `no_drops` check reduces B to 7/10.
