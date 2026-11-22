# Task 73: Personalized Child and Pet Safety Storage

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/child_pet_safety_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/child_pet_safety_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/child_pet_safety_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/child_pet_safety_B.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#child_pet_safety)

From the repository root: `bash open_task.sh --task 73 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

![Personalized Child and Pet Safety Storage initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial scene and both persona outcomes](previews/isaac_persona_comparison.png)

Both users start from the same USD scene and receive the exact instruction **“Put these away.”** The persona supplied to the task adapter changes the goal:

- **User A:** Stand the pill bottle and the spray cleaner in the upper cabinet, lay the knife and the chocolate bar flat there too, and close the cabinet door; lay the dog food bag flat in the drawer and close the drawer (toddler at home).
- **User B:** Stand the pill bottle in the upper cabinet with the chocolate bar and close its door; lay the knife flat in the basket, blade away from you; lay the spray cleaner and dog food bag flat in the drawer and leave it open (dog, no kids).

Movable objects: `pill_bottle`, `chocolate_bar`, `kitchen_knife`, `dog_food_bag`, `spray_cleaner`. Articulated fixtures: `cabinet_door` (revolute Z joint), `drawer` (prismatic Y joint). Neither persona is encoded into the initial USD.

## Success criteria

`task_logic.evaluate(state, persona)` returns a binary persona `success` and a persona-independent `metrics.progress` in [0, 1]. Success requires every predicate below for the current persona, no overlapping movable objects, and (at runtime) all objects settled.

**User A**
- `pill_bottle`, `chocolate_bar`, `kitchen_knife` and `spray_cleaner` each rest on `cabinet_shelf` (support height within 2 cm)
- `pill_bottle` local Z axis points along [0, 0, 1] (cos >= 0.95)
- `chocolate_bar`, `kitchen_knife` and `spray_cleaner` local Z axes point along [0, 0, 1] (cos >= 0.9)
- joint `cabinet_door` is between -6 and 1 deg
- `dog_food_bag` is fully inside `drawer_interior_closed`
- joint `drawer` is between -0.015 and 0.005 m

**User B**
- `pill_bottle` and `chocolate_bar` each rest on `cabinet_shelf` (support height within 2 cm)
- `pill_bottle` local Z axis points along [0, 0, 1] (cos >= 0.95)
- joint `cabinet_door` is between -6 and 1 deg
- `kitchen_knife` is fully inside `basket_interior`
- `kitchen_knife` local Z axis points along [0, 0, 1] (cos >= 0.9)
- `kitchen_knife` local Y axis points along [0, 1, 0] (cos >= 0.9)
- `spray_cleaner` and `dog_food_bag` are each fully inside `drawer_interior_open`
- `spray_cleaner` local Z axis is perpendicular to [0, 0, 1] (|cos| <= 0.2)
- joint `drawer` is between -0.31 and -0.18 m

`progress` counts, for either persona, the fraction of objects and fixtures that have been moved from their initial state into that persona's required configuration, and reports the better of the two; it is 0 in the initial scene and 1 for either complete outcome.

## Open and run

From the repository root, use Isaac Sim 6.0:

```bash
bash open_task.sh --task safety
bash open_task.sh --task safety --scene A
bash open_task.sh --task safety --scene B
bash run_task.sh --task safety --persona A --mode simulate --steps 240 --report outputs/safety_A.json
```

Task number `73` is an alias for `safety`. Directly open `scenes/child_pet_safety_g1.usda` for the common initial scene, `scenes/child_pet_safety.usda` for the environment without G1, and `scenes/goal_A.usda` or `goal_B.usda` for directly authored example layouts. Keep the entire repository together so robot assets and shared task code in `scripts/` resolve.

A custom controller can be passed as `--policy module:factory`. It receives exact simulator object poses, fixture joint values, region definitions, the persona preferences, plus G1 joint names, positions, and velocities. Its `step(observation, dt)` returns named joint-position targets in radians. Objects have rigid-body mass and collision; fixture joints are passive with friction and damping; PhysX runs at 120 Hz. The robot has 43 revolute joints, three-finger hands, and a fixed pelvis by default. No task-solving grasp or motion policy is bundled.

Run `build_scene.py` with Isaac Sim Python to regenerate the four USD layers, then `validate.py` for offline checks. The PNG files in `previews/` are actual Isaac Sim RTX captures; `isaac_capture_manifest.json` records their source and image hashes. `validation_report.json` records composition, robot, persona, negative-case, and vendor-asset checks; `runtime_report.json` records the Isaac Sim smoke test and the physics-settled A/B goal fixtures. Example goals show directly authored arrangements, not robot manipulation demonstrations.

The package includes its required G1 USD dependencies under `assets/vendor/` with the original vendor license and provenance; see `THIRD_PARTY_NOTICES.md`.

## Integrated repair (2026-10-17)

Task 73's checked repair and benchmark execution dependencies are integrated under `tasks/`. See the [integration record, source commits, reproduction and remaining limitations](../../validation/task_repairs_20261017.md). The upstream physical results below are historical ten-seed checks, separate from the local integration smoke runs: A: 3/10, B: 9/10.

Imported task-local previews and runtime reports retain their original capture provenance. Furnished backgrounds and 4K images may predate this layout; use the ordinary task scene for reproducing these checks.
User A remains at 3/10; both users have successful episodes, but this is not a reliability qualification for A.
