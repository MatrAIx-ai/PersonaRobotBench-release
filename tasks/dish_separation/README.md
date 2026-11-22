# Task 76: Personalized Dish Separation

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/dish_separation_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/dish_separation_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/dish_separation_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/dish_separation_B.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#dish_separation)

From the repository root: `bash open_task.sh --task 76 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

![Personalized Dish Separation initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial scene and both persona outcomes](previews/isaac_persona_comparison.png)

Both users start from the same USD scene and receive the exact instruction **“Put away the plates.”** The persona supplied to the task adapter changes the goal:

- **User A:** Lay the two red-rimmed meat plates flat in the left compartment of the upper cabinet and the two blue-rimmed dairy plates flat in the right compartment (kosher kitchen), then close both doors.
- **User B:** Lay all four plates flat in the left compartment of the upper cabinet (one everyday set), close the left door and leave the right door open.

Movable objects: `red_plate_1`, `blue_plate_1`, `red_plate_2`, `blue_plate_2`. Articulated fixtures: `left_door` (revolute Z joint), `right_door` (revolute Z joint). Neither persona is encoded into the initial USD.

## Success criteria

`task_logic.evaluate(state, persona)` returns a binary persona `success` and a persona-independent `metrics.progress` in [0, 1]. Success requires every predicate below for the current persona and (at runtime) all objects settled; because plates may share a compartment, they are not checked for overlap.

**User A**
- `red_plate_1` and `red_plate_2` are fully inside `left_shelf`
- `blue_plate_1` and `blue_plate_2` are fully inside `right_shelf`
- `red_plate_1`, `red_plate_2`, `blue_plate_1` and `blue_plate_2` local Z axes each point along [0, 0, 1] (cos >= 0.97)
- joint `left_door` is between -6 and 1 deg (closed)
- joint `right_door` is between -1 and 6 deg (closed)

**User B**
- `red_plate_1`, `red_plate_2`, `blue_plate_1` and `blue_plate_2` are fully inside `left_shelf`
- `red_plate_1`, `red_plate_2`, `blue_plate_1` and `blue_plate_2` local Z axes each point along [0, 0, 1] (cos >= 0.97)
- joint `left_door` is between -6 and 1 deg (closed)
- joint `right_door` is between 60 and 100 deg (open)

`progress` counts, for either persona, the fraction of objects and fixtures that have been moved from their initial state into that persona's required configuration, and reports the better of the two; it is 0 in the initial scene and 1 for either complete outcome.

Unlike Task 63 (Personalized Dish Storage), where the two users distribute a plate, a bowl and a cup differently among an upper cabinet, a cup rack and a drawer, here the persona decides whether the meat and dairy plates are kept in separate cabinet compartments or share one.

## Open and run

From the repository root, use Isaac Sim 6.0:

```bash
bash open_task.sh --task plates
bash open_task.sh --task plates --scene A
bash open_task.sh --task plates --scene B
bash run_task.sh --task plates --persona A --mode simulate --steps 240 --report outputs/plates_A.json
```

Task number `76` is an alias for `plates`. Directly open `scenes/dish_separation_g1.usda` for the common initial scene, `scenes/dish_separation.usda` for the environment without G1, and `scenes/goal_A.usda` or `goal_B.usda` for directly authored example layouts. Keep the entire repository together so robot assets and shared task code in `scripts/` resolve.

A custom controller can be passed as `--policy module:factory`. It receives exact simulator object poses, fixture joint values, region definitions, the persona preferences, plus G1 joint names, positions, and velocities. Its `step(observation, dt)` returns named joint-position targets in radians. Objects have rigid-body mass and collision; fixture joints are passive with friction and damping; PhysX runs at 120 Hz. The robot has 43 revolute joints, three-finger hands, and a fixed pelvis by default. No task-solving grasp or motion policy is bundled.

Run `build_scene.py` with Isaac Sim Python to regenerate the four USD layers, then `validate.py` for offline checks. The PNG files in `previews/` are actual Isaac Sim RTX captures; `isaac_capture_manifest.json` records their source and image hashes. `validation_report.json` records composition, robot, persona, negative-case, and vendor-asset checks; `runtime_report.json` records the Isaac Sim smoke test and the physics-settled A/B goal fixtures. Example goals show directly authored arrangements, not robot manipulation demonstrations.

The package includes its required G1 USD dependencies under `assets/vendor/` with the original vendor license and provenance; see `THIRD_PARTY_NOTICES.md`.
