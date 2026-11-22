# Task 77: Personalized Cutting Station

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/cutting_station_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/cutting_station_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/cutting_station_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/cutting_station_B.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#cutting_station)

From the repository root: `bash open_task.sh --task 77 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

![Personalized Cutting Station initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial scene and both persona outcomes](previews/isaac_persona_comparison.png)

Both users start from the same USD scene and receive the exact instruction **“Set up my cutting board.”** The persona supplied to the task adapter changes the goal:

- **User A:** Put the cutting board flat at the counter's front centre, the chef's knife flat to the left of the board (left-handed) with the blade pointing away from you, the prep bowl upright to the right of the board, and the towel flat behind the board.
- **User B:** Put the cutting board flat at the counter's front centre, the chef's knife flat to the right of the board (right-handed) with the blade pointing away from you, the prep bowl upright to the left of the board, and the towel flat behind the board.

Movable objects: `cutting_board`, `chef_knife`, `prep_bowl`, `kitchen_towel`. Neither persona is encoded into the initial USD.

## Success criteria

`task_logic.evaluate(state, persona)` returns a binary persona `success` and a persona-independent `metrics.progress` in [0, 1]. Success requires every predicate below for the current persona, no overlapping movable objects, and (at runtime) all objects settled.

**User A**
- `cutting_board` rests on `board_zone` (support height within 1.5 cm)
- `chef_knife` rests on `left_zone` (support height within 1.5 cm)
- `prep_bowl` rests on `right_zone` (support height within 1.5 cm)
- `kitchen_towel` rests on `back_center` (support height within 1.5 cm)
- `cutting_board`, `chef_knife`, `prep_bowl` and `kitchen_towel` local Z axes each point along [0, 0, 1] (cos >= 0.95)
- `chef_knife` local Y axis points along [0, 1, 0] (cos >= 0.9)

**User B**
- `cutting_board` rests on `board_zone` (support height within 1.5 cm)
- `chef_knife` rests on `right_zone` (support height within 1.5 cm)
- `prep_bowl` rests on `left_zone` (support height within 1.5 cm)
- `kitchen_towel` rests on `back_center` (support height within 1.5 cm)
- `cutting_board`, `chef_knife`, `prep_bowl` and `kitchen_towel` local Z axes each point along [0, 0, 1] (cos >= 0.95)
- `chef_knife` local Y axis points along [0, 1, 0] (cos >= 0.9)

`progress` counts, for either persona, the fraction of objects and fixtures that have been moved from their initial state into that persona's required configuration, and reports the better of the two; it is 0 in the initial scene and 1 for either complete outcome.

## Open and run

From the repository root, use Isaac Sim 6.0:

```bash
bash open_task.sh --task cutting
bash open_task.sh --task cutting --scene A
bash open_task.sh --task cutting --scene B
bash run_task.sh --task cutting --persona A --mode simulate --steps 240 --report outputs/cutting_A.json
```

Task number `77` is an alias for `cutting`. Directly open `scenes/cutting_station_g1.usda` for the common initial scene, `scenes/cutting_station.usda` for the environment without G1, and `scenes/goal_A.usda` or `goal_B.usda` for directly authored example layouts. Keep the entire repository together so robot assets and shared task code in `scripts/` resolve.

A custom controller can be passed as `--policy module:factory`. It receives exact simulator object poses, fixture joint values, region definitions, the persona preferences, plus G1 joint names, positions, and velocities. Its `step(observation, dt)` returns named joint-position targets in radians. Objects have rigid-body mass and collision; fixture joints are passive with friction and damping; PhysX runs at 120 Hz. The robot has 43 revolute joints, three-finger hands, and a fixed pelvis by default. No task-solving grasp or motion policy is bundled.

Run `build_scene.py` with Isaac Sim Python to regenerate the four USD layers, then `validate.py` for offline checks. The PNG files in `previews/` are actual Isaac Sim RTX captures; `isaac_capture_manifest.json` records their source and image hashes. `validation_report.json` records composition, robot, persona, negative-case, and vendor-asset checks; `runtime_report.json` records the Isaac Sim smoke test and the physics-settled A/B goal fixtures. Example goals show directly authored arrangements, not robot manipulation demonstrations.

The package includes its required G1 USD dependencies under `assets/vendor/` with the original vendor license and provenance; see `THIRD_PARTY_NOTICES.md`.
