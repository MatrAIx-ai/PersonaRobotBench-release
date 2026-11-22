# Task 58: Personalized Bathroom Counter

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/bathroom_counter_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/bathroom_counter_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/bathroom_counter_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/bathroom_counter_B.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#bathroom_counter)

From the repository root: `bash open_task.sh --task 58 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

![Personalized Bathroom Counter initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial scene and both persona outcomes](previews/isaac_persona_comparison.png)

Both users start from the same USD scene and receive the exact instruction **“Tidy my bathroom counter.”** The persona supplied to the task adapter changes the goal:

- **User A:** Stand the toothbrush in the left cup, lay the toothpaste on the counter to the left of the left cup, put the lotion inside the mirror cabinet and close the door.
- **User B:** Stand the toothbrush in the right cup, put the toothpaste inside the mirror cabinet and close the door, and stand the lotion on the counter to the right of the right cup.

Movable objects: `toothbrush`, `toothpaste`, `lotion`. Articulated fixtures: `cabinet_door` (revolute Z joint). Neither persona is encoded into the initial USD.

## Success criteria

`task_logic.evaluate(state, persona)` returns a binary persona `success` and a persona-independent `metrics.progress` in [0, 1]. Success requires every predicate below for the current persona, no overlapping movable objects, and (at runtime) all objects settled.

**User A**
- the centre of `toothbrush` lies inside `cup_left_zone`
- `toothbrush` local Z axis points along [0, 0, 1] (cos >= 0.7)
- `toothpaste` rests on `beside_left_cup` (support height within 2 cm)
- `lotion` rests on `cabinet_shelf` (support height within 3 cm)
- `lotion` local Z axis points along [0, 0, 1] (cos >= 0.9)
- joint `cabinet_door` is between -6 and 1 deg

**User B**
- the centre of `toothbrush` lies inside `cup_right_zone`
- `toothbrush` local Z axis points along [0, 0, 1] (cos >= 0.7)
- `toothpaste` rests on `cabinet_shelf` (support height within 3 cm)
- `lotion` rests on `right_of_right_cup` (support height within 2 cm)
- `lotion` local Z axis points along [0, 0, 1] (cos >= 0.9)
- joint `cabinet_door` is between -6 and 1 deg

`progress` counts, for either persona, the fraction of objects and fixtures that have been moved from their initial state into that persona's required configuration, and reports the better of the two; it is 0 in the initial scene and 1 for either complete outcome.

## Open and run

From the repository root, use Isaac Sim 6.0:

```bash
bash open_task.sh --task bathroom
bash open_task.sh --task bathroom --scene A
bash open_task.sh --task bathroom --scene B
bash run_task.sh --task bathroom --persona A --mode simulate --steps 240 --report outputs/bathroom_A.json
```

Task number `58` is an alias for `bathroom`. Directly open `scenes/bathroom_counter_g1.usda` for the common initial scene, `scenes/bathroom_counter.usda` for the environment without G1, and `scenes/goal_A.usda` or `goal_B.usda` for directly authored example layouts. Keep the entire repository together so robot assets and shared task code in `scripts/` resolve.

A custom controller can be passed as `--policy module:factory`. It receives exact simulator object poses, fixture joint values, region definitions, the persona preferences, plus G1 joint names, positions, and velocities. Its `step(observation, dt)` returns named joint-position targets in radians. Objects have rigid-body mass and collision; fixture joints are passive with friction and damping; PhysX runs at 120 Hz. The robot has 43 revolute joints, three-finger hands, and a fixed pelvis by default. No task-solving grasp or motion policy is bundled.

Run `build_scene.py` with Isaac Sim Python to regenerate the four USD layers, then `validate.py` for offline checks. The PNG files in `previews/` are actual Isaac Sim RTX captures; `isaac_capture_manifest.json` records their source and image hashes. `validation_report.json` records composition, robot, persona, negative-case, and vendor-asset checks; `runtime_report.json` records the Isaac Sim smoke test and the physics-settled A/B goal fixtures. Example goals show directly authored arrangements, not robot manipulation demonstrations.

The package includes its required G1 USD dependencies under `assets/vendor/` with the original vendor license and provenance; see `THIRD_PARTY_NOTICES.md`.
