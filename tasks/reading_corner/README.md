# Task 65: Personalized Reading Corner

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/reading_corner_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/reading_corner_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/reading_corner_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/reading_corner_B.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#reading_corner)

From the repository root: `bash open_task.sh --task 65 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

![Personalized Reading Corner initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial scene and both persona outcomes](previews/isaac_persona_comparison.png)

Both users start from the same USD scene and receive the exact instruction **“Set up my reading corner.”** The persona supplied to the task adapter changes the goal:

- **User A:** Put the book on the side table with the glasses case on top of it, turn the reading lamp to full brightness (knob at 270 degrees), and leave the side-table drawer open.
- **User B:** Put the book on the seat of the armchair, put the glasses case in the side-table drawer and close the drawer, and turn the reading lamp to 30% brightness (knob at 81 degrees).

Movable objects: `book`, `glasses_case`. Articulated fixtures: `side_drawer` (prismatic Y joint), `dimmer_knob` (revolute Z joint). Neither persona is encoded into the initial USD.

## Success criteria

`task_logic.evaluate(state, persona)` returns a binary persona `success` and a persona-independent `metrics.progress` in [0, 1]. Success requires every predicate below for the current persona, no overlapping movable objects, and (at runtime) all objects settled.

**User A**
- `book` rests on `side_table_top` (support height within 2 cm)
- `glasses_case` rests on top of `book`
- joint `dimmer_knob` is between 255 and 271 deg
- joint `side_drawer` is between -0.23 and -0.1 m

**User B**
- `book` rests on `seat` (support height within 2 cm)
- `glasses_case` is fully inside `drawer_interior_closed`
- joint `side_drawer` is between -0.015 and 0.005 m
- joint `dimmer_knob` is between 66 and 96 deg

`progress` counts, for either persona, the fraction of objects and fixtures that have been moved from their initial state into that persona's required configuration, and reports the better of the two; it is 0 in the initial scene and 1 for either complete outcome.

## Open and run

From the repository root, use Isaac Sim 6.0:

```bash
bash open_task.sh --task reading
bash open_task.sh --task reading --scene A
bash open_task.sh --task reading --scene B
bash run_task.sh --task reading --persona A --mode simulate --steps 240 --report outputs/reading_A.json
```

Task number `65` is an alias for `reading`. Directly open `scenes/reading_corner_g1.usda` for the common initial scene, `scenes/reading_corner.usda` for the environment without G1, and `scenes/goal_A.usda` or `goal_B.usda` for directly authored example layouts. Keep the entire repository together so robot assets and shared task code in `scripts/` resolve.

A custom controller can be passed as `--policy module:factory`. It receives exact simulator object poses, fixture joint values, region definitions, the persona preferences, plus G1 joint names, positions, and velocities. Its `step(observation, dt)` returns named joint-position targets in radians. Objects have rigid-body mass and collision; fixture joints are passive with friction and damping; PhysX runs at 120 Hz. The robot has 43 revolute joints, three-finger hands, and a fixed pelvis by default. No task-solving grasp or motion policy is bundled.

Run `build_scene.py` with Isaac Sim Python to regenerate the four USD layers, then `validate.py` for offline checks. The PNG files in `previews/` are actual Isaac Sim RTX captures; `isaac_capture_manifest.json` records their source and image hashes. `validation_report.json` records composition, robot, persona, negative-case, and vendor-asset checks; `runtime_report.json` records the Isaac Sim smoke test and the physics-settled A/B goal fixtures. Example goals show directly authored arrangements, not robot manipulation demonstrations.

The package includes its required G1 USD dependencies under `assets/vendor/` with the original vendor license and provenance; see `THIRD_PARTY_NOTICES.md`.
