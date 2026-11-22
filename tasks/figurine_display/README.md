# Task 81: Personalized Shelf Display

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/figurine_display_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/figurine_display_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/figurine_display_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/figurine_display_B.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#figurine_display)

From the repository root: `bash open_task.sh --task 81 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

![Personalized Shelf Display initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial scene and both persona outcomes](previews/isaac_persona_comparison.png)

Both users start from the same USD scene and receive the exact instruction **“Arrange my figurines.”** The persona supplied to the task adapter changes the goal:

- **User A:** Stand all four figurines upright on the display shelf (collector, whole set in story order), one per slot from left to right: dragon, knight, wizard, castle; close the lid of the empty storage box.
- **User B:** Stand the dragon upright in the centre of the display shelf (minimalist, only the favourite on show); put the knight, the wizard and the castle inside the storage box and close its lid.

Movable objects: `dragon`, `knight`, `wizard`, `castle`. Articulated fixtures: `box_lid` (revolute X joint). Neither persona is encoded into the initial USD.

## Success criteria

`task_logic.evaluate(state, persona)` returns a binary persona `success` and a persona-independent `metrics.progress` in [0, 1]. Success requires every predicate below for the current persona, no overlapping movable objects, and (at runtime) all objects settled.

**User A**
- `dragon` rests on `display_shelf` (support height within 2 cm)
- `dragon` rests on `slot_1` (support height within 2 cm)
- `knight` rests on `slot_2` (support height within 2 cm)
- `wizard` rests on `slot_3` (support height within 2 cm)
- `castle` rests on `slot_4` (support height within 2 cm)
- `dragon`, `knight`, `wizard` and `castle` local Z axes each point along [0, 0, 1] (cos >= 0.95)
- joint `box_lid` is between -8 and 2 deg (closed)

**User B**
- `dragon` rests on `display_shelf` (support height within 2 cm)
- `dragon` rests on `slot_center` (support height within 2 cm)
- `knight`, `wizard` and `castle` are each fully inside `storage_box_interior`
- `dragon` local Z axis points along [0, 0, 1] (cos >= 0.95)
- joint `box_lid` is between -8 and 2 deg (closed)

`progress` counts, for either persona, the fraction of objects and fixtures that have been moved from their initial state into that persona's required configuration, and reports the better of the two; it is 0 in the initial scene and 1 for either complete outcome.

## Open and run

From the repository root, use Isaac Sim 6.0:

```bash
bash open_task.sh --task figurines
bash open_task.sh --task figurines --scene A
bash open_task.sh --task figurines --scene B
bash run_task.sh --task figurines --persona A --mode simulate --steps 240 --report outputs/figurines_A.json
```

Task number `81` is an alias for `figurines`. Directly open `scenes/figurine_display_g1.usda` for the common initial scene, `scenes/figurine_display.usda` for the environment without G1, and `scenes/goal_A.usda` or `goal_B.usda` for directly authored example layouts. Keep the entire repository together so robot assets and shared task code in `scripts/` resolve.

A custom controller can be passed as `--policy module:factory`. It receives exact simulator object poses, fixture joint values, region definitions, the persona preferences, plus G1 joint names, positions, and velocities. Its `step(observation, dt)` returns named joint-position targets in radians. Objects have rigid-body mass and collision; fixture joints are passive with friction and damping; PhysX runs at 120 Hz. The robot has 43 revolute joints, three-finger hands, and a fixed pelvis by default. No task-solving grasp or motion policy is bundled.

Run `build_scene.py` with Isaac Sim Python to regenerate the four USD layers, then `validate.py` for offline checks. The PNG files in `previews/` are actual Isaac Sim RTX captures; `isaac_capture_manifest.json` records their source and image hashes. `validation_report.json` records composition, robot, persona, negative-case, and vendor-asset checks; `runtime_report.json` records the Isaac Sim smoke test and the physics-settled A/B goal fixtures. Example goals show directly authored arrangements, not robot manipulation demonstrations.

The package includes its required G1 USD dependencies under `assets/vendor/` with the original vendor license and provenance; see `THIRD_PARTY_NOTICES.md`.
