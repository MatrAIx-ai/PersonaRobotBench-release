# Task 78: Personalized Pantry Loading

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/pantry_loading_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/pantry_loading_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/pantry_loading_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/pantry_loading_B.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#pantry_loading)

From the repository root: `bash open_task.sh --task 78 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

![Personalized Pantry Loading initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial scene and both persona outcomes](previews/isaac_persona_comparison.png)

Both users start from the same USD scene and receive the exact instruction **“Put away the groceries.”** The persona supplied to the task adapter changes the goal:

- **User A:** Put all four groceries upright on the high shelf, with the water pack and the rice bag at its front edge (uses a walker, cannot bend down).
- **User B:** Put the water pack and the rice bag on the low shelf and the cereal and cracker boxes on the high shelf, all upright (stores by weight for stability).

Movable objects: `cereal_box`, `cracker_box`, `water_pack`, `rice_bag`. Neither persona is encoded into the initial USD.

## Success criteria

`task_logic.evaluate(state, persona)` returns a binary persona `success` and a persona-independent `metrics.progress` in [0, 1]. Success requires every predicate below for the current persona, no overlapping movable objects, and (at runtime) all objects settled.

**User A**
- `cereal_box`, `cracker_box`, `water_pack` and `rice_bag` each rest on `shelf_high` (support height within 2 cm)
- the centres of `water_pack` and `rice_bag` each lie inside `shelf_high_front`
- `cereal_box`, `cracker_box`, `water_pack` and `rice_bag` local Z axes each point along [0, 0, 1] (cos >= 0.95)

**User B**
- `cereal_box` and `cracker_box` each rest on `shelf_high` (support height within 2 cm)
- `water_pack` and `rice_bag` each rest on `shelf_low` (support height within 2 cm)
- `cereal_box`, `cracker_box`, `water_pack` and `rice_bag` local Z axes each point along [0, 0, 1] (cos >= 0.95)

`progress` counts, for either persona, the fraction of objects and fixtures that have been moved from their initial state into that persona's required configuration, and reports the better of the two; it is 0 in the initial scene and 1 for either complete outcome.

## Open and run

From the repository root, use Isaac Sim 6.0:

```bash
bash open_task.sh --task pantry
bash open_task.sh --task pantry --scene A
bash open_task.sh --task pantry --scene B
bash run_task.sh --task pantry --persona A --mode simulate --steps 240 --report outputs/pantry_A.json
```

Task number `78` is an alias for `pantry`. Directly open `scenes/pantry_loading_g1.usda` for the common initial scene, `scenes/pantry_loading.usda` for the environment without G1, and `scenes/goal_A.usda` or `goal_B.usda` for directly authored example layouts. Keep the entire repository together so robot assets and shared task code in `scripts/` resolve.

A custom controller can be passed as `--policy module:factory`. It receives exact simulator object poses, fixture joint values, region definitions, the persona preferences, plus G1 joint names, positions, and velocities. Its `step(observation, dt)` returns named joint-position targets in radians. Objects have rigid-body mass and collision; fixture joints are passive with friction and damping; PhysX runs at 120 Hz. The robot has 43 revolute joints, three-finger hands, and a fixed pelvis by default. No task-solving grasp or motion policy is bundled.

Run `build_scene.py` with Isaac Sim Python to regenerate the four USD layers, then `validate.py` for offline checks. The PNG files in `previews/` are actual Isaac Sim RTX captures; `isaac_capture_manifest.json` records their source and image hashes. `validation_report.json` records composition, robot, persona, negative-case, and vendor-asset checks; `runtime_report.json` records the Isaac Sim smoke test and the physics-settled A/B goal fixtures. Example goals show directly authored arrangements, not robot manipulation demonstrations.

The package includes its required G1 USD dependencies under `assets/vendor/` with the original vendor license and provenance; see `THIRD_PARTY_NOTICES.md`.
