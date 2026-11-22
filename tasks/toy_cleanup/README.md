# Task 47: Personalized Toy Cleanup

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/toy_cleanup_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/toy_cleanup_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/toy_cleanup_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/toy_cleanup_B.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#toy_cleanup)

From the repository root: `bash open_task.sh --task 47 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

![Personalized Toy Cleanup initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial scene and both persona outcomes](previews/isaac_persona_comparison.png)

Both users start from the same USD scene and receive the exact instruction **“Put away the toys.”** The persona supplied to the task adapter changes the goal:

- **User A:** Put the ball and the toy car in the toy bin and close the lid; put the block on the low shelf.
- **User B:** Put the block in the toy bin and leave the lid open; put the ball and the toy car side by side on the low shelf with the car to the left of the ball.

Movable objects: `ball`, `toy_car`, `block`. Articulated fixtures: `bin_lid` (revolute X joint). Neither persona is encoded into the initial USD.

## Success criteria

`task_logic.evaluate(state, persona)` returns a binary persona `success` and a persona-independent `metrics.progress` in [0, 1]. Success requires every predicate below for the current persona, no overlapping movable objects, and (at runtime) all objects settled.

**User A**
- `ball` is fully inside `bin_interior`
- `toy_car` is fully inside `bin_interior`
- joint `bin_lid` is between -8 and 2 deg
- `block` rests on `low_shelf` (support height within 2 cm)

**User B**
- `block` is fully inside `bin_interior`
- joint `bin_lid` is between -115 and -60 deg
- `ball` rests on `low_shelf` (support height within 2 cm)
- `toy_car` rests on `low_shelf` (support height within 2 cm)
- `toy_car` is left of `ball` within 15 cm, same row (|dy| <= 5 cm)

`progress` counts, for either persona, the fraction of objects and fixtures that have been moved from their initial state into that persona's required configuration, and reports the better of the two; it is 0 in the initial scene and 1 for either complete outcome.

## Open and run

From the repository root, use Isaac Sim 6.0:

```bash
bash open_task.sh --task toys
bash open_task.sh --task toys --scene A
bash open_task.sh --task toys --scene B
bash run_task.sh --task toys --persona A --mode simulate --steps 240 --report outputs/toys_A.json
```

Task number `47` is an alias for `toys`. Directly open `scenes/toy_cleanup_g1.usda` for the common initial scene, `scenes/toy_cleanup.usda` for the environment without G1, and `scenes/goal_A.usda` or `goal_B.usda` for directly authored example layouts. Keep the entire repository together so robot assets and shared task code in `scripts/` resolve.

A custom controller can be passed as `--policy module:factory`. It receives exact simulator object poses, fixture joint values, region definitions, the persona preferences, plus G1 joint names, positions, and velocities. Its `step(observation, dt)` returns named joint-position targets in radians. Objects have rigid-body mass and collision; fixture joints are passive with friction and damping; PhysX runs at 120 Hz. The robot has 43 revolute joints, three-finger hands, and a fixed pelvis by default. No task-solving grasp or motion policy is bundled.

Run `build_scene.py` with Isaac Sim Python to regenerate the four USD layers, then `validate.py` for offline checks. The PNG files in `previews/` are actual Isaac Sim RTX captures; `isaac_capture_manifest.json` records their source and image hashes. `validation_report.json` records composition, robot, persona, negative-case, and vendor-asset checks; `runtime_report.json` records the Isaac Sim smoke test and the physics-settled A/B goal fixtures. Example goals show directly authored arrangements, not robot manipulation demonstrations.

The package includes its required G1 USD dependencies under `assets/vendor/` with the original vendor license and provenance; see `THIRD_PARTY_NOTICES.md`.
