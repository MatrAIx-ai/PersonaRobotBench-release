# Task 71: Personalized Waste Sorting

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/waste_sorting_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/waste_sorting_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/waste_sorting_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/waste_sorting_B.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#waste_sorting)

From the repository root: `bash open_task.sh --task 71 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

![Personalized Waste Sorting initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial scene and both persona outcomes](previews/isaac_persona_comparison.png)

Both users start from the same USD scene and receive the exact instruction **“Throw these away.”** The persona supplied to the task adapter changes the goal:

- **User A:** Put the glass bottle in the green left bin, the newspaper and the soda can in the blue middle bin, and the takeout box and the banana peel in the grey right bin; close all three lids (German waste separation).
- **User B:** Put the glass bottle, the soda can, the newspaper and the takeout box in the blue middle bin and the banana peel in the grey right bin; close the right lid and leave the left and middle lids open (US single-stream recycling).

Movable objects: `glass_bottle`, `soda_can`, `newspaper`, `takeout_box`, `banana_peel`. Articulated fixtures: `left_lid` (revolute X joint), `middle_lid` (revolute X joint), `right_lid` (revolute X joint). Neither persona is encoded into the initial USD.

## Success criteria

`task_logic.evaluate(state, persona)` returns a binary persona `success` and a persona-independent `metrics.progress` in [0, 1]. Success requires every predicate below for the current persona, no overlapping movable objects, and (at runtime) all objects settled.

**User A**
- `glass_bottle` is fully inside `left_bin_interior`
- `newspaper` and `soda_can` are fully inside `middle_bin_interior`
- `takeout_box` and `banana_peel` are fully inside `right_bin_interior`
- joints `left_lid`, `middle_lid` and `right_lid` are between -8 and 2 deg (closed)

**User B**
- `glass_bottle`, `soda_can`, `newspaper` and `takeout_box` are fully inside `middle_bin_open`
- the centres of `glass_bottle`, `soda_can`, `newspaper` and `takeout_box` lie inside `middle_bin_interior`
- `banana_peel` is fully inside `right_bin_interior`
- joint `right_lid` is between -8 and 2 deg (closed)
- joints `middle_lid` and `left_lid` are between -110 and -60 deg (open)

`progress` counts, for either persona, the fraction of objects and fixtures that have been moved from their initial state into that persona's required configuration, and reports the better of the two; it is 0 in the initial scene and 1 for either complete outcome.

## Open and run

From the repository root, use Isaac Sim 6.0:

```bash
bash open_task.sh --task waste
bash open_task.sh --task waste --scene A
bash open_task.sh --task waste --scene B
bash run_task.sh --task waste --persona A --mode simulate --steps 240 --report outputs/waste_A.json
```

Task number `71` is an alias for `waste`. Directly open `scenes/waste_sorting_g1.usda` for the common initial scene, `scenes/waste_sorting.usda` for the environment without G1, and `scenes/goal_A.usda` or `goal_B.usda` for directly authored example layouts. Keep the entire repository together so robot assets and shared task code in `scripts/` resolve.

A custom controller can be passed as `--policy module:factory`. It receives exact simulator object poses, fixture joint values, region definitions, the persona preferences, plus G1 joint names, positions, and velocities. Its `step(observation, dt)` returns named joint-position targets in radians. Objects have rigid-body mass and collision; fixture joints are passive with friction and damping; PhysX runs at 120 Hz. The robot has 43 revolute joints, three-finger hands, and a fixed pelvis by default. No task-solving grasp or motion policy is bundled.

Run `build_scene.py` with Isaac Sim Python to regenerate the four USD layers, then `validate.py` for offline checks. The PNG files in `previews/` are actual Isaac Sim RTX captures; `isaac_capture_manifest.json` records their source and image hashes. `validation_report.json` records composition, robot, persona, negative-case, and vendor-asset checks; `runtime_report.json` records the Isaac Sim smoke test and the physics-settled A/B goal fixtures. Example goals show directly authored arrangements, not robot manipulation demonstrations.

The package includes its required G1 USD dependencies under `assets/vendor/` with the original vendor license and provenance; see `THIRD_PARTY_NOTICES.md`.
