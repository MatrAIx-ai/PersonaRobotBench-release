# Task 74: Personalized Monitor Height

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/monitor_height_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/monitor_height_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/monitor_height_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/monitor_height_B.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#monitor_height)

From the repository root: `bash open_task.sh --task 74 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

![Personalized Monitor Height initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial scene and both persona outcomes](previews/isaac_persona_comparison.png)

Both users start from the same USD scene and receive the exact instruction **“Set up my monitor.”** The persona supplied to the task adapter changes the goal:

- **User A:** Stand the monitor directly on the centre of the desk with the screen facing the chair, and set the riser flat in the back-left corner of the desk (progressive lenses, wants the screen low).
- **User B:** Set the riser flat in the centre of the desk and stand the monitor on top of it with the screen facing the chair (stiff neck, wants the screen raised).

Movable objects: `riser`, `monitor`. Neither persona is encoded into the initial USD.

## Success criteria

`task_logic.evaluate(state, persona)` returns a binary persona `success` and a persona-independent `metrics.progress` in [0, 1]. Success requires every predicate below for the current persona and (at runtime) all objects settled.

**User A**
- `riser` rests on `desk_back_left` (support height within 2 cm)
- `monitor` rests on `desk_center` (support height within 2 cm)
- `riser` and `monitor` local Z axes point along [0, 0, 1] (cos >= 0.95)
- `monitor` local -Y axis faces direction [0, -1, 0] within 20 deg

**User B**
- `riser` rests on `desk_center` (support height within 2 cm)
- `monitor` rests on top of `riser`
- `riser` and `monitor` local Z axes point along [0, 0, 1] (cos >= 0.95)
- `monitor` local -Y axis faces direction [0, -1, 0] within 20 deg

`progress` counts, for either persona, the fraction of objects and fixtures that have been moved from their initial state into that persona's required configuration, and reports the better of the two; it is 0 in the initial scene and 1 for either complete outcome.

Unlike task 100 (Articulated Monitor Viewing), where the screen's yaw and tilt change on a fixed-height mount, here the monitor is placed directly on the desk or on the riser.

## Open and run

From the repository root, use Isaac Sim 6.0:

```bash
bash open_task.sh --task monitor
bash open_task.sh --task monitor --scene A
bash open_task.sh --task monitor --scene B
bash run_task.sh --task monitor --persona A --mode simulate --steps 240 --report outputs/monitor_A.json
```

Task number `74` is an alias for `monitor`. Directly open `scenes/monitor_height_g1.usda` for the common initial scene, `scenes/monitor_height.usda` for the environment without G1, and `scenes/goal_A.usda` or `goal_B.usda` for directly authored example layouts. Keep the entire repository together so robot assets and shared task code in `scripts/` resolve.

A custom controller can be passed as `--policy module:factory`. It receives exact simulator object poses, fixture joint values, region definitions, the persona preferences, plus G1 joint names, positions, and velocities. Its `step(observation, dt)` returns named joint-position targets in radians. Objects have rigid-body mass and collision; fixture joints are passive with friction and damping; PhysX runs at 120 Hz. The robot has 43 revolute joints, three-finger hands, and a fixed pelvis by default. No task-solving grasp or motion policy is bundled.

Run `build_scene.py` with Isaac Sim Python to regenerate the four USD layers, then `validate.py` for offline checks. The PNG files in `previews/` are actual Isaac Sim RTX captures; `isaac_capture_manifest.json` records their source and image hashes. `validation_report.json` records composition, robot, persona, negative-case, and vendor-asset checks; `runtime_report.json` records the Isaac Sim smoke test and the physics-settled A/B goal fixtures. Example goals show directly authored arrangements, not robot manipulation demonstrations.

The package includes its required G1 USD dependencies under `assets/vendor/` with the original vendor license and provenance; see `THIRD_PARTY_NOTICES.md`.
