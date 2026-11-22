# Task 26: Personalized Serving Tray Loading

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/serving_tray_loading_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/serving_tray_loading_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/serving_tray_loading_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/serving_tray_loading_B.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#serving_tray_loading)

From the repository root: `bash open_task.sh --task 26 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

![Personalized Serving Tray Loading initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial scene and both persona outcomes](previews/isaac_persona_comparison.png)

Both users start from the same USD scene and receive the exact instruction **“Load my serving tray.”** The persona supplied to the task adapter changes the goal:

- **User A:** Keep the plate and bowl near the tray center and arrange all four objects so the loaded tray's overall center of mass remains close to its center.
- **User B:** Place the cup and snack container near the front of the tray and leave enough clearance around every object for easy retrieval.

Movable objects: `cup`, `bowl`, `plate`, and `snack_container`. Neither persona is encoded into the initial USD.

## Success criteria

`task_logic.evaluate(state, persona)` returns a binary persona `success` and `metrics.progress` in [0, 1]. Every item must remain upright, rest on the tray, fit inside its rim, and be settled at runtime.

**User A**

- the mass-weighted planar center of mass is within 0.05 m of the tray center
- the heavier `plate` and `bowl` are each within 0.16 m of the tray center
- the arrangement spans at least 0.24 m in X and 0.18 m in Y

**User B**

- `cup` and `snack_container` are in the front zone at Y ≤ 0.12 m
- both frequently used items are closer to the front than the other objects
- every pair of objects has at least 0.08 m edge-to-edge retrieval clearance

`progress` is the fraction of the current persona's evaluator predicates that are satisfied; it reaches 1 only for a complete outcome.

## Open and run

From the repository root, use Isaac Sim 6.0:

```bash
bash open_task.sh --task tray
bash open_task.sh --task tray --scene A
bash open_task.sh --task tray --scene B
bash run_task.sh --task tray --persona A --mode simulate --steps 240 --report outputs/tray_A.json
```

Task number `26` is an alias for `tray`. Directly open `scenes/serving_tray_loading_g1.usda` for the common initial scene, `scenes/serving_tray_loading.usda` for the environment without G1, and `scenes/goal_A.usda` or `goal_B.usda` for directly authored example layouts. Keep the entire repository together so robot assets and shared task code in `scripts/` resolve.

A custom controller can be passed as `--policy module:factory`. It receives the active persona, exact object poses, physical masses, frequently-used metadata, and G1 joint state. Its `step(observation, dt)` returns named joint-position targets in radians. The serving pieces have rigid-body mass and collision; the tray remains fixed on the table because carrying the loaded tray is outside this task's scope. No task-solving grasp or motion policy is bundled.

Run `build_scene.py` with Isaac Sim Python to regenerate the four USD layers, then `validate.py` for offline checks. The PNG files in `previews/` are actual Isaac Sim RTX captures; `isaac_capture_manifest.json` records their source and image hashes. `validation_report.json` records composition, robot, persona, negative-case, and vendor-asset checks; `runtime_report.json` records the Isaac Sim smoke test and physics-settled A/B goal fixtures. Example goals show directly authored arrangements, not robot manipulation demonstrations. The captures and settling tests were produced with Isaac Sim 5.1.0.0, while the package targets Isaac Sim 6.0 and retains a 5.1-compatible runner.

The package includes its required G1 USD dependencies under `assets/vendor/` with the original vendor license and provenance; see `THIRD_PARTY_NOTICES.md`.
