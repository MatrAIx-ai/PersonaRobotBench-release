# Task 16: Personalized Drawer Organizer

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/drawer_organizer_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/drawer_organizer_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/drawer_organizer_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/drawer_organizer_B.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#drawer_organizer)

From the repository root: `bash open_task.sh --task 16 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

![Personalized Drawer Organizer initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial scene and both persona outcomes](previews/isaac_persona_comparison.png)

Both users start from the same USD scene and receive the exact instruction **“Set up my drawer organizer.”** The persona supplied to the task adapter changes the goal:

- **User A:** Install all three dividers in parallel to form four long sections, then place each pair of similar items together.
- **User B:** Install one lengthwise and two crosswise dividers to form a 2×3 grid, then place exactly one item in each compartment.

Movable objects: three removable slotted dividers and six everyday items. Neither persona is encoded into the initial USD.

## Success criteria

`task_logic.evaluate(state, persona)` returns a binary persona `success` and `metrics.progress` in [0, 1]. Every divider and item must be upright, contained within the drawer, and settled on the drawer floor at runtime.

**User A**

- all three dividers are installed in parallel
- adjacent parallel dividers are spaced by at least 0.16 m
- both items in each category share a compartment
- different categories occupy different compartments

**User B**

- one lengthwise and two crosswise dividers form a 2×3 grid
- the two crosswise dividers are separated by at least 0.28 m
- each of the six items occupies a unique compartment

`progress` is the fraction of the current persona's evaluator predicates that are satisfied; it reaches 1 only for a complete outcome.

## Open and run

From the repository root, use Isaac Sim 6.0:

```bash
bash open_task.sh --task organizer
bash open_task.sh --task organizer --scene A
bash open_task.sh --task organizer --scene B
bash run_task.sh --task organizer --persona A --mode simulate --steps 240 --report outputs/organizer_A.json
```

Task number `16` is an alias for `organizer`. Directly open `scenes/drawer_organizer_g1.usda` for the common initial scene, `scenes/drawer_organizer.usda` for the environment without G1, and `scenes/goal_A.usda` or `goal_B.usda` for directly authored example layouts. Keep the entire repository together so robot assets and shared task code in `scripts/` resolve.

A custom controller can be passed as `--policy module:factory`. It receives the active persona, divider roles, item categories, exact object poses, and G1 joint state. Its `step(observation, dt)` returns named joint-position targets in radians. The dividers and items have rigid-body collision; the dividers contain real collision gaps at their slots so the crossed layout does not depend on colliders passing through one another. No task-solving grasp or motion policy is bundled.

Run `build_scene.py` with Isaac Sim Python to regenerate the four USD layers, then `validate.py` for offline checks. The PNG files in `previews/` are actual Isaac Sim RTX captures; `isaac_capture_manifest.json` records their source and image hashes. `validation_report.json` records composition, robot, persona, negative-case, and vendor-asset checks; `runtime_report.json` records the Isaac Sim smoke test and physics-settled A/B goal fixtures. Example goals show directly authored arrangements, not robot manipulation demonstrations. The captures and settling tests were produced with Isaac Sim 5.1.0.0, while the package targets Isaac Sim 6.0 and retains 5.1-compatible fallbacks.

The package includes its required G1 USD dependencies under `assets/vendor/` with the original vendor license and provenance; see `THIRD_PARTY_NOTICES.md`.
