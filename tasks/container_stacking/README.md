# Task 15: Personalized Container Stacking

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/container_stacking_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/container_stacking_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/container_stacking_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/container_stacking_B.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#container_stacking)

From the repository root: `bash open_task.sh --task 15 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

![Personalized Container Stacking initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial scene and both persona outcomes](previews/isaac_persona_comparison.png)

Both users start from the same USD scene and receive the exact instruction **“Store these containers.”** The persona supplied to the task adapter changes the goal:

- **User A:** Make two separate two-container stacks, with the heavier container below the lighter one in each stack.
- **User B:** Make one compact four-container vertical stack, ordered strictly heaviest to lightest from bottom to top, with every label facing the user.

Movable objects: four labeled rigid containers with distinct masses. Neither persona is encoded into the initial USD.

## Success criteria

`task_logic.evaluate(state, persona)` returns a binary persona `success` and `metrics.progress` in [0, 1]. Every container must be upright and inside the storage region. Every elevated container must have exactly one aligned physical support, each stack must terminate on the table, and heavier containers must be below lighter containers. At runtime, all containers must also be settled.

**User A**

- exactly two stacks containing two containers each
- no stack higher than two containers
- base containers of the two stacks are at least 0.38 m apart

**User B**

- exactly one vertical stack containing all four containers
- container centers are vertically aligned within 0.045 m
- every local label face points toward the user with cosine similarity at least 0.95

`progress` is the fraction of the current persona's evaluator predicates that are satisfied; it reaches 1 only for a complete outcome.

## Open and run

From the repository root, use Isaac Sim 6.0:

```bash
bash open_task.sh --task containers
bash open_task.sh --task containers --scene A
bash open_task.sh --task containers --scene B
bash run_task.sh --task containers --persona A --mode simulate --steps 240 --report outputs/container_A.json
```

Task number `15` is an alias for `containers`. Directly open `scenes/container_stacking_g1.usda` for the common initial scene, `scenes/container_stacking.usda` for the environment without G1, and `scenes/goal_A.usda` or `goal_B.usda` for directly authored example layouts. Keep the entire repository together so robot assets and shared task code in `scripts/` resolve.

A custom controller can be passed as `--policy module:factory`. It receives persona preferences, container poses, mass and weight metadata, label-local orientation, and G1 joint state. Its `step(observation, dt)` returns named joint-position targets in radians. The containers have rigid-body mass and collision; PhysX runs at 120 Hz. No task-solving grasp or motion policy is bundled.

Run `build_scene.py` with Isaac Sim Python to regenerate the four USD layers, then `validate.py` for offline checks. The PNG files in `previews/` are actual Isaac Sim RTX captures; `isaac_capture_manifest.json` records their source and image hashes. `validation_report.json` records composition, robot, persona, negative-case, and vendor-asset checks; `runtime_report.json` records the Isaac Sim smoke test and physics-settled A/B goal fixtures. Example goals show directly authored arrangements, not robot manipulation demonstrations. The captures and settling tests were produced with Isaac Sim 5.1.0.0, while the package targets Isaac Sim 6.0 and retains 5.1-compatible fallbacks.

The package includes its required G1 USD dependencies under `assets/vendor/` with the original vendor license and provenance; see `THIRD_PARTY_NOTICES.md`.
