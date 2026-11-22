# Task 40: Personalized Fridge Organization

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/fridge_organization_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/fridge_organization_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/fridge_organization_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/fridge_organization_B.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#fridge_organization)

From the repository root: `bash open_task.sh --task 40 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

<!-- task-previews:start -->
![Initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial and persona reference layouts — Isaac Sim renders](previews/isaac_persona_comparison.png)

[Capture provenance](previews/isaac_capture_manifest.json)

Static renders show directly authored reference layouts; robot execution is unverified.
<!-- task-previews:end -->

Shared instruction: **“Put away my groceries.”** The initial scene and instruction are identical for every persona.

- **A:** Store fruits on the upper shelf and drinks on the lower shelf; keep my frequently used apple and water near the front.
- **B:** Store fruits on the lower shelf and drinks on the upper shelf; group both snacks together at the front.

## Build and inspect

From the repository root:

```bash
bash scripts/usd_python.sh tasks/fridge_organization/build_scene.py
bash scripts/usd_python.sh tasks/fridge_organization/validate.py
bash scripts/isaac_python.sh tasks/fridge_organization/run_task.py --persona A --mode inspect
bash scripts/isaac_python.sh tasks/fridge_organization/run_task.py --persona B --mode simulate --headless --steps 240
```

Open `scenes/fridge_organization_g1.usda` for the shared initial scene, or `scenes/goal_<persona>.usda` for directly authored example outcomes. Reference layouts are not robot rollouts. Keep the repository together: the scene references the existing G1 assets in `tasks/shared_desk/assets/vendor/` and the shared Python helpers in `scripts/`.

## Evaluation and assumptions

An open-front fridge avoids an unspecified door-closing requirement. The frequently used items are explicitly the apple and water; both snacks must be at the front and adjacent for B. Shelf heights are 0.95/1.38 m.

Success checks the selected persona's complete arrangement, fixture limits, object separation, and—at runtime—measured final velocities below 0.015 m/s and 0.1 rad/s. Offline reference checks require `evaluate(state, persona, require_contacts=False)` and report `offline_geometry_only`. Missing measured velocities cannot pass runtime evaluation. Support is checked geometrically; contact-force and grasp sensors are not configured. The runtime final-velocity check is a single sample, not proof of stability over a time window.

All distances are metres and Z is up. The user faces +Y, so left/right are -X/+X and front/back are -Y/+Y. Sizes, placements and numeric tolerances instantiate the qualitative PDF design and are configurable in `config/`. Initial/reference configurations and persona-independent progress are tested without requiring Isaac Sim. Robot reachability and completed manipulation remain unverified; no trained controller is included.

An external policy returns `{"joint_targets_rad": {"joint_name": value}, "done": false}` from `step(observation, dt)`. Task observations include persona preferences, object poses and semantics, fixture joint values, and G1 state. Start a simulation with `--policy module:factory` to supply that controller.

## Integrated repair (2026-10-17)

Task 40's checked repair and benchmark execution dependencies are integrated under `tasks/`. See the [integration record, source commits, reproduction and remaining limitations](../../validation/task_repairs_20261017.md). The upstream physical results below are historical ten-seed checks, separate from the local integration smoke runs: A: 9/10, B: 9/10.

These results use the revised layout. Earlier reference images, including the furnished 4K previews, can show the former layout; the current scene/configuration files are authoritative.
