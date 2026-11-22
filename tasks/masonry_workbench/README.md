# Task 82: Personalized Masonry Workbench Setup

<!-- task-previews:start -->
![Initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial and persona reference layouts — Isaac Sim renders](previews/isaac_persona_comparison.png)

[Capture provenance](previews/isaac_capture_manifest.json)

Static renders show directly authored reference layouts; robot execution is unverified.
<!-- task-previews:end -->

Shared instruction: **“Set up my workbench.”** The initial scene and instruction are identical for every persona.

The scene is a simple interior construction site where wall tiling is already
under way. Part of the wall is tiled; bare substrate and combed adhesive remain
visible beside a worker posed placing the next tile. A compact **1.20 × 0.60 m**
plywood trestle bench (top height **0.76 m**) holds two loose ceramic tiles, a
flat trowel and an open mortar box. Spare tiles, cartons and a mortar bucket sit
along the wall. There is no overhead canopy.

The worker is static background geometry, shared across personas. Wall tiling
and human motion are not scored or simulated as activities: this task still
evaluates the robot's personalized preparation of the four bench objects.
Worker-relative directions use the documented +Y-facing convention, rather
than screen-left or screen-right.

- **A:** Place both tiles flat on the left, the trowel on the right, and the material box at the back.
- **B:** Place both tiles flat on the right, the trowel on the left, and the material box at the front.

The 2026-10-05 worksite revision was rendered on `dual-5080` using Isaac Sim 6
and physical GPU 1 (RTX 5080). All six Overview/TopDown captures were reviewed.
The 43 offline checks passed; initial, A and B layouts each ran for 240 physics
steps (2 seconds). All four objects settled on the bench, A/B references passed
their matching persona checks, and the initial layout remained incomplete.
These runs start from authored arrangements and use no manipulation policy.
See the [validation record](validation/worksite_review.json),
[original capture manifest](validation/isaac_capture_raw.json),
[A overhead view](previews/isaac_topdown_A.png),
[B overhead view](previews/isaac_topdown_B.png), and
[remote run instructions](REMOTE_RUN.md).

The original capture manifest is preserved byte-for-byte, including historical
local output paths. The published capture manifest maps all six images to their
tracked copies in `previews/` and records their hashes; those copies and the
physics reports are available in a fresh clone.

## Build and inspect

From the repository root:

```bash
bash scripts/usd_python.sh tasks/masonry_workbench/build_scene.py
bash scripts/usd_python.sh tasks/masonry_workbench/validate.py
bash scripts/isaac_python.sh tasks/masonry_workbench/run_task.py --persona A --mode inspect
bash scripts/isaac_python.sh tasks/masonry_workbench/run_task.py --persona B --mode simulate --headless --steps 240
```

Open `scenes/masonry_workbench_g1.usda` for the shared initial scene, or `scenes/goal_<persona>.usda` for directly authored example outcomes. Reference layouts are not robot rollouts. Keep the repository together: the scene references the existing G1 assets in `tasks/shared_desk/assets/vendor/` and the shared Python helpers in `scripts/`.

## Evaluation and assumptions

Directional regions are defined from the worker facing +Y. Progress counts each of the four objects once when settled in a valid region for either worker's layout, regardless of active persona.

Success checks the selected persona's complete arrangement, fixture limits, object separation, and—at runtime—measured final velocities below 0.015 m/s and 0.1 rad/s. Offline reference checks require `evaluate(state, persona, require_contacts=False)` and report `offline_geometry_only`. Missing measured velocities cannot pass runtime evaluation. Support is checked geometrically; contact-force and grasp sensors are not configured. The runtime final-velocity check is a single sample, not proof of stability over a time window.

All distances are metres and Z is up. The user faces +Y, so left/right are -X/+X and front/back are -Y/+Y. Sizes, placements and numeric tolerances instantiate the qualitative PDF design and are configurable in `config/`. Initial/reference configurations and persona-independent progress are tested without requiring Isaac Sim. Robot reachability and completed manipulation remain unverified; no trained controller is included.

An external policy returns `{"joint_targets_rad": {"joint_name": value}, "done": false}` from `step(observation, dt)`. Task observations include persona preferences, object poses and semantics, fixture joint values, and G1 state. Start a simulation with `--policy module:factory` to supply that controller.
