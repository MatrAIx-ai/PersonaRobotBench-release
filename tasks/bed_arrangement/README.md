# Task 43: Personalized Bed Arrangement

<!-- furnished-preview:start -->
![Historical furnished capture — 4K Isaac Sim render](../../home_backgrounds/previews/4k/bed_arrangement_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/bed_arrangement_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/bed_arrangement_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/bed_arrangement_B.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#bed_arrangement)

From the repository root: `bash open_task.sh --task 43 --home`.
These furnished captures predate the current task geometry. Use the current task previews below.
<!-- furnished-preview:end -->

<!-- task-previews:start -->
![Current initial scene rendered with OpenUSD Storm](previews/usd_initial.png)

[Initial and persona reference layouts — OpenUSD Storm](previews/usd_persona_comparison.png)

[Current scene capture provenance](previews/usd_capture_manifest.json)

Static renders show authored geometry and reference layouts; they do not demonstrate robot task completion.
<!-- task-previews:end -->

Shared instruction: **“Set up my bed.”** The initial scene and instruction are identical for every persona.

- **A:** Use two pillows side by side at the bed head; put the remaining two in the basket.
- **B:** Use all four pillows upright, two per side: a rear pillow at the headboard and one in front of it.

## Build and inspect

From the repository root:

```bash
bash scripts/usd_python.sh tasks/bed_arrangement/build_scene.py
bash scripts/usd_python.sh tasks/bed_arrangement/validate.py
bash scripts/isaac_python.sh tasks/bed_arrangement/run_task.py --persona A --mode inspect
bash scripts/isaac_python.sh tasks/bed_arrangement/run_task.py --persona B --mode simulate --headless --steps 240
```

Open `scenes/bed_arrangement_g1.usda` for the shared initial scene, or `scenes/goal_<persona>.usda` for directly authored example outcomes. Reference layouts are not robot rollouts. Keep the repository together: the scene references the existing G1 assets in `tasks/shared_desk/assets/vendor/` and the shared Python helpers in `scripts/`.

## Evaluation and assumptions

Pillows are rigid padded boxes: A uses pillows 1/2 on the bed and 3/4 in the basket as a deterministic equivalent to choosing any two. B stands each rigid pillow upright on its 0.09 m-wide base, with paired front/rear placement. Deformable fabric and compressive pillow support are not modeled.

Success checks the selected persona's complete arrangement, fixture limits, object separation, and—at runtime—measured final velocities below 0.015 m/s and 0.1 rad/s. Offline reference checks require `evaluate(state, persona, require_contacts=False)` and report `offline_geometry_only`. Missing measured velocities cannot pass runtime evaluation. Support is checked geometrically; contact-force and grasp sensors are not configured. The runtime final-velocity check is a single sample, not proof of stability over a time window.

All distances are metres and Z is up. The user faces +Y, so left/right are -X/+X and front/back are -Y/+Y. Sizes, placements and numeric tolerances instantiate the qualitative PDF design and are configurable in `config/`. Initial/reference configurations and persona-independent progress are tested without requiring Isaac Sim. Robot reachability and completed manipulation remain unverified; no trained controller is included.

An external policy returns `{"joint_targets_rad": {"joint_name": value}, "done": false}` from `step(observation, dt)`. Task observations include persona preferences, object poses and semantics, fixture joint values, and G1 state. Start a simulation with `--policy module:factory` to supply that controller.

## Integrated scene corrections

The basket is raised onto a fully supporting widened bench, clear of all four initial pillows. The initial robot is set back to clear the bench; the two persona-A basket targets follow the raised basket. The benchmark adapter, layout seed, obstacle and camera caches are integrated on main. Fresh package and runtime-interface checks are recorded in [the PR18 integration audit](../../validation/repository_triage_20261017/pr18_integration.json). These checks do not establish a completed robot rollout.
