# Task 42: Personalized Car Key Placement

<!-- furnished-preview:start -->
![Historical furnished capture — 4K Isaac Sim render](../../home_backgrounds/previews/4k/car_key_placement_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/car_key_placement_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/car_key_placement_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/car_key_placement_B.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#car_key_placement)

From the repository root: `bash open_task.sh --task 42 --home`.
These furnished captures predate the current task geometry. Use the current task previews below.
<!-- furnished-preview:end -->

<!-- task-previews:start -->
![Current initial scene rendered with OpenUSD Storm](previews/usd_initial.png)

[Initial and persona reference layouts — OpenUSD Storm](previews/usd_persona_comparison.png)

[Current scene capture provenance](previews/usd_capture_manifest.json)

Static renders show authored geometry and reference layouts; they do not demonstrate robot task completion.
<!-- task-previews:end -->

Shared instruction: **“Put away my keys.”** The initial scene and instruction are identical for every persona.

- **A:** Place my car keys at the center of the entry table.
- **B:** Place my car keys inside the small storage box in the shoe cabinet.

## Build and inspect

From the repository root:

```bash
bash scripts/usd_python.sh tasks/car_key_placement/build_scene.py
bash scripts/usd_python.sh tasks/car_key_placement/validate.py
bash scripts/isaac_python.sh tasks/car_key_placement/run_task.py --persona A --mode inspect
bash scripts/isaac_python.sh tasks/car_key_placement/run_task.py --persona B --mode simulate --headless --steps 240
```

Open `scenes/car_key_placement_g1.usda` for the shared initial scene, or `scenes/goal_<persona>.usda` for directly authored example outcomes. Reference layouts are not robot rollouts. Keep the repository together: the scene references the existing G1 assets in `tasks/shared_desk/assets/vendor/` and the shared Python helpers in `scripts/`.

## Evaluation and assumptions

The cabinet and key box are open for access. The source requires an inside-box location but does not require closing a lid or cabinet door.

Success checks the selected persona's complete arrangement, fixture limits, object separation, and—at runtime—measured final velocities below 0.015 m/s and 0.1 rad/s. Offline reference checks require `evaluate(state, persona, require_contacts=False)` and report `offline_geometry_only`. Missing measured velocities cannot pass runtime evaluation. Support is checked geometrically; contact-force and grasp sensors are not configured. The runtime final-velocity check is a single sample, not proof of stability over a time window.

All distances are metres and Z is up. The user faces +Y, so left/right are -X/+X and front/back are -Y/+Y. Sizes, placements and numeric tolerances instantiate the qualitative PDF design and are configurable in `config/`. Initial/reference configurations and persona-independent progress are tested without requiring Isaac Sim. Robot reachability and completed manipulation remain unverified; no trained controller is included.

An external policy returns `{"joint_targets_rad": {"joint_name": value}, "done": false}` from `step(observation, dt)`. Task observations include persona preferences, object poses and semantics, fixture joint values, and G1 state. Start a simulation with `--policy module:factory` to supply that controller.

## Integrated scene corrections

The open shoe cabinet now extends to the floor and has both side walls and a base. The benchmark adapter, layout seed, obstacle and camera caches are integrated on main. Fresh package and runtime-interface checks are recorded in [the PR18 integration audit](../../validation/repository_triage_20261017/pr18_integration.json). These checks do not establish a completed robot rollout.

## Recorded Astra demonstration: batch 3

[Persona A (108.4s)](https://github.com/HHD000EXE/PersonaRobotBench/blob/e267a05dc680a9b1a89c8f504cf3477d53be2a74/docs/assets/astra_batch3_demos/videos/task42_A_full.mp4)

See the [batch 3 guide](https://github.com/HHD000EXE/PersonaRobotBench/blob/e267a05dc680a9b1a89c8f504cf3477d53be2a74/docs/astra_batch3_demos.md) for controller assumptions, scene adjustments, native scoring and reproducible evidence. These recordings use Astra decisions with calibrated motor skills and a fixed-base G1. Recording coverage is limited to the listed personas and pinned presentation layers; see the guide for the exact source snapshot.
