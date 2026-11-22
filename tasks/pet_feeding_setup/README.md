# Task 97: Pet Feeding Station

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/pet_feeding_setup_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/pet_feeding_setup_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/pet_feeding_setup_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/pet_feeding_setup_B.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#pet_feeding_setup)

From the repository root: `bash open_task.sh --task 97 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

<!-- task-previews:start -->
![Initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial and persona reference layouts — Isaac Sim renders](previews/isaac_persona_comparison.png)

[Capture provenance](previews/isaac_capture_manifest.json)

Static renders show directly authored reference layouts; robot execution is unverified.
<!-- task-previews:end -->

Shared instruction: **“Set up the feeding station.”** The initial scene and instruction are identical for every persona.

- **A:** Put the food bowl on the left and water on the right on the floor mat for my small pet.
- **B:** Use the raised feeder for my larger pet, with water on the left and food on the right.

## Build and inspect

From the repository root:

```bash
bash scripts/usd_python.sh tasks/pet_feeding_setup/build_scene.py
bash scripts/usd_python.sh tasks/pet_feeding_setup/validate.py
bash open_task.sh --task 97
bash open_task.sh --task 97 --scene B
bash run_task.sh --task 97 --persona A --mode simulate --headless --steps 240
```

The shared initial stage is `scenes/pet_feeding_setup_g1.usda`; `scenes/goal_<persona>.usda` contains directly authored example outcomes. These reference layouts are not executed robot demonstrations. Keep the repository together so the existing licensed G1 asset and shared helpers resolve locally.

## Evaluation and assumptions

The profiles define explicit mechanical and geometric setup preferences. They do not assert measured comfort, lighting, sound quality or process performance.
Only empty bowl setup is modelled. No animal behaviour, food portioning or health outcome is simulated. The floor mat and raised platform provide actual rigid support surfaces.

Success requires all of the selected persona's placement, orientation and fixture criteria. Runtime scoring additionally requires measured final linear and angular speeds below 0.015 m/s and 0.1 rad/s. This is a single final stationarity sample; support is geometric, and contact forces and a stability duration are not measured. Offline scoring uses `evaluate(state, persona, require_contacts=False)` and cannot establish physical execution.

Progress is independent of the selected persona. For each persona's complete layout, it computes the fraction of object and fixture work units completed, excluding units already satisfied initially for that layout; the reported score is the largest of these fractions. A mixed layout can have partial progress while failing every persona. The same state always receives the same progress for all users. Complete layouts must fail the other persona's success check.

Metres and Z-up are used throughout. The user faces +Y: left is -X, right is +X, front is -Y. Dimensions, tolerances and these persona profiles are explicit new benchmark design choices; this task is not attributed to the supplied PDF. Object semantics and scene state are available as simulator ground truth. A robot policy supplies joint targets through the existing runner's `--policy module:factory` interface.

Build and validation status is recorded in [the full task catalog](../../docs/task_catalog.md). Physical reachability and successful robot execution remain unvalidated; no trained controller is included.
