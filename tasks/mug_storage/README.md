# Task 94: Personalized Mug Storage

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/mug_storage_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/mug_storage_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/mug_storage_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/mug_storage_B.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#mug_storage)

From the repository root: `bash open_task.sh --task 94 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

<!-- task-previews:start -->
![Initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial and persona reference layouts — Isaac Sim renders](previews/isaac_persona_comparison.png)

[Capture provenance](previews/isaac_capture_manifest.json)

Static renders show directly authored reference layouts; robot execution is unverified.
<!-- task-previews:end -->

Shared instruction: **“Put the mugs away.”** The initial scene and instruction are identical for every user.

- **A:** Stand all three mugs upright in one row along the front of the shelf, tallest on the left and shortest on the right, about 8 cm apart, with every handle pointing right (User A has low vision and finds each mug by touch, reaching for a handle in the same place every time).
- **B:** Put all three mugs on the shelf upside down, rim down, in any order (User B lives on a dusty street with the windows open and does not want dust settling inside the mugs).

## Build and inspect

From the repository root:

```bash
bash scripts/usd_python.sh tasks/mug_storage/build_scene.py
bash scripts/usd_python.sh tasks/mug_storage/validate.py
bash open_task.sh --task 94
bash open_task.sh --task 94 --scene B
bash run_task.sh --task 94 --persona A --mode simulate --headless --steps 240
```

`mugs` is an alias for task 94. The shared initial stage is `scenes/mug_storage_g1.usda`; `scenes/goal_<persona>.usda` contains directly authored reference layouts, not executed robot demonstrations. The scenes reference the licensed G1 copy in `../shared_desk/assets/vendor/`; keep the repository together.

## Evaluation and assumptions

The mugs are 13.5, 11.5 and 10 cm tall, and each handle points along the mug's local +X. User A's spacing is checked between bounding boxes (handles included) at 2-10 cm, which covers about 8 cm between mug bodies.

Turning a mug rim-down needs a side grasp or a regrasp; with one grasp from above, the hand would end up under the rim. The reference expert uses the disclosed two-hand turnover handover in front of the counter with receiving-finger closure, then carries the inverted mug to the shelf. Transfers lift above the counter before moving or turning the mug; closed palm-down grasp headings are chosen from the requested goal orientation to reach both the authored mug pose and its shelf goal while keeping the hand in contact with the mug.

Progress is persona-independent: the fraction of the mugs resting on the shelf, either way up.

Success requires all of the selected user's criteria:

**A, final state**
- `tall_mug` rests on `shelf_top`
- `tall_mug` local Z axis points along [0, 0, 1] (cos >= 0.95)
- the centre of `tall_mug` is inside `shelf_front_row`
- `tall_mug` local X axis points along [1, 0] (within 20 deg)
- `medium_mug` rests on `shelf_top`
- `medium_mug` local Z axis points along [0, 0, 1] (cos >= 0.95)
- the centre of `medium_mug` is inside `shelf_front_row`
- `medium_mug` local X axis points along [1, 0] (within 20 deg)
- `short_mug` rests on `shelf_top`
- `short_mug` local Z axis points along [0, 0, 1] (cos >= 0.95)
- the centre of `short_mug` is inside `shelf_front_row`
- `short_mug` local X axis points along [1, 0] (within 20 deg)
- `tall_mug` is left of `medium_mug` with a 0.02-0.1 m gap
- `medium_mug` is left of `short_mug` with a 0.02-0.1 m gap

**B, final state**
- `tall_mug` rests on `shelf_top`
- `tall_mug` local Z axis points down (cos <= -0.95)
- `medium_mug` rests on `shelf_top`
- `medium_mug` local Z axis points down (cos <= -0.95)
- `short_mug` rests on `shelf_top`
- `short_mug` local Z axis points down (cos <= -0.95)

Runtime scoring also requires measured final linear and angular speeds below 0.015 m/s and 0.1 rad/s. Metres and Z-up are used throughout; the robot starts facing +Y; left=-X and right=+X; counter on the left, open shelf stand (top 1.00 m) on the right; a mug's handle points along its local +X.

## Validation

- `validate.py`: 99 offline checks pass. They cover USD composition, the G1 (43 joints), physics metadata, reference layouts against every user, the initial scene, and negative cases.
- Isaac Sim physics (Isaac Sim 6.0.0.1): every user's reference layout keeps passing the final-state checks after 480 physics steps, and the initial scene fails every user. See `runtime_report.json`.
- Physical reachability and successful robot execution remain unvalidated; no trained controller is included.

See `THIRD_PARTY_NOTICES.md` for the G1 asset license and provenance.

The counter keeps its full support surface at 0.90 m and has a 36 cm front overhang (`Counter/Body` starts at y = 0.10 m) so a folded hand can pass below the front edge during counter-to-shelf transfers. All three mugs preserve their authored starting headings (90°, −60°, and 200°) with layout yaw jitter enabled. Tall and medium upright mugs use `approach="from_robot"` and lift 10 cm before backing off the shelf. The short upright mug descends vertically, lifts its fingers 15 cm clear of the rim, then releases the wrist orientation while backing 25 cm toward the robot before folding; and the task's `place` adapter enables placed-object collision clearance for all model and expert calls.
