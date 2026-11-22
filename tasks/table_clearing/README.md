# Task 88: Personalized Table Clearing Order

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/table_clearing_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/table_clearing_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/table_clearing_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/table_clearing_B.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#table_clearing)

From the repository root: `bash open_task.sh --task 88 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

<!-- task-previews:start -->
![Initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial and persona reference layouts — Isaac Sim renders](previews/isaac_persona_comparison.png)

[Capture provenance](previews/isaac_capture_manifest.json)

Static renders show directly authored reference layouts; robot execution is unverified.
<!-- task-previews:end -->

Shared instruction: **“Clear the table.”** The initial scene and instruction are identical for every user.

- **A:** Move the steak knife and the glass to the dish tray first, then the plate and the fork (User A has a toddler who grabs anything near the table edge, so sharp and breakable things go first).
- **B:** Move the plate with the leftovers to the dish tray first, then the knife, the glass and the fork in any order (User B's dog jumps up for food as soon as people leave the table).

Every user wants **the same final state**; they differ in how the robot gets there. Success therefore needs the trajectory recorded by the Isaac Sim harness, not only the final poses.

## Build and inspect

From the repository root:

```bash
bash scripts/usd_python.sh tasks/table_clearing/build_scene.py
bash scripts/usd_python.sh tasks/table_clearing/validate.py
bash open_task.sh --task 88
bash open_task.sh --task 88 --scene B
bash run_task.sh --task 88 --persona A --mode simulate --headless --steps 240
```

`clearing` is an alias for task 88. The shared initial stage is `scenes/table_clearing_g1.usda`; `scenes/goal_<persona>.usda` contains directly authored reference layouts, not executed robot demonstrations. The scenes reference the licensed G1 copy in `../shared_desk/assets/vendor/`; keep the repository together.

## Evaluation and assumptions

The plate and its leftovers are one rigid body. The dish tray is fixed to the counter.

An item's placement time is when it comes to rest within 1 cm of its final position. User A's knife and glass must both come to rest before the plate and the fork; User B's plate must come to rest before every other item.

The Isaac Sim harness (`scripts/process_task_isaac.py`, via `run_task.sh ... --mode simulate`) records every object pose, every fixture joint value, the pelvis pose and both palm poses at 30 Hz. `scripts/process_task_logic.py` validates the recording (increasing timestamps with gaps of at most 0.25 s, plausible speeds, a start at the shared initial state, an end at the scored final state) and applies the user's rules in `config/process_criteria.json`. `config/trajectory_fixtures.json` holds one synthetic kinematic trajectory per user for offline checks; these trajectories are not robot demonstrations.

Success requires all of the selected user's criteria:

**Every user, final state**
- `plate` is fully inside `dish_tray`
- `plate` local Z axis points along [0, 0, 1] (cos >= 0.95)
- `steak_knife` is fully inside `dish_tray`
- `steak_knife` local Z axis points along [0, 0, 1] (cos >= 0.9)
- `glass` is fully inside `dish_tray`
- `glass` local Z axis points along [0, 0, 1] (cos >= 0.95)
- `fork` is fully inside `dish_tray`
- `fork` local Z axis points along [0, 0, 1] (cos >= 0.9)

**Recorded trajectory**
- A: `clearing_order`: comes to rest in the order {steak_knife, glass} then {plate, fork}
- B: `clearing_order`: comes to rest in the order {plate} then {steak_knife, glass, fork}

Runtime scoring also requires measured final linear and angular speeds below 0.015 m/s and 0.1 rad/s. Metres and Z-up are used throughout; the robot starts facing +Y; left=-X and right=+X; dining table on the left, kitchen counter with the dish tray on the right.

## Validation

- `validate.py`: 120 offline checks pass. They cover USD composition, the G1 (43 joints), physics metadata, reference layouts against every user, the initial scene, and negative cases, plus the recorded-trajectory evaluation on the synthetic fixtures: each user's fixture passes only that user; missing, short, out-of-order, teleporting, wrongly started or mismatched recordings fail.
- Isaac Sim physics (Isaac Sim 6.0.0.1): every user's reference layout keeps passing the final-state checks after 480 physics steps, and the initial scene fails every user. See `runtime_report.json`.
- Physical reachability and successful robot execution remain unvalidated; no trained controller is included.

See `THIRD_PARTY_NOTICES.md` for the G1 asset license and provenance.
