# Task 91: Personalized Cabinet Closing

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/cabinet_closing_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/cabinet_closing_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/cabinet_closing_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/cabinet_closing_B.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#cabinet_closing)

From the repository root: `bash open_task.sh --task 91 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

<!-- task-previews:start -->
![Initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial and persona reference layouts — Isaac Sim renders](previews/isaac_persona_comparison.png)

[Capture provenance](previews/isaac_capture_manifest.json)

Static renders show directly authored reference layouts; robot execution is unverified.
<!-- task-previews:end -->

Shared instruction: **“Put the cereal away.”** The initial scene and instruction are identical for every user.

- **A:** Stand the cereal box on the cabinet shelf and close the door gently, at no more than 0.5 rad/s over the last 20° of its swing (User A's partner works nights and sleeps on the other side of the wall).
- **B:** Stand the cereal box on the cabinet shelf and close the door briskly, reaching the closed position at 1.0 rad/s or faster (User B wants chores finished quickly and does not mind the noise).

Every user wants **the same final state**; they differ in how the robot gets there. Success therefore needs the trajectory recorded by the Isaac Sim harness, not only the final poses.

## Build and inspect

From the repository root:

```bash
bash scripts/usd_python.sh tasks/cabinet_closing/build_scene.py
bash scripts/usd_python.sh tasks/cabinet_closing/validate.py
bash open_task.sh --task 91
bash open_task.sh --task 91 --scene B
bash run_task.sh --task 91 --persona A --mode simulate --headless --steps 240
```

`closing` is an alias for task 91. The shared initial stage is `scenes/cabinet_closing_g1.usda`; `scenes/goal_<persona>.usda` contains directly authored reference layouts, not executed robot demonstrations. The scenes reference the licensed G1 copy in `../shared_desk/assets/vendor/`; keep the repository together.

## Evaluation and assumptions

The door is hinged on its left edge and starts open at -90 degrees, toward the robot; 0 is closed.

Closing speed is computed from the hinge angle recorded at 30 Hz, using forward differences. User A: at most 0.5 rad/s over the last 20 degrees. User B: at least 1.0 rad/s within the last 10 degrees; an eased motion that slows to a stop does not reach this. The door must end within 3 degrees of closed.

The Isaac Sim harness (`scripts/process_task_isaac.py`, via `run_task.sh ... --mode simulate`) records every object pose, every fixture joint value, the pelvis pose and both palm poses at 30 Hz. `scripts/process_task_logic.py` validates the recording (increasing timestamps with gaps of at most 0.25 s, plausible speeds, a start at the shared initial state, an end at the scored final state) and applies the user's rules in `config/process_criteria.json`. `config/trajectory_fixtures.json` holds one synthetic kinematic trajectory per user for offline checks; these trajectories are not robot demonstrations.

Success requires all of the selected user's criteria:

**Every user, final state**
- `cereal_box` is fully inside `cabinet_interior`
- `cereal_box` local Z axis points along [0, 0, 1] (cos >= 0.95)
- joint `cabinet_door` is between -3 and 0 deg

**Recorded trajectory**
- A: `door_closed_gently`: the door closes at no more than 0.5 rad/s over the last 20 deg
- B: `door_closed_firmly`: the door closes at 1.0 rad/s or faster within the last 10 deg

Runtime scoring also requires measured final linear and angular speeds below 0.015 m/s and 0.1 rad/s. Metres and Z-up are used throughout; the robot starts facing +Y; left=-X and right=+X; cabinet door 0 = closed, negative = open (hinge on the left edge, the door swings toward -Y).

## Validation

- `validate.py`: 100 offline checks pass. They cover USD composition, the G1 (43 joints), physics metadata, reference layouts against every user, the initial scene, and negative cases, plus the recorded-trajectory evaluation on the synthetic fixtures: each user's fixture passes only that user; missing, short, out-of-order, teleporting, wrongly started or mismatched recordings fail.
- Isaac Sim physics (Isaac Sim 6.0.0.1): every user's reference layout keeps passing the final-state checks after 480 physics steps, and the initial scene fails every user. See `runtime_report.json`.
- Physical reachability and successful robot execution remain unvalidated; no trained controller is included.

See `THIRD_PARTY_NOTICES.md` for the G1 asset license and provenance.
