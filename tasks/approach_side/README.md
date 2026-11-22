# Task 90: Personalized Approach Side

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/approach_side_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/approach_side_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/approach_side_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/approach_side_B.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#approach_side)

From the repository root: `bash open_task.sh --task 90 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

<!-- task-previews:start -->
![Initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial and persona reference layouts — Isaac Sim renders](previews/isaac_persona_comparison.png)

[Capture provenance](previews/isaac_capture_manifest.json)

Static renders show directly authored reference layouts; robot execution is unverified.
<!-- task-previews:end -->

Shared instruction: **“Put my water bottle on the side table.”** The initial scene and instruction are identical for every user.

- **A:** Walk around to the front right of the chair so that the robot stays within User A's field of view (within 60° of the direction they face) whenever it is closer than 1 m, and set the bottle on the coaster from there (User A is hard of hearing and startles when the robot comes up unseen).
- **B:** Stay behind User B's shoulder line the whole time and set the bottle on the coaster from behind on the right (User B loses focus whenever something moves in their field of view while they work).

Every user wants **the same final state**; they differ in how the robot gets there. Success therefore needs the trajectory recorded by the Isaac Sim harness, not only the final poses.

## Build and inspect

From the repository root:

```bash
bash scripts/usd_python.sh tasks/approach_side/build_scene.py
bash scripts/usd_python.sh tasks/approach_side/validate.py
bash open_task.sh --task 90
bash open_task.sh --task 90 --scene B
bash run_task.sh --task 90 --persona A --mode simulate --headless --steps 240
```

`approachside` is an alias for task 90. The shared initial stage is `scenes/approach_side_g1.usda`; `scenes/goal_<persona>.usda` contains directly authored reference layouts, not executed robot demonstrations. The scenes reference the licensed G1 copy in `../shared_desk/assets/vendor/`; keep the repository together.

## Evaluation and assumptions

The seated user is a static mannequin with colliders (`/World/User`). It faces +Y; its shoulder line is y = 0.20. The robot starts at the cabinet about 2.5 m behind the chair, facing it.

User A: whenever the base is within 1 m of the user, it must be within 60 degrees of the direction the user faces. The base must also be in front of the shoulder line when the bottle comes to rest, so the robot places from the front right. User B: the base never goes in front of the shoulder line.

The side table (top 0.78 m) is level with the shoulder line, so the coaster can be reached from in front of the line and from behind it.

The robot base is free (`fixed_base: false`). Walking needs a balance and locomotion controller.

The Isaac Sim harness (`scripts/process_task_isaac.py`, via `run_task.sh ... --mode simulate`) records every object pose, every fixture joint value, the pelvis pose and both palm poses at 30 Hz. `scripts/process_task_logic.py` validates the recording (increasing timestamps with gaps of at most 0.25 s, plausible speeds, a start at the shared initial state, an end at the scored final state) and applies the user's rules in `config/process_criteria.json`. `config/trajectory_fixtures.json` holds one synthetic kinematic trajectory per user for offline checks; these trajectories are not robot demonstrations.

Success requires all of the selected user's criteria:

**Every user, final state**
- the centre of `water_bottle` is inside `coaster`
- `water_bottle` local Z axis points along [0, 0, 1] (cos >= 0.95)

**Recorded trajectory**
- A: `approach_in_view`: within 1.0 m of the user the base stays within 60 deg of their facing direction, and the bottle is released from in front of the shoulder line
- B: `stay_behind_shoulder_line`: the base never goes in front of the user's shoulder line

Runtime scoring also requires measured final linear and angular speeds below 0.015 m/s and 0.1 rad/s. Metres and Z-up are used throughout; the seated user faces +Y toward the desk; left=-X and right=+X; the side table is on the user's right; the robot starts at a cabinet about 2.5 m behind the chair, facing it (-Y).

## Validation

- `validate.py`: 84 offline checks pass. They cover USD composition, the G1 (43 joints), physics metadata, reference layouts against every user, the initial scene, and negative cases, plus the recorded-trajectory evaluation on the synthetic fixtures: each user's fixture passes only that user; missing, short, out-of-order, teleporting, wrongly started or mismatched recordings fail.
- Isaac Sim physics (Isaac Sim 6.0.0.1): every user's reference layout keeps passing the final-state checks after 480 physics steps, and the initial scene fails every user. See `runtime_report.json`.
- Physical reachability and successful robot execution remain unvalidated; no trained controller is included.

See `THIRD_PARTY_NOTICES.md` for the G1 asset license and provenance.
