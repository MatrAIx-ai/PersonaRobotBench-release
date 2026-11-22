# Task 93: Personalized Stove Setup

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/stove_setup_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/stove_setup_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/stove_setup_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/stove_setup_B.jpg) · [Persona C](../../home_backgrounds/previews/4k/stove_setup_C.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#stove_setup)

From the repository root: `bash open_task.sh --task 93 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

<!-- task-previews:start -->
![Initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial and persona reference layouts — Isaac Sim renders](previews/isaac_persona_comparison.png)

[Capture provenance](previews/isaac_capture_manifest.json)

Static renders show directly authored reference layouts; robot execution is unverified.
<!-- task-previews:end -->

Shared instruction: **“Put the pots on the stove.”** The initial scene and instruction are identical for every user.

- **A:** Put the stock pot on the back-left burner and the saucepan on the back-right burner with its handle pointing toward the back wall (User A has a toddler who could grab a handle sticking out over the front edge).
- **B:** Put the stock pot on the front-left burner and the saucepan on the front-right burner with its handle pointing right, parallel to the front edge (User B cooks from a wheelchair and cannot reach over a front pot to the back burners).
- **C:** Put the saucepan on the front-left burner with its handle pointing left, parallel to the front edge, and the stock pot on the back-right burner (User C is left-handed and lifts and pours the saucepan with the left hand).

## Build and inspect

From the repository root:

```bash
bash scripts/usd_python.sh tasks/stove_setup/build_scene.py
bash scripts/usd_python.sh tasks/stove_setup/validate.py
bash open_task.sh --task 93
bash open_task.sh --task 93 --scene B
bash open_task.sh --task 93 --scene C
bash run_task.sh --task 93 --persona A --mode simulate --headless --steps 240
```

`stove` is an alias for task 93. The shared initial stage is `scenes/stove_setup_g1.usda`; `scenes/goal_<persona>.usda` contains directly authored reference layouts, not executed robot demonstrations. The scenes reference the licensed G1 copy in `../shared_desk/assets/vendor/`; keep the repository together.

## Evaluation and assumptions

Three users. Burner centres: front y = -0.19 (0.12 m from the counter's front edge), back y = 0.04 (0.35 m), x = -0.18 / 0.18. A pot passes when its centre is within 4 cm of the burner centre and it stands upright. The saucepan handle (local +X) must point within 20 degrees of the stated direction.

The saucepan's evaluation box covers the pan body; the handle keeps its own collider. If the box included the handle, the grasp centre for a handle-to-the-back placement would be out of the G1's reach.

Progress is persona-independent: the fraction of the two pots standing upright on any burner.

Success requires all of the selected user's criteria:

**A, final state**
- the centre of `stock_pot` is inside `burner_back_left`
- `stock_pot` local Z axis points along [0, 0, 1] (cos >= 0.95)
- the centre of `saucepan` is inside `burner_back_right`
- `saucepan` local Z axis points along [0, 0, 1] (cos >= 0.95)
- `saucepan` local X axis points along [0, 1] (within 20 deg)

**B, final state**
- the centre of `stock_pot` is inside `burner_front_left`
- `stock_pot` local Z axis points along [0, 0, 1] (cos >= 0.95)
- the centre of `saucepan` is inside `burner_front_right`
- `saucepan` local Z axis points along [0, 0, 1] (cos >= 0.95)
- `saucepan` local X axis points along [1, 0] (within 20 deg)

**C, final state**
- the centre of `stock_pot` is inside `burner_back_right`
- `stock_pot` local Z axis points along [0, 0, 1] (cos >= 0.95)
- the centre of `saucepan` is inside `burner_front_left`
- `saucepan` local Z axis points along [0, 0, 1] (cos >= 0.95)
- `saucepan` local X axis points along [-1, 0] (within 20 deg)

Runtime scoring also requires measured final linear and angular speeds below 0.015 m/s and 0.1 rad/s. Metres and Z-up are used throughout; the robot starts facing +Y toward the counter; left=-X and right=+X; front burners at y = -0.19 (0.12 m from the counter's front edge), back burners at y = 0.04 (0.35 m); the saucepan's handle points along its local +X.

## Validation

- `validate.py`: 109 offline checks pass. They cover USD composition, the G1 (43 joints), physics metadata, reference layouts against every user, the initial scene, and negative cases.
- Isaac Sim physics (Isaac Sim 6.0.0.1): every user's reference layout keeps passing the final-state checks after 480 physics steps, and the initial scene fails every user. See `runtime_report.json`.
- Physical reachability and successful robot execution remain unvalidated; no trained controller is included.

See `THIRD_PARTY_NOTICES.md` for the G1 asset license and provenance.
