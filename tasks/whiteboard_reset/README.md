# Task 14: Personalized Whiteboard Reset

<!-- task-previews:start -->
![Native meeting-room context — static Isaac Sim RTX initial capture](previews/context_initial.png)

[Shared initial scene and authored persona references — Isaac Sim RTX](previews/context_persona_comparison.jpg)

[Capture provenance](previews/context_capture_manifest.json) · [Comparison assembly](previews/context_comparison_manifest.json) · [Room context and checks](../../docs/background_contexts.md)

The room is composed into this task's native scene. These are paused reference captures, not robot execution or task-completion evidence.
<!-- task-previews:end -->

## Open the scenes

Use Isaac Sim 6.0 from the repository root:

```bash
bash open_task.sh --task whiteboard_reset
bash open_task.sh --task 14 --scene A
bash run_task.sh --task whiteboard_reset --mode inspect --persona A
bash run_task.sh --task whiteboard_reset --mode reference --persona B
```

`scenes/whiteboard_reset_g1.usda` contains the common initial environment and G1;
`scenes/whiteboard_reset.usda` contains the environment. `goal_<persona>.usda`
files show authored, paused reference arrangements with G1, never execution evidence.
Use `/World/Cameras/Overview` or `/World/Cameras/TopDown`. Every configured persona
is available, including D. The meeting-room context is included in these native
scenes automatically. There is no separate furnished-home wrapper for this task,
so `--home` remains inapplicable to the package runner.

## Physics and external policy

```bash
bash run_task.sh --task whiteboard_reset --mode simulate --persona A --policy whiteboard_reset.smoke_policy:create_policy --headless --steps 240
bash run_task.sh --task whiteboard_reset --mode simulate --persona A --policy my_controller:create_policy --steps 2400 --report /tmp/whiteboard_reset_result.json --capture /tmp/whiteboard_reset_rgb
bash scripts/usd_python.sh tasks/whiteboard_reset/plan_task.py --persona A
```

You may also run `tasks/whiteboard_reset/run_task.py` with the Python interpreter bundled
with Isaac Sim. `--help` and argument parsing work without Isaac. Headless runs
require a positive step count. The policy factory receives the task and returns an
object with `step(observation, dt)`. Its only action fields are
`{"joint_targets_rad": {"left_elbow_joint": 0.9}, "done": False}`.
Unknown joints, nonfinite targets and extra action fields are rejected. A policy
must use only this joint-action interface to affect the world. Python controller
plugins run in the simulator process; this is not a security sandbox for hostile code.

G1 uses 43 joints, including the three-finger hands, and a fixed pelvis. Physics is
stepped at 120 Hz. `done=True` stops policy calls while physics and recording continue
through the remaining budget, allowing the evaluator's 300 ms release dwell.
`smoke_policy.py` only moves an elbow by 0.1 rad; it does not solve the task.
`plan_task.py` produces preference-conditioned **plan-only** actions requiring an
external grasp/motion controller. The benchmark layer integrated on `main` supplies the scripted
skill track described below; no balance controller is provided.

`isaac_task.PersonalizedTask` exposes `reset`, `observations`, `apply_joint_targets`,
`begin_step`, `record_step`, and `score`. The runner captures the actual common reset
at time zero, then reads poses and contact reports after every physics step. Contact
impulses divided by the timestep supply forces with a normal oriented toward the
measured body. Contacts are cleared before each step so lost contact cannot count
as retained support. Observations expose measured object poses, robot joints, the
persona and current mark opacity where relevant; they do not expose synthetic traces.
The existing `task_logic.evaluate` is the sole runtime source of success and progress.
Reports, when requested on an Isaac host, include the full measured trajectory.

## Scene and shared instruction

A horizontal whiteboard work surface has four labeled 3×3 mark grids (action items, diagram, schedule, brainstorming) and a separate fixed nine-cell header row. Each task grid spans 40 × 50 mm between its outer cell centers (20 mm X spacing, 25 mm Y spacing). Header cells are spaced 40 mm apart. The eraser begins in a separate holder. Contact-driven opacity measurements replace interpretation of arbitrary handwriting.

> Prepare the board for the next meeting.

## Users

- **A — User A:** Preserve action items.
- **B — User B:** Preserve the diagram.
- **C — User C:** Preserve the schedule.
- **D — User D:** Preserve brainstorming notes.

Profiles are authored examples, not collected human data. Preferences are to be inferred from prior demonstrations and feedback; no persona changes the reset or instruction.

## Task design

Proposed by Chang as task 135 of proposals 131–135, written in the format of tasks 121–130 of the
[shared task document](https://docs.google.com/document/d/1o58HLEGXWj2OrmSx03LAaLiFs_YGH7WCxopEFW_JPgE/edit?usp=sharing).
The current public ID is 14. Its historical physics check used development ID 135 and preserved layout stream 135.

| Task | Task Name | Instruction | Personalization |
|---|---|---|---|
| Task 14 | Personalized Whiteboard Reset | “Prepare the board for the next meeting.” | Preserve action items, the diagram, the schedule, or brainstorming notes while erasing the other categories |

Goal: same scene + same instruction + different user persona → different information preserved during
physical board cleaning. Related tasks include 38 workstation cleanup and 122 privacy shielding. This task adds selective physical erasure with continuous preservation of
visible content. Region labels identify categories, so evaluation does not interpret arbitrary
handwriting. A valid wrong-preference trajectory may earn full common progress while failing the
requested persona.

## Success criteria and progress

Each nonretained region must reach opacity ≤0.05 at every mark cell through spatially matching eraser/board contact. Every protected cell and header cell must remain at opacity ≥0.98 at every sample. The eraser must return supported and settled in its holder after a valid erase. Preservation uses the complete history: later redrawing cannot undo a violation.

For each arrangement, count its three erased regions plus a supported eraser return after a valid erase; take the maximum divided by four. An arrangement whose retained content or header was damaged is capped at 3/4, so full progress requires continuous preservation. The requested retained category is checked separately.

## Fixed geometry and tolerances

All positions use metres in a Z-up frame. `config/task.json` fixes object sizes, the holder center, supports, mark geometry, and common reset. `config/reference_goals.json` contains preview layouts for every persona. The holder tolerance is 25 mm; complete region containment is represented by the fixed object-specific center tolerance and authored footprint. These are benchmark choices, not human comfort thresholds.

| Criterion | Value |
|---|---|
| `reset_tolerance_m` | `0.001` |
| `max_sample_gap_s` | `0.05` |
| `settle_s` | `0.3` |
| `settled_speed_m_s` | `0.01` |
| `alignment_deg` | `10` |
| `deformation_m` | `0.002` |
| `damage_force_n` | `30` |
| `erase_opacity_max` | `0.05` |
| `preserve_opacity_min` | `0.98` |
| `eraser_radius_m` | `0.027` |
| `board_contact_force_n` | `0.2` |
| `board_z_m` | `0.82` |

A supporting contact must exceed 0.01 N and its measured unit normal must have Z component ≥0.8; robot contacts above 0.01 N prevent a released-placement unit. Settling also requires consecutive orientation quaternion dot magnitude ≥0.999. All numeric dimensions used for the scene are in the task config or documented here.

## Evaluation and assumptions

Opacity is trusted recorder evidence from mark primitives or a calibrated image/state pipeline, not a field the policy may write. The native recorder removes marks only from measured PhysX contacts. The offline evaluator verifies contact attribution but does not itself run rendering or image recognition.

The common history schema is a list of samples: `time_s`, `objects[name]` with `position`, `orientation_wxyz`, and measured `dimensions_m`, plus `contacts` containing `body`, `other`, `point`, `force_n`, and `normal`. Samples additionally contain per-cell `opacity`. Contact `other` identifies a support, `board`, or a `robot...` body. Missing/malformed evidence, nonfinite numbers, nonmonotonic/sparse times and a different reset fail closed. The trusted recorder must retain all measurements from reset through release; finite sampling does not prove what happened between samples.

`task_logic.evaluate(trace, persona)` computes binary success and `metrics.progress`. It consumes no goal, damage or erased-region labels. `evaluate_state` intentionally fails without history. On `infra_core`, the benchmark adapter serializes the full trace into an episode uint8 JSON array, restores only persisted evidence, and excludes synthetic histories from runtime scoring. Observation construction strips private evidence. Benchmark seeds translate the eraser reset by up to 15 mm in XY within its holder, identically for every user. The board, marks and holder remain fixed; validation compares the measured reset to the expected seeded pose using the unchanged 1 mm tolerance.

`task_logic.reference_state` and USD goal layers are layout-only. `_support/fixtures.py` builds explicitly marked **synthetic evaluator fixtures**, following tasks 109–111; they are never robot demonstrations. Fixtures may jump between kinematic samples and do not claim feasible transitions. Every completed fixture is scored against every persona, including wrong-preference controls. Tests also cover no action, fractional progress and task-specific integrity failures.

## Build and validate

From the repository root with USD Python configured:

```bash
bash scripts/usd_python.sh tasks/whiteboard_reset/build_scene.py
bash scripts/usd_python.sh tasks/whiteboard_reset/validate.py
bash scripts/usd_python.sh -m unittest tests.test_task_directory_layout
```

The package includes `task_logic.py`, config files, scene builder, shared initial USD, per-persona goal USD, validator and offline report. Measurement, fixture, persistence and scene helpers live in `whiteboard_reset/_support/` and are private to this package. It is registered as task 14 in `scripts/task_registry.py`. The `_g1.usda` layer composes the existing G1 asset cache with three-finger hands and a fixed pelvis. `config/robot.json` records its mount and joint home patterns. `config/runtime.json` is empty: no measurement is derived from a physical parent.

## Simulator modeling

The four mark regions form an accessible row on a horizontal desktop board. The holder is centered on the front edge at (0, −0.42, 0.82) m, reducing the return carry from the far-right region; final return speed is 0.12 m/s. The eraser is 30 × 30 × 20 mm, so corner contacts fit inside the unchanged 27 mm measurement radius. The native skill moves across each selected region and checks measured erasure after contact, then returns the eraser. Replay restores the recorded opacity at or before each frame. Category labels remain visible and are not erasable content.


Each category and the fixed header have nine explicit mark cells. Marks have display opacity and no collider; they do not block eraser/board contact. The recorder irreversibly removes a cell only when the measured eraser/board contact reaches the configured force and distance thresholds, then updates visible USD opacity. Header and preserved-category damage remains in the full trace. Policies cannot submit erased-region flags or opacity actions. This is a discrete contact-driven erasure model, not ink or cloth simulation.

## Physics check

The historical physics check used the [`infra_core`](https://github.com/HHD000EXE/PersonaRobotBench/tree/infra_core)
pipeline. The benchmark adapter and contact-driven `wipe_region` skill are now integrated on `main`.
The package keeps the checked mechanics and random stream; the G1 asset reference follows the `tasks/` directory layout.

This task was developed and physics-checked as candidate task 135 of a five-task batch (131–135).
It was renumbered to 131 as the only candidate to pass. Renumbering does not change behavior: seeded
resets keep the same random stream, so each seed reproduces the checked layout.

Final check (Astra, 2026-10-08): **A/B/C/D each 10/10**, seeds 100–109, clean physics source
`1f95a41` (then task 135). Per-episode results and provenance are in
[`validation/task131_whiteboard_reset/`](../../validation/task131_whiteboard_reset/README.md).
All four users meet the 8/10 assisted physics-pass threshold, with no failed native, process or
fidelity checks. The no-physics sweep passed 3/3 per user. A head/overview review of each user's
seed-100 episode confirms:
- different preserved grids;
- contact-driven erasure;
- an eraser settled in its holder.

The other 36 episodes have not been individually reviewed visually.

The scripted expert uses the benchmark's assisted base and grasp, with joint-target motion and
measured erasure feedback, and no balance controller. This is a rigid eraser on a horizontal board,
not unassisted force-controlled wiping. Only PhysX eraser/board contacts can change mark opacity.
All task bodies stay awake so support contact is sampled at every physics step. Synthetic reference
histories are never runtime evidence or demonstrations. Authored users are not real-human preference
validation.

## Share

Keep the repository together: `scenes/whiteboard_reset_g1.usda` references the existing G1 cache in
`tasks/shared_desk/assets/vendor`. For a standalone export, copy that cache, including `LICENSE.unitree` and
`provenance.json`, and retain `THIRD_PARTY_NOTICES.md`. No assets were downloaded for this task.
