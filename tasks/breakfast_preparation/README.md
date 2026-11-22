# Task 17: Personalized Breakfast Selection

Shared instruction: **“Get me something for breakfast.”**

A kitchen table holds a muffin, a thick chocolate-chip cookie (75 mm diameter,
45 mm high) and a slice of toast.
A serving plate sits in front of the robot. Both users start with identical food,
plate, robot and kitchen layouts.

| Persona | Preference | Goal |
|---|---|---|
| A | Soft, sweet muffin | Place the muffin on the plate and release it |
| B | Chocolate-chip cookie | Place the cookie on the plate and release it |

The toast is a distractor. Unselected foods stay at their starting poses.
Food geometry is procedural, with rigid collision shapes and gravity enabled.
The serving plate has a solid base and a shallow rim. The existing furnished
kitchen and G1 three-finger hands are included through the common scene layers.

## Acceptance

The selected food's full footprint must lie inside the plate with an 8 mm margin.
Its bottom must be within 4 mm of the plate surface. Foods must remain upright,
separate and supported. Unselected food stays within 25 mm and 15 degrees of its
starting pose. Runtime success also requires all food to remain free of reported
robot contact and below 0.015 m/s and 0.1 rad/s for at least 0.25 seconds.

The adapter reads PhysX contact reports and rigid-body velocities on every physics
step. The adapter's `score()`, recording report and offline verifier all use
`evaluate_episode(rows, persona)`. It requires a consecutive measured trajectory
from the shared initial scene. `evaluate(state, persona)` takes that history in
`state['_trajectory']` and checks that its last pose matches the supplied state.
The explicit `require_contacts=False` option checks geometric fixtures only.
Settling duration is reconstructed from the trajectory, checking both native
velocities and pose-derived speeds, persistent contact status and contact impulses.

`metrics.progress` is shared across personas: 0 for the starting arrangement,
0.5 for lifting any food at least 4 cm, and 1 for placing any food fully on the
plate. `success` additionally checks the requested user's choice and all acceptance
conditions. A wrong choice can therefore have progress 1 and success false.

## Build, test and open

From the repository root:

```bash
.venv-preview/bin/python tasks/breakfast_preparation/build_scene.py
.venv-preview/bin/python -m unittest discover -s tests -p test_breakfast_selection.py -v
bash open_task.sh --task 17 --home
```

Initial and A/B furnished layers remain under `home_backgrounds/`.
The A/B goal scenes are authored reference layouts for inspection.

For an existing Isaac Sim 5.1 installation:

```bash
LD_LIBRARY_PATH=$PWD/.runtime/glu/extracted/usr/lib/x86_64-linux-gnu \
/home/realhand01/robodojo/.venv/bin/python scripts/run_persona_isaac51.py \
  --task breakfast --persona A --layout initial --steps 240 \
  --report tmp/breakfast-initial.json --capture tmp/breakfast-initial.png
```

Use `--layout A` or `--layout B` to test a reference arrangement. Such a run
checks the physical scene and scorer, not an executed pick-and-place policy.
The task-local `run_task.py` supports the same joint-target policy interface on
Isaac Sim 6.0, including `--home` for the furnished kitchen.

## Native execution record

The exact-state baseline drives the G1 left hand through physical grasp, transport,
release and settling. A selects muffin; B selects the thick cookie. Each run starts
from the same furnished scene. It records measured poses, velocities, native
contact impulses, joint state and source hashes including loaded robot USD layers.
The baseline is intended for scene validation and does not certify collision-free
motion or a vision-based policy.

```bash
LD_LIBRARY_PATH=$PWD/.runtime/glu/extracted/usr/lib/x86_64-linux-gnu \
/home/realhand01/robodojo/.venv/bin/python tasks/breakfast_preparation/record_episode.py \
  --persona B --out tmp/breakfast-B
```

Use a fresh output directory for each run. The default records a 10 fps RTX video,
initial/peak/final images and a compressed per-step trace. `--no-video` keeps the
initial/final images and complete trace. `--control noop` and `--control wrong_food`
provide negative controls. Native PhysX uses CPU physics with RTX GPU rendering.

Both `success` and `task_execution_verified` require over 10 cm of horizontal
transport within a continuous airborne same-hand thumb/finger contact window
lasting at least 0.1 s, with over 4 cm lift. Final persona selection, support,
release and settling must also pass. Both fields report the same decision.

## Validation

See [development status](DEVELOPMENT_STATUS.md) for current validation coverage.


## Portable evidence and independent replay

[records/manifest.json](records/manifest.json) indexes the committed evidence:
one successful native run per persona and no-op/wrong-choice controls. Each run
contains its full compressed trace, report, source manifest, invocation and RTX
images. Successful runs include an actual rollout video.

From a repository checkout, use Python 3.10+ without Isaac, USD or a GPU:

```bash
python3 -m scripts.manipulation_evidence verify --task 17
```

Verification checks SHA-256 hashes for every artifact and recorded source,
identical initial object poses and frozen sources across runs, consecutive physics
timestamps, report/trajectory agreement, expected control failures and cross-persona
rejection. It recomputes the decision from each full trace; it does not accept the
stored success flag as proof. Hashes establish file integrity against the manifest;
the recorded native runs provide the execution evidence.

To package a new complete batch into a fresh directory:

```bash
python3 -m scripts.manipulation_evidence package --task 17 --bundle tmp/17-evidence --run A=tmp/17-A --run B=tmp/17-B --run noop=tmp/17-noop --run wrong=tmp/17-wrong
```

Record every input run against the same source version. Packaging verifies the
complete batch before publishing the directory. Changed scoring code or assets
invalidate the recorded source hashes and require fresh evidence.
