# Task 19: Personalized Camera Viewpoint

Shared instruction: **“Pick up the camera and frame the product for a photo.”**

A product and a compact camera start on the studio table. The robot picks up the
camera and holds it at the user's preferred viewpoint, with the lens aimed at
the product. Product, lamps, panels and reflector remain fixed. All three users
start from the same scene.

| Persona | Viewpoint | Lens-to-product distance | Downward angle |
|---|---|---|---|
| A | High and far | 0.50–0.65 m | 45–65° |
| B | Low and near | 0.20–0.32 m | 5–25° |
| C | Directly overhead | 0.18–0.30 m | 85–90° |

Angle is measured from horizontal relative to the product center. C also requires
at most 4 cm horizontal offset. The optical axis must point within 10° of the
product center. The camera's child USD camera moves with its physical body.

Success requires native thumb and index/middle contact on the same hand, at least
4 cm pickup clearance sustained for 0.1 s, and a final stable held viewpoint for
0.5 s. Linear and angular speeds must remain below 0.02 m/s and 0.15 rad/s. The
product and studio props must retain their initial poses. Speeds are derived
from consecutive measured camera poses; raw PhysX velocities are also retained
for diagnostics. Contact found/lost events preserve stationary sleeping grips,
while pickup requires positive thumb/finger contact impulses.

```bash
.venv-preview/bin/python tasks/product_photography/build_scene.py
.venv-preview/bin/python -m unittest discover -s tests -p test_camera_photography.py -v
bash open_task.sh --task 19 --home
```

The task viewer accepts `--persona A`, `B` or `C`. `--mode reference` displays a
directly authored goal fixture. `--initial-layout C --home` opens the overhead
reference in the furnished studio.

To record a native episode with an existing Isaac Sim 5.1 installation:

```bash
LD_LIBRARY_PATH=$PWD/.runtime/glu/extracted/usr/lib/x86_64-linux-gnu \
/home/realhand01/robodojo/.venv/bin/python tasks/product_photography/record_episode.py \
  --persona A --out tmp/camera-A
```

Use a fresh output directory. Runs retain source hashes, loaded USD layer hashes,
120 Hz measured traces, contact impulses and lifecycles, final scoring and actual
RTX images, including `camera_view.png` from the held optical camera.
`--no-video` saves initial/final images and traces; the default also saves video.
`--control noop` and `--control wrong_view` exercise failure cases. The baseline
uses exact state, fixed-base IK and native CPU PhysX with GPU RTX rendering.

See [development status](DEVELOPMENT_STATUS.md) for current execution evidence.


The adapter's `score()`, recorder and offline verifier all call
`evaluate_episode(rows, persona)`. The state entry point `evaluate(state, persona)`
requires `state['_trajectory']` and verifies its final pose. Both `success` and
`task_execution_verified` report the same full-trajectory decision.
`require_contacts=False` is an explicit geometry-only fixture check.


## Portable evidence and independent replay

[records/manifest.json](records/manifest.json) indexes the committed evidence:
one successful native run per persona and no-op/wrong-choice controls. Each run
contains its full compressed trace, report, source manifest, invocation and RTX
images. Successful runs include an actual rollout video.

From a repository checkout, use Python 3.10+ without Isaac, USD or a GPU:

```bash
python3 -m scripts.manipulation_evidence verify --task 19
```

Verification checks SHA-256 hashes for every artifact and recorded source,
identical initial object poses and frozen sources across runs, consecutive physics
timestamps, report/trajectory agreement, expected control failures and cross-persona
rejection. It recomputes the decision from each full trace; it does not accept the
stored success flag as proof. Hashes establish file integrity against the manifest;
the recorded native runs provide the execution evidence.

To package a new complete batch into a fresh directory:

```bash
python3 -m scripts.manipulation_evidence package --task 19 --bundle tmp/19-evidence --run A=tmp/19-A --run B=tmp/19-B --run C=tmp/19-C --run noop=tmp/19-noop --run wrong=tmp/19-wrong
```

Record every input run against the same source version. Packaging verifies the
complete batch before publishing the directory. Changed scoring code or assets
invalidate the recorded source hashes and require fresh evidence.
