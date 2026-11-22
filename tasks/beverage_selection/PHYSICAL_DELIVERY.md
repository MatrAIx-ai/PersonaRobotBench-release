# Beverage execution in the furnished reference room

The recorder uses the same furnished initial room and 24 mm overview camera as the README's historical reference image. Furniture participates in physics, the G1's self-collision setting is explicit on its active articulation root, and both personas start from the same settled four-bottle scene. These are fixed-base, privileged-state IK episodes with native three-finger friction grasping, not visual-policy or real-robot results.

The mount is 12 cm left of the historical reference position. Bottle poses, the refrigerator, receiving pad, scoring bounds and vendor robot/bottle geometry are unchanged. The idle arm uses neutral wrist targets and geometry-checked shoulder/elbow candidates, coordinated with the moving waist and active arm. After releasing the bottle, the active arm retreats along its saved incoming joint paths and returns to rest. Orange juice uses a diagonal approach to avoid bringing the active wrist against the torso.

The baseline plans from the settled initial exact state and follows joint targets without online visual recognition or contact-feedback replanning. Measured contacts and object/link poses are used independently for evaluation.

## Current evidence

<!-- verified-results:start -->
All seven newly recorded physical episodes passed archive/source/hash verification, native runtime integrity, motion checks and the measured-link geometry audit. Every initial-state field is exactly equal across all seven episodes.

| Episode | Persona success | Independent progress | Physics steps | Self / environment / idle-side minimum (mm) |
| --- | --- | --- | --- | --- |
| [home_A_baseline_0](records/home_A_baseline_0/report.json) | true | 1.0 | 11596 | 5.70 / 6.03 / 10.33 |
| [home_B_baseline_0](records/home_B_baseline_0/report.json) | true | 1.0 | 11024 | 6.45 / 14.99 / 14.99 |
| [home_A_baseline_1](records/home_A_baseline_1/report.json) | true | 1.0 | 11596 | 5.70 / 6.03 / 10.33 |
| [home_B_baseline_1](records/home_B_baseline_1/report.json) | true | 1.0 | 11024 | 6.45 / 14.99 / 14.99 |
| [home_A_wrong_drink_0](records/home_A_wrong_drink_0/report.json) | false | 1.0 | 11024 | 6.45 / 14.99 / 14.99 |
| [home_A_noop_0](records/home_A_noop_0/report.json) | false | 0.0 | 362 | 9.50 / 33.80 / 33.80 |
| [home_A_drop_0](records/home_A_drop_0/report.json) | false | 0.8 | 4107 | 6.45 / 16.15 / 16.15 |

The wrong-drink delivery succeeds only under the opposite persona; the no-op and intentional-drop controls fail task success as expected. The drop is observed in the measured trace. A/B repetitions are separate physical executions of the same deterministic layout, not a randomized evaluation.

[Aggregate verification](records/furnished_delivery_verification.json) records exact initial-state equality, per-run checks, any exact-input geometry reuse, video review and test counts. [Current runtime report](runtime_report.json) is separate from the [preserved historical report](records/historical_runtime_report_8976924.json).

The A/B H.264 videos are 1920 × 1080 at 20 fps: A has 1,934 encoded frames (96.70 s), B has 1,839 (91.95 s). ffprobe counts match recorded capture counts after excluding the separate final PNG. Actual decoded frames were reviewed at start, grasp/transport, delivery and return-to-rest; this was sampled frame inspection, not uninterrupted playback review.

Offline validation: 9 selection tests, 18 unit tests and 184 USD scene checks passed. Both primary recordings also passed a separate local archive verification after download.

An independent [PhysX furniture query](records/furniture_collision_probe.json) also hit all four tested kitchen/sideboard/wall surfaces. This one-step query checks scene collision participation; it is not a manipulation success episode.
<!-- verified-results:end -->

| Actual initial state | Actual released A bottle and restored posture |
| --- | --- |
| ![Initial](records/home_A_baseline_0/initial.png) | ![A final](records/home_A_baseline_0/final.png) |

| A during native transport | B during native transport |
| --- | --- |
| ![A grasp](records/home_A_baseline_0/peak.png) | ![B grasp](records/home_B_baseline_0/peak.png) |

Main videos contain actual 1920 × 1080 RTX frames at 20 fps. No AI-generated substitutions or interpolated video frames are used. Physics runs at 120 Hz; capture timestamps and checks verify that image capture adds no physics steps. The other physical repetitions and negative controls retain actual initial/final images, peak images when motion is observed, measured traces, commands and native contact records even when video encoding is disabled.

## What is checked

- Original persona success and persona-independent progress, including sustained opposing-finger grasp, lift, transport, release and settling; opposite-persona re-scoring and physical negative controls.
- Consecutive 120 Hz object/joint measurements, native contacts, vendor joint limits, source/asset hashes, fresh frames and actual physics-clock checks.
- Neutral idle-wrist targets, arm/waist target speed at most 0.7 rad/s and return to the initial arm posture after complete deliveries. Acceleration is reported, but no torque, jerk or comfort certification is claimed.
- An independent 10 Hz audit of measured native link poses against all native robot colliders and physical environment colliders. The final pose is also sampled. GJK computes distance bounds; static mesh convex envelopes and circumscribed bounds for non-uniform spheres are conservative.

The geometric audit explicitly excludes shapes on the same rigid body, adjacent collider-bearing links, foot-floor support and the selected-bottle/left-hand grasp. All exclusions and closest pairs are saved. Required sampled distances are 3 mm for the remaining self/environment pairs and 10 mm for the idle-side/environment pairs. Distances refer to the authored collider geometry; PhysX cooking and contact offsets can differ. The solver's actual native contacts are checked separately. The original native-contact failure threshold remains 1e-6 Ns. A positive sampled distance is **not a continuous-time clearance proof**; native contact reports provide the separate 120 Hz check.

Every repetition is a new physical run. If every sampled measured link/object pose, time, phase and selected bottle is exactly equal to an already-audited run, its geometry calculation can be reused with an explicit `reused_from` record and independently verified geometry-input hash. This never replaces the repeated physical execution or its contact checks.

## Reproduce

Run from the repository root with an **Isaac Sim 5.1** Python environment that includes NumPy, SciPy and Pillow. Video requires `ffmpeg`; pass `--no-video` to skip encoding. Select your installation's launcher below and review NVIDIA's license terms before first launch. The default repository installer provides Isaac Sim 6; it does not reproduce this historical 5.1 environment.

```bash
export ISAACSIM51_PYTHON=/absolute/path/to/isaac-sim-5.1/python.sh
"$ISAACSIM51_PYTHON" tasks/beverage_selection/record_episode.py \
  --persona A --scene home --seed 0 --out outputs/beverage_home_A_fresh
```

After the recorder exits, audit the saved trajectory with the same Isaac Sim 5.1 environment. The audit starts Isaac Sim to load collider geometry; it writes `clearance.json` beside the recording. The final verifier runs without Isaac Sim. Its `PYTHONPATH` selects the task package under the current `tasks/` directory.

```bash
"$ISAACSIM51_PYTHON" tasks/beverage_selection/audit_clearance.py outputs/beverage_home_A_fresh
PYTHONPATH=tasks python3 -m beverage_selection.verify_furnished outputs/beverage_home_A_fresh
```

Use persona B for orange juice; negative controls are `--control wrong_drink`, `--control noop` and `--control drop`, all from the same initial scene. Use a fresh output directory each time. `--no-video` skips only encoding. `--scene task` is a separate task-only debugging view.

The seven-run matrix is A/B baseline with seeds 0 and 1, plus A `wrong_drink`, `noop` and `drop` with seed 0. Only the two seed-0 baselines encode MP4; the other five use `--no-video`. Run recording, auditing and verification serially for each fresh directory. Seeds identify deterministic repetitions, not randomized layouts.

Without a GPU, an existing Python environment with NumPy can verify the saved archives and motion metrics. The USD scene validator additionally needs USD:

```bash
PYTHONPATH=tasks python3 -m beverage_selection.verify_furnished tasks/beverage_selection/records/home_A_baseline_0
PYTHONPATH=tasks python3 -m beverage_selection.verify_furnished tasks/beverage_selection/records/home_B_baseline_0
python3 -B tasks/beverage_selection/test_task.py
python3 -B -m unittest discover -s tasks/beverage_selection/tests -v
bash scripts/usd_python.sh tasks/beverage_selection/validate.py
```

## Reference and historical evidence

The 4K furnished reference JPEGs were static Isaac 6.0 captures with zero physics steps. Their persona layouts directly place a selected bottle on the pad; they are not action evidence. Their original pixels and capture manifest remain available under `home_backgrounds/previews/4k/`. The current videos use the furnished **initial** layer, runtime robot posture, the documented mount adjustment and added static furniture colliders.

The original task-only 960 × 720 recordings under `records/A_baseline_0`, `records/B_baseline_0` and related directories remain unchanged. Their original report describes the earlier contact-based validation, with the old awkward idle-arm pose and no furnished manipulation or sampled full-body clearance audit. The [previous delivery document](https://github.com/HHD000EXE/PersonaRobotBench/blob/897692485db44ace931660dfee293cb2df43d9c2/beverage_selection/PHYSICAL_DELIVERY.md) and original source remain pinned in Git history. Use `verify_delivery.py --archived-sources` only to inspect such historical records, not to claim they match the current implementation.

Development failures are retained separately and never relabeled as accepted runs. The [development inventory](records/development_attempts.json) records their original artifact hashes and retained locations on RealHand01. They exposed table interference, idle-thumb/hip contact, unreachable transfers, active-wrist/torso contact and a return-home path that crossed the cabinet edge.

The [retained drop-control failure](records/failed_drop_before_clearance/README.md) records a genuine bottle/ankle impact after release. The corrected control carries the grasped bottle over open floor left of both feet before opening the fingers, still before delivery. Bottle/robot colliders, gravity, contact thresholds and task scoring are unchanged. The complete seven-run suite was recorded again against this corrected frozen source.

Remaining scope limits: fixed pelvis and deterministic layout; exact-state IK rather than learned perception; no dynamic balance, physical hardware, human handover, liquid simulation or randomized robustness study. Isaac 6.0/common-runner execution and unrelated repository tasks are not covered by these standalone Isaac 5.1 recordings.

CI availability: the repository tree used for this delivery contains no `.github` workflows. Remote commit-status API verification was unavailable: the existing GitHub connector returned HTTP 404, and the local GitHub CLI had no login. The simulator and offline results above are recorded checks, not a claim that GitHub CI passed. No credentials were added.
