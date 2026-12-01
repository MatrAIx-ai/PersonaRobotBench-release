# Task 18: Personalized Beverage Selection

Shared instruction: **“Get me a bottle of something to drink from the fridge.”**

Both personas use the same initial scene, four sealed bottles, fixed-base Unitree G1 with native three-finger hands, robot posture and receiving pad. Persona A selects sugar-free sparkling water; persona B selects orange juice. Still water and cola are distractors. The refrigerator is an open-front display; there is no door-opening subtask. The pad is a delivery proxy, not a physical transfer into a human hand.

## GPT-6 Astra A/B demo (Isaac Sim 6)

Each recorded episode uses **three real `gpt-6-astra` calls** to select a bottle and receiving pad from robot-camera images, then check completion. A local RGB-D and inverse-kinematics skill executes the native finger grasp, lift, carry, release and return to rest. **Both personas pass the unchanged native evaluator and fail under the opposite preference; the independent evidence audit passes all 57 checks.** These are two demonstrations on the same fixed layout.

[45-second accelerated overview](https://github.com/HHD000EXE/PersonaRobotBench/blob/e267a05dc680a9b1a89c8f504cf3477d53be2a74/docs/assets/astra_beverage/task18_astra_beverage_ab_45s.mp4) · [Full A/B video: 3:09.73, 1080p at 15 fps](https://github.com/HHD000EXE/PersonaRobotBench/blob/e267a05dc680a9b1a89c8f504cf3477d53be2a74/docs/assets/astra_beverage/task18_astra_beverage_ab_full.mp4) · [Workflow and reproduction](https://github.com/HHD000EXE/PersonaRobotBench/blob/e267a05dc680a9b1a89c8f504cf3477d53be2a74/docs/astra_beverage_demo.md) · [57/57 validation report](../../validation/astra_beverage_demo.json)

## Recorded furnished execution

![Actual settled initial frame used for physical execution](records/home_A_baseline_0/initial.png)

[Persona A video](records/home_A_baseline_0/rollout.mp4) · [Persona B video](records/home_B_baseline_0/rollout.mp4) · [Evidence and limitations](PHYSICAL_DELIVERY.md).

These recordings load `home_backgrounds/beverage_selection_home_initial.usda`, including the kitchen furniture and its authored 24 mm overview camera. The recorder adds static collision geometry to the furnished objects, explicitly enables G1 self-collision and starts from the same four-bottle layout for A and B. The robot mount is **12 cm to the left** of the old reference preview's mount so the unused arm has room beside the receiving table. The refrigerator, bottles, receiving pad and scoring bounds are unchanged.

## Native physical execution

`native_policy.py` is a privileged-state numerical IK baseline. It issues only named G1 joint-position drive targets. It raises the hand to a preparation waypoint, approaches from above, closes the native thumb/index/middle fingers, lifts the bottle, lowers it onto the pad and releases it. It then returns along the saved incoming joint paths to a resting posture. Orange juice uses a diagonal hand orientation to keep the active wrist away from the torso. The unused arm uses modest shoulder/elbow candidates checked against native geometry at each IK knot, with neutral wrist targets; it no longer holds the old fixed twisted pose. No grasp attachment, replacement robot/bottle collision proxy, gravity override, object teleport or reference-goal injection is used during an episode.

`record_episode.py` records actual 120 Hz object poses, velocities, robot joints, native PhysX contacts and issued targets, plus measured full-body link poses at 10 Hz and at the end. RTX images/video are captured at 20 Hz, with physics-clock and fresh-render checks. Policy observations contain measured proprioception, exact object state/semantics, persona and the latest camera frame with its physics-step timestamp. The baseline uses exact state, not visual recognition. A recorded seed identifies a deterministic fixed-layout run; it does not imply scene randomization or generalization.

Runtime gains match the contributed `guided_tile_assistance` task. Vendor joint/effort limits and native robot/bottle collision geometry remain intact. Furnished meshes are static triangle colliders; the visual floor finish uses the original physical floor, and the distant garden image is not a physical wall. `config/physical_execution.json` documents the gains, idle-arm reset pose and hand posture. Reset is outside the evaluated trajectory; the same settled initial snapshot must be used for A and B.

## Run and verify

Use an existing NVIDIA Isaac Sim Python environment with NumPy, SciPy, Pillow and an existing `ffmpeg` executable. No new software or robot driver is installed by this task. The recorded environment is Isaac Sim 5.1 on RealHand01's RTX 5090.

From the repository root:

```bash
/path/to/isaac/python tasks/beverage_selection/record_episode.py --persona A --seed 0 --out outputs/beverage_A
/path/to/isaac/python tasks/beverage_selection/record_episode.py --persona B --seed 0 --out outputs/beverage_B
/path/to/isaac/python tasks/beverage_selection/audit_clearance.py outputs/beverage_A
/path/to/isaac/python tasks/beverage_selection/audit_clearance.py outputs/beverage_B
python -m beverage_selection.verify_furnished outputs/beverage_A
python -m beverage_selection.verify_furnished outputs/beverage_B
```

The default is the furnished initial scene, 1920 × 1080 output and 20 fps. `--scene task` selects the task-only debugging scene; it is not the furnished evidence path. Every output directory must be fresh. `--no-video` disables video encoding but keeps RGB images and state/contact records. Negative controls use exactly the same reset and physics:

```bash
/path/to/isaac/python tasks/beverage_selection/record_episode.py --persona A --control wrong_drink --out outputs/beverage_wrong_drink
/path/to/isaac/python tasks/beverage_selection/record_episode.py --persona A --control noop --out outputs/beverage_noop
/path/to/isaac/python tasks/beverage_selection/record_episode.py --persona A --control drop --out outputs/beverage_drop
```

The wrong-drink control physically executes the opposite beverage selection. The drop control moves the lifted bottle over open floor to the left of both feet, then opens the fingers before delivery. Neither control writes bottle poses. The [earlier drop failure](records/failed_drop_before_clearance/README.md), where the bottle bounced into the ankles, is retained separately. Re-scoring an archived A/B trajectory against the opposite persona is also mandatory.

The existing team launcher remains available for inspection/reference and common-runner policies:

```bash
bash open_task.sh --task beverage
bash open_task.sh --task 18 --scene A
bash run_task.sh --task beverage --persona A --mode simulate --policy native_policy:create_policy --steps 15000 --report outputs/beverage_common_A.json
```

The standalone recorder above is the validated Isaac 5.1 evidence path. Common-runner/Isaac 6.0 execution is a separate compatibility path; do not infer a 6.0 validation from a 5.1 recording. `--home` selects the original furnished layer for inspection. The standalone recorder additionally enables its static colliders and uses the runtime reset/controller; opening a static layer alone is not execution evidence.

External policies retain `create_policy(task)` and `step(observation, dt)` returning `joint_targets_rad` and optional `done`. No `infra_core` interface is assumed. The task adapter uses the existing optional `before_step`/`record_step` hooks; without a measured trace, runtime success fails closed. `plan_task.py` and `config/reference_goals.json` are planning/debug examples, never physical success evidence.

## Success and independent progress

Runtime persona success requires all of the following:

- A complete consecutive 120 Hz trace starting at the common initial layout; finite normalized poses and measured velocities, without unexplained pose discontinuities.
- Native opposing thumb and index/middle contact on the same hand for at least 50 ms, followed by a lift of at least 6 cm while opposing contacts remain measured.
- At least 12 cm of horizontal transport after lifting, with measured hand contact. Unsupported grasp-contact gaps longer than 100 ms fail physical delivery.
- Exactly one bottle delivered fully inside the receiving pad, upright (local vertical dot world vertical at least 0.97), within 1 cm of the support plane, with no robot contact for the final 0.5 seconds. Linear speed must stay below 0.015 m/s and angular speed below 0.1 rad/s throughout that final interval.
- The delivered drink matches the persona. Other bottles remain upright, supported in the refrigerator and untouched throughout the trace; bottles are separate at the end. A dropped bottle (center below 0.89 m) cannot recover task success by later reaching the pad.
- No unintended robot/furniture or self-contact reported above the contact observer threshold (1e-6 Ns). Foot-floor support is allowed. Contact audits, clock checks and vendor-limit checks must also pass for the report's `verified_success` to be true.

The delivery review additionally requires the measured 10 Hz geometry audit and motion-quality checks in `verify_furnished.py`. Adjacent collider-bearing links, same-body shapes, foot-floor support and the intended left-hand/selected-bottle grasp are explicit geometric exceptions. Geometry audit limits are 3 mm for the remaining self/environment pairs and 10 mm for the idle-side/environment pairs. These distances use authored collider geometry (PhysX cooking/contact offsets can differ) and complement 120 Hz native contact reporting; they do **not** prove continuous clearance, ergonomic comfort or hardware safety.

Progress is the best achieved sequence for any bottle: contact, sustained grasp, lift, transport, complete physical delivery, worth 0.2 each. It is independent of persona: a valid wrong-drink delivery has progress 1.0 and persona success false; no action has progress 0. Historical geometric diagnostics remain under `geometric_diagnostic` and cannot establish runtime success.

The bottle bounding boxes and pad limits retain the original geometric scorer's conservative thresholds. This task models sealed rigid bottles; liquid dynamics, refrigeration, walking/balance, human handover and learned visual-policy robustness are outside scope.

## Evidence and tests

See [physical delivery evidence](PHYSICAL_DELIVERY.md) for episode outcomes, exact commands, video, integrity checks and limitations. Each archive contains `report.json`, `trace.json.gz`, `contact_events.json.gz`, `global_contacts.json.gz`, `commands.json.gz` and images. The primary A/B runs additionally contain actual camera videos. Source/asset and artifact SHA-256 hashes are retained. `verify_delivery.py` independently reconstructs contact membership, re-scores both personas and checks hashes without a simulator.

Lightweight tests (use an existing Python environment with NumPy; the USD validator also needs USD):

```bash
PYTHONDONTWRITEBYTECODE=1 python3 tasks/beverage_selection/test_task.py
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tasks/beverage_selection/tests -v
python tasks/beverage_selection/validate.py
```

The synthetic unit fixtures are labeled test data and are never used as simulator evidence. The existing scene validator checks composition, 43 G1 joints, masses, native colliders, bottle dimensions, pad geometry, textures and vendor provenance. Build geometry only when changing assets or layouts with `python tasks/beverage_selection/build_scene.py`; the checked-in scene already includes the mount adjustment, and the existing assets do not need downloading again.

The task-local kinematics, motion and contact helpers were reused from `guided_tile_assistance` on main `7433c1a`; their native USD/PhysX conventions are preserved. The numerical hand closure also matches the documented G1 conventions on `infra_core`, but its assisted-grasp implementation is not used here.

## Historical reference previews (static layouts)

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/beverage_selection_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/beverage_selection_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/beverage_selection_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/beverage_selection_B.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#beverage_selection)

From the repository root: `bash open_task.sh --task 18 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

The furnished images above were published in `a44ec1d` from static Isaac 6.0 captures with **zero physics steps**. They are layout illustrations, not frames from the physical episodes. Their camera is wider than the old task-only video camera (24 mm versus 35 mm), their furniture supplies different lighting/reflections, and their robot pose is authored rather than the recorder's settled reset. The new physical videos use this furnished room and overview camera, with the explicitly documented 12 cm mount adjustment, runtime posture and added furniture collisions. The historical image pixels and capture provenance are preserved. Earlier 240-step elbow smoke evidence remains in `validation/isaac51/beverage-glu.json` and the repository history; it must not be confused with the full task episodes.


## Additional Astra demo suite

The [eight-task demo suite](https://github.com/HHD000EXE/PersonaRobotBench/blob/e267a05dc680a9b1a89c8f504cf3477d53be2a74/docs/astra_task_demos.md) adds AB recordings for this package. [Videos, reports and saved evidence](https://github.com/HHD000EXE/PersonaRobotBench/blob/e267a05dc680a9b1a89c8f504cf3477d53be2a74/docs/assets/astra_task_demos/beverage_selection/README.md) document the selected executions and their controller assumptions. These use an explicitly selected presentation/repair layer and a fixed-base G1; the generic task scene and evaluator are unchanged.
