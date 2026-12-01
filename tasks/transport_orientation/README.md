# Task 67: Object Transport Orientation

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/transport_orientation_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/transport_orientation_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/transport_orientation_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/transport_orientation_B.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#transport_orientation)

From the repository root: `bash open_task.sh --task 67 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

<!-- task-previews:start -->
![Initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial and persona reference layouts — Isaac Sim renders](previews/isaac_persona_comparison.png)

[Capture provenance](previews/isaac_capture_manifest.json)

Static renders show directly authored reference layouts; robot execution is unverified.
<!-- task-previews:end -->

Instruction: “Move this container to the target area.”

User A: Keep the container label facing toward me during most of the transport. User B: Keep the label facing away from me, toward the robot, during most of the transport.

The scene, instruction, initial object pose and required final pose are identical for both users. Blue lines mark the start; green lines mark the target. The user is at -Y, so their left is -X. The G1 robot stands at +Y and faces -Y. All task geometry uses metres and Z up.

Build the USD scene from the repository root:

```bash
bash scripts/usd_python.sh tasks/transport_orientation/build_scene.py
bash scripts/isaac_python.sh tasks/transport_orientation/run_task.py --persona A --mode inspect
bash scripts/isaac_python.sh tasks/transport_orientation/run_task.py --persona B --mode simulate --headless --steps 360 --report /tmp/transport_orientation.json
```

Simulation without `--policy module:factory` records a stationary object and fails. A policy returns named `joint_targets_rad`; the runner records actual object poses after every physics step. A fixed G1 pelvis is used; locomotion is outside this task. Robot assets are referenced from `tasks/shared_desk/assets/vendor`, without another vendor copy.

`--mode reference` directly places the object at the common endpoint. Both goal layers are identical object arrangements and contain no successful trajectory. Static reference layouts and synthetic fixtures establish neither physical manipulation nor contact-report capture.

## Evaluation and evidence

`evaluate(state, persona)` requires `state["container"]` and a complete `state["_trajectory"]` list. Every sample has `time_s`, `position` (XYZ metres), `orientation_wxyz` (unit quaternion), and optional `contacts`. Times strictly increase with gaps no larger than 0.1 seconds; at least ten samples and 0.5 seconds are required. The trace must begin at the shared start, finish at the reported final state, remain upright and over the table, and settle for the final 0.2 seconds. Translational speed is bounded at 1.5 m/s, angular speed at 6 rad/s, and lift at 0.3 m. A goal snapshot, teleport, missing history, NaN measurement, or reversed timestamps fails.

Task 66 checks every line segment against an inflated obstacle footprint, including object width and clearance, and requires the selected side for the complete obstacle crossing. Overflying the obstacle does not count as passing around its side.

Task 67 checks the label normal against the user's direction for at least 85% of both horizontal travel distance and moving time. Stationary frames provide no orientation credit. Rotation before/after translation permits the same initial and final orientation for both users.

Task 68 requires at least 90% of transport distance to use the selected support mode. Carrying requires at least 3 cm table clearance during transport, a peak lift of 5 cm, and measured opposing finger contacts establishing robot support; sliding requires independently measured table contacts and less than 1.2 cm lift throughout. Missing contacts do not establish support.

Task 69 requires carrying above the table and at least 90% of transport distance with two distinct fingers of one hand contacting the selected region, with opposing contact normals and separated contact points. Contact points must belong to the named physical collider. The open cup body and three-bar handle have distinct collider names and `persona:graspRegion` attributes. A declared `grasp_region` or `success` action flag is not evidence.

The runtime subscribes to PhysX contact reports. A contact record has exactly these fields:

```json
{
  "source": "physx_contact_report",
  "object_collider": "/World/Objects/Container/Body",
  "other_collider": "/World/Worktable/Top",
  "point_world": [0.0, -0.3, 0.78],
  "normal_world": [0.0, 0.0, 1.0],
  "normal_force_n": 2.0
}
```

The cup instead uses `Body/Bottom`, `Body/Wall0` through `Body/Wall23`, and `Handle/OuterBar`, `Handle/UpperBar`, `Handle/LowerBar`. Gripper colliders must match the actual G1 thumb/index/middle collision paths listed in `config/task.json`, including the hand parent and mesh child. Geometry, nonnegative force, unit normal, hand/finger identity, and source are checked. A contact schema is an explicit trust boundary: offline JSON can be fabricated and is not proof of robot execution.

If PhysX reports are unavailable, an independent measurement harness may call `task.record_event` with the same contact fields plus `type="contact"`, `source="trusted_external_contact"` and `time_s` equal to the next physics-step time. This is a trusted measurement interface, not a policy action; no success flags are accepted. The report states contact capture availability and preserves the measured trajectory. Missing support/grasp evidence fails the corresponding checks. `require_contacts=False` never bypasses required evidence.

`config/trajectory_fixtures.json` contains explicitly synthetic, hand-authored acceptance traces. Load one with `reference_trajectory(persona)` and add it as `_trajectory` to `reference_state(persona)` only for offline scoring tests. Synthetic contacts use `source="synthetic_fixture"`; mark pose-only synthetic traces with `_synthetic_fixture=True`. These are not policies or demonstrations.

Run the meaningful offline positive, cross-persona, and adversarial checks:

```bash
python3 -m unittest discover -s tests -p test_transfer_tasks.py
```

## Integrated repair (2026-10-17)

Task 67's checked repair and benchmark execution dependencies are integrated under `tasks/`. See the [integration record, source commits, reproduction and remaining limitations](../../validation/task_repairs_20261017.md). The upstream physical results below are historical ten-seed checks, separate from the local integration smoke runs: A: 10/10, B: 10/10.

Imported task-local previews and runtime reports retain their original capture provenance. Furnished backgrounds and 4K images may predate this layout; use the ordinary task scene for reproducing these checks.

## Recorded Astra demonstration: batch 3

[Persona A (56.4s)](https://github.com/HHD000EXE/PersonaRobotBench/blob/e267a05dc680a9b1a89c8f504cf3477d53be2a74/docs/assets/astra_batch3_demos/videos/task67_A_full.mp4)

See the [batch 3 guide](https://github.com/HHD000EXE/PersonaRobotBench/blob/e267a05dc680a9b1a89c8f504cf3477d53be2a74/docs/astra_batch3_demos.md) for controller assumptions, scene adjustments, native scoring and reproducible evidence. These recordings use Astra decisions with calibrated motor skills and a fixed-base G1. Recording coverage is limited to the listed personas and pinned presentation layers; see the guide for the exact source snapshot.
