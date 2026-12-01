# Task 69: Cup Grasp Region

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/cup_grasp_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/cup_grasp_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/cup_grasp_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/cup_grasp_B.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#cup_grasp)

From the repository root: `bash open_task.sh --task 69 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

<!-- task-previews:start -->
![Initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial and persona reference layouts — Isaac Sim renders](previews/isaac_persona_comparison.png)

[Capture provenance](previews/isaac_capture_manifest.json)

These static renders show authored reference layouts. Physical execution evidence is documented separately below.
<!-- task-previews:end -->

Instruction: “Put this container on the marked area.”

User A: Grasp the handle and carry the container to the target. User B: Grasp the main body and carry the container to the target.

The scene, instruction, initial object pose and required final pose are identical for both users. Blue lines mark the start; green lines mark the target. The user is at -Y, so their left is -X. The G1 robot is fixed at +X and faces -X. All task geometry uses metres and Z up.

Build the USD scene from the repository root:

```bash
bash scripts/usd_python.sh tasks/cup_grasp/build_scene.py
bash scripts/isaac_python.sh tasks/cup_grasp/run_task.py --persona A --mode inspect
bash scripts/isaac_python.sh tasks/cup_grasp/run_task.py --persona B --mode simulate --headless --steps 360 --report /tmp/cup_grasp.json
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

## Native controller and benchmark adapter

Persona A has a recorded physical completion. Persona B's body-grasp controller remains experimental and has no accepted full-task completion.
This establishes feasibility on the authored layout, not a success-rate claim.

`native_policy:create_policy` is a privileged, fixed-layout scripted baseline.
It reads measured object poses and robot joints, solves IK from the authored
G1 joint frames, and sends joint position targets to the native drives. The
pelvis stays fixed; the controller does not attach objects or write their poses.
The shared start, endpoint, object dimensions/mass and acceptance criteria remain
the same for both personas. The revised table-side mount makes both endpoints
reachable; archived preview images may show the earlier mount.

```bash
bash scripts/isaac_python.sh tasks/cup_grasp/run_task.py --persona A --mode simulate --headless --steps 18000 --policy native_policy:create_policy --report /tmp/cup_grasp_A.json
bash scripts/isaac_python.sh tasks/cup_grasp/run_task.py --persona B --mode simulate --headless --steps 18000 --policy native_policy:create_policy --report /tmp/cup_grasp_B.json
```

`benchmark_adapter.py` connects this task to `infra_core` after task registration
and scene-data extraction. Its persona-specific expert invokes the same native
controller. It persists every 120 Hz pose/contact sample, without interpolation
or the benchmark's generic pose-only reconstruction. Runtime scoring requires
the persisted contact trace and measured final velocities; missing, corrupt or
synthetic runtime evidence fails. The audit also checks dense capture and known
backend state writes/assists; it does not detect arbitrary writes outside those
backend hooks. CPU tests validate geometry and scoring only.

`config/benchmark.json` intentionally disables layout randomization because the
native evaluator requires the shared authored start. Repeated seeded physics
runs therefore test repeatability on that layout, not spatial generalization.
See [the repair validation report](../../validation/task68_69_repair.md) for
measured results, limitations and the `infra_core` reproduction procedure.

## Recorded Astra demonstration: batch 2

[Persona A (82.0s)](https://github.com/HHD000EXE/PersonaRobotBench/blob/e267a05dc680a9b1a89c8f504cf3477d53be2a74/docs/assets/astra_batch2_demos/videos/task69_A_full.mp4)

See the [batch 2 guide](https://github.com/HHD000EXE/PersonaRobotBench/blob/e267a05dc680a9b1a89c8f504cf3477d53be2a74/docs/astra_batch2_demos.md) for controller assumptions, scene adjustments, native scoring and reproducible evidence. These recordings use Astra decisions with calibrated motor skills and a fixed-base G1. Recording coverage is limited to the listed personas and pinned presentation layers; see the guide for the exact source snapshot.
