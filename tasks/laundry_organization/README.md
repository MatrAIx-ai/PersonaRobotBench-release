# Task 8: Personalized Laundry Organization

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/laundry_organization_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/laundry_organization_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/laundry_organization_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/laundry_organization_B.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#laundry_organization)

From the repository root: `bash open_task.sh --task 8 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

![Initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial and both persona outcomes — Isaac Sim renders](previews/isaac_persona_comparison.png)

The shared instruction is exactly **“Put away my clothes.”**. Both users start from the same USD, object poses, robot home, and instruction. Only the persona supplied to the task adapter changes.

- **User A:** Fold shirts into the drawer; place pants on the lower shelf.
- **User B:** Put shirts on hangers in the closet; fold pants into the drawer.

## Open the scenes

Use **Isaac Sim 6.0**. Keep this entire package folder together. Choose **File → Open**:

- `scenes/laundry_organization_g1.usda`: common initial environment and G1.
- `scenes/laundry_organization.usda`: environment without G1.
- `scenes/goal_A.usda` and `scenes/goal_B.usda`: directly authored example outcomes; these are not successful robot executions.

Select `/World/Cameras/Overview` in the viewport; `/World/Cameras/TopDown` is also available. Example goals start paused.

From this repository root, use:

```bash
./open_task.sh --task laundry
./open_task.sh --task laundry --scene A
./open_task.sh --task laundry --scene B
```

## Physics and external policy

Using an Isaac Sim binary installation:

```bash
./python.sh /path/to/PersonaRobotBench/tasks/laundry_organization/run_task.py --persona A --mode inspect
./python.sh /path/to/PersonaRobotBench/tasks/laundry_organization/run_task.py --persona B --mode reference
./python.sh /path/to/PersonaRobotBench/tasks/laundry_organization/run_task.py --persona A --mode simulate --policy my_controller:create_policy --steps 2400 --report /tmp/task_result.json
```

For a pip installation, run the same script with Python from your Isaac Sim environment. Put the controller module in this package folder or install it into that environment. The factory receives `task` and returns an object with `step(observation, dt)`:

```python
def create_policy(task):
    return MyController(task)

class MyController:
    def __init__(self, task):
        self.task = task

    def step(self, observation, dt):
        return {"joint_targets_rad": {}, "done": False}
```

Replace the empty target dictionary with named joint-position targets in radians. Position drives perform the motion as PhysX steps at 120 Hz. The robot has 43 revolute joints, including seven joints in each three-finger hand. Invalid joint names and nonfinite targets are rejected. `done=True` stops new policy calls while physics continues for the remaining step budget so objects can settle.

No trained manipulation, grasp, folding, IK, or balance controller is included. Target reachability and successful grasp execution have not been established. The pelvis is fixed by default; `--free-base` removes the anchor and requires your own balance/walking control.

Observations include the instruction, persona, object semantics, exact simulator object poses, and robot joint names/positions/velocities. Laundry also includes measured fold angles and hanger contact. These are simulator state observations. Robot IMU, LiDAR, tactile, and RGB/depth policy streams are not configured. `--capture /tmp/task_rgb` saves an overview RGB screenshot.

The task exposes `observations()`, `reset(persona)`, `apply_joint_targets(targets)`, and `score()`. Scores use actual object states and require low velocities of all movable bodies. Reference goal coordinates are not passed to the policy.

## Modeling and success criteria

This first version uses the requested **simplified physical garments**: one shirt and one pair of pants made from rigid collision panels with passive revolute hinges. It is not deformable fabric simulation and does not model draping, wrinkles, or fabric self-collision.

The shirt has two folding panels and an open collar; the pants have one leg-folding panel. Garment hinges have passive friction and no motor drives. A robot policy must move them through contact/grasp forces. There is no policy action that automatically teleports or folds clothing.

Drawer storage requires the garment to lie horizontally, fit within the drawer, and have each folding hinge within 30° of fully folded. For User A, pants on the lower shelf may be folded or unfolded. The example uses folded pants, but folding pants is not an A requirement. For User B, the shirt must be vertical and unfolded in the hanging region, physically contact the hanger, and settle. A hovering shirt fails. Contact is measured from PhysX reports; the offline goal preview validates geometry only.

The drawer is already open and fixed in this version. Opening/closing the drawer is not an action requirement. Hanger contact plus low velocity is a simplified support criterion; complete released-grasp verification and realistic garment mechanics would need further modeling.

## Validation and previews

`validation_report.json` records USD composition, units, masses, colliders, G1 joints, correct/wrong persona layouts, invalid outcomes, relative-reference portability, and vendor hashes. `runtime_report.json`, when included, records a short PhysX rollout and a small elbow motion executed through an external policy. This smoke policy does not solve the task.

`previews/isaac_initial.png`, `isaac_goal_A.png`, and `isaac_goal_B.png` are actual Isaac Sim RTX RGB captures. `isaac_persona_comparison.png` arranges those unchanged screenshot pixels with labels. `isaac_capture_manifest.json` records the capture source, settings, and image hashes. The older `scene_g1.png` and `persona_comparison.png` remain CAD previews.

To rebuild, use ordinary Python with `requirements-preview.txt`, then run `build_scene.py`, `validate.py`, and `render_preview.py`. `plan_task.py --persona A` produces a preference-conditioned example plan that still requires a real controller.

`--initial-layout A` or `B` is a debug fixture for checking a reference arrangement under physics. It directly loads an example outcome and does not demonstrate robot manipulation. `runtime_goal_A_report.json` and `runtime_goal_B_report.json`, if present, records that fixture check.

## Share

Share the entire ZIP/folder, including `assets/vendor`, `config`, and the scene layers. A single `.usda` does not contain the referenced robot assets. Retain `THIRD_PARTY_NOTICES.md`, the vendor license, and the provenance manifest.

## Verified on this system

90 offline checks passed. Isaac Sim 6.0 loaded the scene, ran 240 PhysX steps, and executed a named elbow target supplied by `smoke_policy.py`. This is an integration check; the smoke policy does not manipulate the task objects.

Both directly placed laundry reference arrangements passed their runtime success checks after 960 physics steps, including folded drawer storage and physical hanger contact. These fixtures verify stable outcomes, not robot folding or hanging execution.
