# Shared Desk Configuration — Isaac Sim 6.0 / Unitree G1

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/shared_desk_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/shared_desk_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/shared_desk_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/shared_desk_B.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#shared_desk)

From the repository root: `bash open_task.sh --task 1 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

![Initial scene rendered in Isaac Sim](previews/isaac_initial.png)

[Initial and both persona outcomes — Isaac Sim renders](previews/isaac_persona_comparison.png)

This package provides a directly loadable desk environment with a Unitree G1 and **three-finger hands on both arms**, a common initial state, two persona configurations, a preference-conditioned high-level planner, and success evaluation. NVIDIA's G1 `ThreeFinger` hand variants are selected explicitly. The cached model has 43 revolute joints: 29 body joints and 14 hand joints.

**Scope:** this is an environment and task package. It does not include a trained G1 policy, inverse kinematics planner, or validated dexterous grasp controller. The reference layouts show valid outcomes; they do not represent successful robot execution. An external controller can use the supplied task adapter to execute and score the task.

## Open the scene directly

Keep the entire `shared_desk` directory together. In Isaac Sim 6.0 use **File → Open**:

| File | Purpose |
|---|---|
| `scenes/shared_desk_g1.usda` | Shared initial scene with actual G1, ThreeFinger hands, and fixed pelvis |
| `scenes/shared_desk.usda` | Self-contained environment without the robot |
| `scenes/goal_A.usda` | Example valid final layout for User A, with G1 |
| `scenes/goal_B.usda` | Example valid final layout for User B, with G1 |

Select `/World/Cameras/Overview` from the viewport camera menu to see the overview. `/World/Cameras/TopDown` provides a seated-user-oriented overhead view.

The initial stage contains no active persona or goal markers. The robot receives the current persona through the Python task adapter. Opening a USD loads the geometry and physics; use the runner below to load persona information and controller hooks.

## Launch the task

Run these commands **from your Isaac Sim installation**, using its Python launcher. No preview dependencies are needed for this.

Linux:

```bash
./python.sh /path/to/PersonaRobotBench/tasks/shared_desk/run_task.py --persona A --mode inspect
./python.sh /path/to/PersonaRobotBench/tasks/shared_desk/run_task.py --persona B --mode inspect
```

Windows:

```powershell
.\python.bat C:\tasks\shared_desk\run_task.py --persona A --mode inspect
```

Both commands open the same initial desk and robot. Only the task's `current_user` and `persona` observations differ. `inspect` runs 1,800 app updates and then closes; increase `--steps` to keep the window open longer.

To view an example completed arrangement:

```bash
./python.sh /path/to/PersonaRobotBench/tasks/shared_desk/run_task.py --persona A --mode reference
./python.sh /path/to/PersonaRobotBench/tasks/shared_desk/run_task.py --persona B --mode reference
```

`reference` directly places the objects at example goals and keeps physics paused. It is a layout preview, not a manipulation demonstration.

To start physics and run a loading smoke check:

```bash
./python.sh /path/to/PersonaRobotBench/tasks/shared_desk/run_task.py --persona A --mode simulate --steps 240 --report /tmp/desk_score.json
```

Without a policy the robot holds home targets and the task should remain unsuccessful. This mode checks your actual Isaac Sim installation's asset and physics loading.

## Run your robot policy

The runner uses the Isaac Sim **6.0 Core Experimental API**, `SimulationManager`, and `RenderingManager` rather than the deprecated `World` API. Supply a Python factory that returns your controller:

```bash
./python.sh /path/to/PersonaRobotBench/tasks/shared_desk/run_task.py --persona A --mode simulate \
  --policy your_controller:create_policy --steps 2400 --report /tmp/result_A.json
```

Put `your_controller` on the Python module search path. The minimal interface is:

```python
def create_policy(task):
    return MyG1Controller(task.robot)

class MyG1Controller:
    def __init__(self, robot):
        self.robot = robot

    def step(self, observation, dt):
        # Use observation['instruction'], observation['persona'],
        # observation['objects'], and observation['robot'].
        # Run your motion/grasp planner, then send named joint targets in radians.
        return {'joint_targets_rad': {}, 'done': False}
```

The stub above holds the current pose; it is not a working manipulation policy. Joint names are discovered from the loaded articulation, and unknown names are rejected. The task evaluates actual object poses and velocities, not commanded goals. A policy's `done=True` stops new policy actions while physics continues for the remaining step budget, allowing the objects to settle before scoring. Evaluation also checks that object velocities are small.

`isaac_task.SharedDeskTask` exposes `observations()`, `reset(persona)`, `apply_joint_targets(targets)`, and `score()`. Reference goal coordinates are kept out of its observations.

Generate the preference-conditioned high-level plan with ordinary Python:

```bash
python3 /path/to/PersonaRobotBench/tasks/shared_desk/plan_task.py --persona A
python3 /path/to/PersonaRobotBench/tasks/shared_desk/plan_task.py --persona B
```

This produces different pick/place targets using preference rules. It clears the mug first, then places the notebook and mouse. A controller must still solve reachability, collision avoidance, arm selection, and grasps.

## Robot setup

The G1 is placed at the front of the desk, facing `+Y`, with its pelvis fixed to the world. This isolates desk manipulation from balance control. Both arms, wrists, fingers, waist, and leg joints remain articulated. Full `PhysX` collision geometry is selected; cameras/backpack payloads are disabled. The vendor asset and drive tuning are preserved; the loader adds home targets and a base anchor.

The fixed-base placement has **not been tested for reachability of every target**. Back-corner placements may require torso motion, a closer stance, or locomotion. Use `--free-base` when your controller provides balance and walking; this omits the pelvis anchor. You can edit the common robot mount in `config/task.json`, then rebuild, but keep it identical across personas.

For a different integrated G1 hand/gripper USD:

```bash
./python.sh /path/to/PersonaRobotBench/tasks/shared_desk/run_task.py --robot-usd /path/to/g1_custom.usd --base-link pelvis
```

The loader reports discovered hand joints and fails clearly if the robot/base is missing. It does not auto-assemble a new hand on the wrists. The included NVIDIA model already supplies the preferred three-finger hands, so a gripper fallback is unnecessary.

## Task definition and success

The shared instruction is exactly **“Set up my desk for work.”**

| Persona | Mouse | Notebook | Coffee mug |
|---|---|---|---|
| A | Left of keyboard | Right of keyboard | At least 18 cm edge clearance from keyboard, mouse, and monitor footprint |
| B | Right of keyboard | Left of keyboard | Upper-right region and within 22 cm of the desk's upper-right corner |

Coordinates are meters with Z up. A seated user faces `+Y`: **left = −X, right = +X, upper = +Y**. The desk is 1.20 × 0.80 m with a 0.74 m surface. Dimensions and poses are in `config/task.json`.

Success checks require:

- Whole mouse/notebook footprints on the required side, with a 2 cm gap from the keyboard and Y centers within 6 cm of its center.
- Movable objects upright, resting within 2 cm of the desk surface, and fully within the tabletop.
- No overlapping object footprints; the mug handle is included.
- Keyboard and monitor remain at their original poses.
- Persona-specific mug placement; the runner additionally requires low object velocities.

Footprints are conservative world axis-aligned bounding boxes. This provides robust checks but can reject some valid rotated placements. Coffee is visual geometry, not a liquid simulation. Mouse physics uses a hidden box collision proxy. Notebook geometry is a single rigid body. The mug uses compound wall/bottom/handle colliders with an open interior. Grasp-hint frames are suggestions, not validated grasp poses or attachment constraints.

Both persona episodes reset all object poses, velocities, and robot joint home positions identically. Reference goals are example answers, not exact target requirements. A valid alternative layout may pass. For a strict paired benchmark, reload the initial stage between episodes to clear any controller or solver history, then use the same seed and controller settings.

## Previews and capture

- `previews/isaac_initial.png`, `isaac_goal_A.png`, and `isaac_goal_B.png`: actual Isaac Sim RTX captures.
- `previews/isaac_persona_comparison.png`: those screenshots with labels; capture settings and hashes are recorded in `isaac_capture_manifest.json`.
- `previews/scene_g1.png`: CAD render of the delivered USD geometry, including the actual G1 meshes. Preview mesh simplification does not change the USD files.
- `previews/persona_comparison.png` / `.svg`: initial layout and both correct examples in the seated user's coordinate frame.

The primary previews are Isaac Sim renders. The older CAD previews remain available. Capture another on your Isaac Sim machine:

```bash
./python.sh /path/to/PersonaRobotBench/tasks/shared_desk/run_task.py --headless --steps 60 \
  --persona A --mode inspect --capture /tmp/shared_desk_rtx
```

`--capture` uses Replicator's RGB writer. Add `--mode reference --persona B` to capture User B's example outcome.

## Rebuild and validate

The generated USD scenes are already included. To edit geometry/configs and regenerate them with ordinary Python:

```bash
python3 -m venv /tmp/desk_preview_env
/tmp/desk_preview_env/bin/pip install -r /path/to/PersonaRobotBench/tasks/shared_desk/requirements-preview.txt
/tmp/desk_preview_env/bin/python /path/to/PersonaRobotBench/tasks/shared_desk/build_scene.py \
  --robot-asset ../../assets/vendor/Isaac/Robots/Unitree/G1/g1.usd
/tmp/desk_preview_env/bin/python /path/to/PersonaRobotBench/tasks/shared_desk/validate.py
/tmp/desk_preview_env/bin/python /path/to/PersonaRobotBench/tasks/shared_desk/render_preview.py
```

Offline validation checks USD composition, units, rigid bodies, the G1's joints and hand variants, identical initial observations, correct/incorrect persona outcomes, alternative valid layouts, and invalid/moved/lifted/tilted objects. Results are in `validation_report.json`. Offline validation does not establish reachability or successful dexterous grasps. See the repository root `validation/` reports for Isaac Sim launch checks.

The `assets/vendor` tree contains unmodified public NVIDIA robot USD files and an SHA-256 provenance manifest. It caches the selected robot/hand physics and geometry; optional Inspire/sensor/backpack variants are not bundled. To fetch those too, run `fetch_robot.py --all-variants` with USD Python and network access. See `THIRD_PARTY_NOTICES.md`.

## Primary references

- [NVIDIA humanoid robot assets](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/assets/usd_assets_robots_humanoid.html)
- [Isaac Sim 6.0 Core API migration](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/migration_guides/isaac_sim_6_0/core_api_to_core_experimental.html)
- [Isaac Sim 6.0 Core Experimental prims](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/py/source/extensions/isaacsim.core.experimental.prims/docs/index.html)
- [Unitree's G1 Dex3 / gripper simulation configurations](https://github.com/unitreerobotics/unitree_sim_isaaclab/blob/main/robots/unitree.py)
