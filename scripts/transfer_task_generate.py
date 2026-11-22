"""Regenerate the task 66–69 configuration packages and synthetic trace fixtures.

This writes deterministic fixtures, not simulated robot demonstrations. Scene
USD is built separately with each package's build_scene.py.
"""
import copy
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = [
    (66, "tabletop_transfer", "Tabletop Transfer Route", "Move this object to the marked area.",
     {"route": "left"}, {"route": "right"},
     "Transport the object around the left side of the obstacle.", "Transport the object around the right side of the obstacle."),
    (67, "transport_orientation", "Object Transport Orientation", "Move this container to the target area.",
     {"label": "toward_user"}, {"label": "away_from_user"},
     "Keep the container label facing toward me during most of the transport.",
     "Keep the label facing away from me, toward the robot, during most of the transport."),
    (68, "lifted_transfer", "Lifted vs. Pushed Transfer", "Move this container to the target area.",
     {"strategy": "carry"}, {"strategy": "slide"},
     "Lift the container fully off the table and carry it to the target.",
     "Keep the container supported by the table and slide or push it to the target."),
    (69, "cup_grasp", "Cup Grasp Region", "Put this container on the marked area.",
     {"grasp_region": "handle"}, {"grasp_region": "body"},
     "Grasp the handle and carry the container to the target.", "Grasp the main body and carry the container to the target."),
]


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


def contact(cfg, pose, path, point, normal, other="/World/Worktable/Top"):
    q = pose["orientation_wxyz"]
    yaw = 2*math.atan2(q[3], q[0])
    c, s = math.cos(yaw), math.sin(yaw)
    p = pose["position"]
    return {"source": "synthetic_fixture", "object_collider": path, "other_collider": other,
            "point_world": [p[0]+c*point[0]-s*point[1], p[1]+s*point[0]+c*point[1], p[2]+point[2]],
            "normal_world": [c*normal[0]-s*normal[1], s*normal[0]+c*normal[1], normal[2]], "normal_force_n": 2.}


def fixtures(cfg, persona):
    kind = cfg["task_type"]
    obj = cfg["objects"]["container"]
    p0, p1 = obj["initial_position"], obj["target_position"]
    z, xside = p0[2], (-.28 if persona == "A" else .28)
    lifted = not (kind == "lifted_transfer" and persona == "B")
    yaw = math.pi if kind == "transport_orientation" and persona == "B" else 0.
    # Waypoints are (position, yaw, duration from previous), sampled at 20 Hz.
    waypoints = [(p0, 0., .3)]
    if yaw:
        waypoints.append((p0, yaw, 1.))
    if lifted:
        waypoints.append(([0, p0[1], z+.1], yaw, .5))
    if kind == "tabletop_transfer":
        waypoints.extend([([xside, p0[1], z+.1], yaw, 1.), ([xside, p1[1], z+.1], yaw, 2.), ([0, p1[1], z+.1], yaw, 1.)])
    else:
        waypoints.append(([0, p1[1], z+(.1 if lifted else 0)], yaw, 2.))
    if lifted:
        waypoints.append((p1, yaw, .5))
    if yaw:
        waypoints.append((p1, 0., 1.))
    waypoints.append((p1, 0., .3))
    trace, current, current_yaw, t = [], p0, 0., 0.
    trace.append({"time_s": 0., "position": list(p0), "orientation_wxyz": [1, 0, 0, 0]})
    for target, target_yaw, duration in waypoints:
        count = round(duration/.05)
        for i in range(1, count+1):
            u = i/count
            phi = current_yaw+u*(target_yaw-current_yaw)
            t += .05
            trace.append({"time_s": round(t, 6), "position": [current[j]+u*(target[j]-current[j]) for j in range(3)],
                          "orientation_wxyz": [math.cos(phi/2), 0., 0., math.sin(phi/2)]})
        current, current_yaw = target, target_yaw
    base = obj["prim_path"]
    for sample in trace:
        contacts = []
        height = sample["position"][2]-z
        if height <= .001:
            body_path = base+("/Body/Bottom" if kind == "cup_grasp" else "/Body")
            contacts.append(contact(cfg, sample, body_path, [0, 0, -.05 if kind != "transport_orientation" else -.06], [0, 0, 1]))
        if height > .025 and kind in ("cup_grasp", "lifted_transfer"):
            region = "handle" if kind == "cup_grasp" and persona == "A" else "body"
            for index, side in enumerate((-1, 1)):
                finger = "thumb" if index == 0 else "index"
                if region == "handle":
                    path, point = base+"/Handle/OuterBar", [.10, side*.01, 0]
                elif kind == "cup_grasp":
                    path, point = base+f"/Body/Wall{18 if side < 0 else 6}", [0, side*.048, 0]
                else:
                    path, point = base+"/Body", [0, side*.05, 0]
                robot_collider = next(path for path, identity in cfg["gripper_colliders"].items()
                                      if identity == {"hand": "left", "finger": finger} and "_1_link/" in path)
                contacts.append(contact(cfg, sample, path, point, [0, -side, 0], robot_collider))
        sample["contacts"] = contacts
    return trace


def generate():
    from scripts.task_preview_docs import with_task_previews
    for ident, folder, title, instruction, pa, pb, text_a, text_b in TASKS:
        root = ROOT / "tasks" / folder
        (root/"config").mkdir(parents=True, exist_ok=True)
        (root/"scenes").mkdir(exist_ok=True)
        height = .12 if folder == "transport_orientation" else .1
        base = "/World/Objects/Container"
        colliders = {base+"/Body": {"shape": "box", "center": [0, 0, 0], "size": [.1, .1, height], "region": "body"}}
        size, offset = [.1, .1, height], [0, 0, 0]
        gripper_colliders = {}
        for hand in ("left", "right"):
            for finger, count in (("thumb", 3), ("index", 2), ("middle", 2)):
                for i in range(count):
                    link = f"{hand}_hand_{finger}_{i}_link"
                    suffix = "mesh_0/box" if finger == "thumb" and i == 1 else link+"/mesh"
                    path = f"/World/Robot/{hand}_hand/{link}/collisions/"+suffix
                    gripper_colliders[path] = {"hand": hand, "finger": finger}
        if folder == "cup_grasp":
            colliders = {base+"/Body/Bottom": {"shape": "cylinder", "center": [0, 0, -.047], "radius": .048, "height": .006, "region": "body"}}
            for i in range(24):
                a = 2*math.pi*i/24
                colliders[base+f"/Body/Wall{i}"] = {"shape": "box", "center": [.045*math.cos(a), .045*math.sin(a), .003],
                    "size": [.006, .013, .094], "yaw_deg": math.degrees(a), "region": "body"}
            for name, center, extent in (("OuterBar", [.1, 0, 0], [.014, .02, .078]),
                                          ("UpperBar", [.074, 0, .035], [.066, .02, .014]),
                                          ("LowerBar", [.074, 0, -.035], [.066, .02, .014])):
                colliders[base+"/Handle/"+name] = {"shape": "box", "center": center, "size": extent, "region": "handle"}
            size, offset = [.156, .098, .1], [.029, 0, 0]
        cfg = {"task_id": ident, "title": title, "task_type": folder, "scene_name": folder,
            "instruction": instruction, "source_design": "PersonaRobotBench PDF task "+str(ident),
            "coordinate_convention": ("meters; Z up; user at -Y faces +Y; left=-X, right=+X; "
                + ("fixed robot at +X faces -X" if ident in (68, 69) else "robot at +Y faces -Y")),
            "robot_asset": "../../shared_desk/assets/vendor/Isaac/Robots/Unitree/G1/g1.usd",
            "robot_mount": ({"position": [.68, .04 if ident == 69 else -.08, .79], "orientation_wxyz": [0, 0, 0, 1]} if ident in (68, 69)
                else {"position": [0, .84, .79], "orientation_wxyz": [math.sqrt(.5), 0, 0, -math.sqrt(.5)]}),
            "preview_camera": {"position": [1.45, -1.75, 1.65], "target": [0, 0, .8], "focal_length_mm": 30},
            "user_position": [0, -.9, .9], "seed": 0, "physics_dt": 1/120,
            "objects": {"container": {"prim_path": base, "initial_position": [0, -.3, .78+height/2],
                "initial_orientation_wxyz": [1, 0, 0, 0], "target_position": [0, .3, .78+height/2],
                "size": size, "bounds_offset": offset, "mass": .25, "movable": True,
                "kind": "handled_cup" if folder == "cup_grasp" else "rigid_container",
                "label": "White label faces local -Y" if folder == "transport_orientation" else "Transfer object",
                "label_local_normal": [0, -1, 0]}},
            "fixtures": {}, "regions": {"table": {"min_xy": [-.6, -.45], "max_xy": [.6, .45], "surface_z": .78},
                "target": {"min_xyz": [-.11, .2, .778], "max_xyz": [.11, .4, .95]}},
            "transfer": {"surface_z": .78, "table_min_xy": [-.6, -.45], "table_max_xy": [.6, .45],
                "goal_tolerance_m": .025, "max_sample_gap_s": .1, "max_speed_m_s": 1.5,
                "max_angular_speed_rad_s": 6., "max_lift_m": .3}, "contact_colliders": colliders, "gripper_colliders": gripper_colliders}
        if folder == "tabletop_transfer":
            cfg["obstacle"] = {"center": [0, 0, .88], "size": [.22, .15, .2]}
        if folder == "transport_orientation":
            obj = cfg["objects"]["container"]
            obj["initial_position"][:2], obj["target_position"][:2], obj["pick_lift_only"] = [0., .2], [0., .36], True
            # User B's top-down grasp (the carry turn needs it): the open left index and middle fingers
            # hang 1.7-4.4 cm on the +X side of the grasp centre and reach 9.6 cm below it, so with the
            # centre over this 10 cm box they land on its top. 4.7 cm off centre they come down outside
            # the +X face; 1 cm toward the user keeps the half turn away from the arm's joint limits.
            obj["grasp_tcp_target_local"] = [.047, -.01, .075]
            cfg["robot_mount"]["position"][:2] = [-.1, .68]
            cfg["regions"]["target"]["min_xyz"][1], cfg["regions"]["target"]["max_xyz"][1] = .26, .45
        personas = {"A": {"name": "User A", "preferences": pa, "preference_text": text_a},
                    "B": {"name": "User B", "preferences": pb, "preference_text": text_b}}
        endpoint = {"container": {"position": cfg["objects"]["container"]["target_position"], "orientation_wxyz": [1, 0, 0, 0]}}
        write_json(root/"config/task.json", cfg)
        write_json(root/"config/personas.json", personas)
        write_json(root/"config/reference_goals.json", {"A": endpoint, "B": copy.deepcopy(endpoint)})
        write_json(root/"config/success_criteria.json", {"evaluation": "scripts.transfer_task_logic.TransferLogic",
            "requirements": ["same initial and final pose for both personas", "timestamped complete transport trace",
                "finite continuous poses, bounded lift and speed", "stable final placement", "persona-specific trajectory or measured contacts"],
            "note": "require_contacts=False does not bypass trajectory or required support/grasp evidence."})
        write_json(root/"config/robot.json", json.loads((ROOT/"tasks/laptop_lid/config/robot.json").read_text()))
        write_json(root/"config/trajectory_fixtures.json", {p: fixtures(cfg, p) for p in personas})
        (root/"__init__.py").write_text('"""PDF task '+str(ident)+': '+title+'."""\n')
        (root/"task_logic.py").write_text('''"""Timestamped trajectory evaluation; no simulator dependency."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.transfer_task_logic import TransferLogic
_logic = TransferLogic(Path(__file__).resolve().parent)
ROOT, CONFIG, PERSONAS, CRITERIA = _logic.root, _logic.config, _logic.personas, _logic.criteria
read_config = _logic.read_config
initial_state = _logic.initial_state
reference_state = _logic.reference_state
reference_trajectory = _logic.reference_trajectory
make_observation = _logic.make_observation
evaluate = _logic.evaluate
rotation = _logic.rotation
plan = _logic.plan
''')
        (root/"scene_state.py").write_text('''"""Read current object poses; a static USD stage supplies no transport history."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.task_kit import state_from_stage as _state_from_stage
try:
    from .task_logic import CONFIG
except ImportError:
    from task_logic import CONFIG

def state_from_stage(stage):
    return _state_from_stage(stage, CONFIG)
''')
        (root/"isaac_task.py").write_text('''"""G1 joint actions and actual pose/contact capture for the transfer task."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.transfer_task_isaac import TransferTask, as_numpy

class PersonalizedTask(TransferTask):
    def __init__(self, persona="A"):
        super().__init__(Path(__file__).resolve().parent, persona)
''')
        (root/"build_scene.py").write_text('''"""Build the physical task scene, G1 composition, and identical endpoint previews."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.transfer_task_scene import TransferBuilder
builder = TransferBuilder(Path(__file__).resolve().parent)

def apply_reference(stage, persona):
    builder.apply_reference(stage, persona)

if __name__ == "__main__":
    builder.build()
''')
        (root/"run_task.py").write_text('''"""Inspect a scene or run an external manipulation policy in Isaac Sim."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.persona_task_runner import main

if __name__ == "__main__":
    main()
''')
        docs = f'''# Task {ident}: {title}

Instruction: “{instruction}”

User A: {text_a} User B: {text_b}

The scene, instruction, initial object pose and required final pose are identical for both users. Blue lines mark the start; green lines mark the target. The user is at -Y, so their left is -X. The G1 robot {"is fixed at +X and faces -X" if ident in (68, 69) else "stands at +Y and faces -Y"}. All task geometry uses metres and Z up.

Build the USD scene from the repository root:

```bash
bash scripts/usd_python.sh tasks/{folder}/build_scene.py
bash scripts/isaac_python.sh tasks/{folder}/run_task.py --persona A --mode inspect
bash scripts/isaac_python.sh tasks/{folder}/run_task.py --persona B --mode simulate --headless --steps 360 --report /tmp/{folder}.json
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
{{
  "source": "physx_contact_report",
  "object_collider": "/World/Objects/Container/Body",
  "other_collider": "/World/Worktable/Top",
  "point_world": [0.0, -0.3, 0.78],
  "normal_world": [0.0, 0.0, 1.0],
  "normal_force_n": 2.0
}}
```

The cup instead uses `Body/Bottom`, `Body/Wall0` through `Body/Wall23`, and `Handle/OuterBar`, `Handle/UpperBar`, `Handle/LowerBar`. Gripper colliders must match the actual G1 thumb/index/middle collision paths listed in `config/task.json`, including the hand parent and mesh child. Geometry, nonnegative force, unit normal, hand/finger identity, and source are checked. A contact schema is an explicit trust boundary: offline JSON can be fabricated and is not proof of robot execution.

If PhysX reports are unavailable, an independent measurement harness may call `task.record_event` with the same contact fields plus `type="contact"`, `source="trusted_external_contact"` and `time_s` equal to the next physics-step time. This is a trusted measurement interface, not a policy action; no success flags are accepted. The report states contact capture availability and preserves the measured trajectory. Missing support/grasp evidence fails the corresponding checks. `require_contacts=False` never bypasses required evidence.

`config/trajectory_fixtures.json` contains explicitly synthetic, hand-authored acceptance traces. Load one with `reference_trajectory(persona)` and add it as `_trajectory` to `reference_state(persona)` only for offline scoring tests. Synthetic contacts use `source="synthetic_fixture"`; mark pose-only synthetic traces with `_synthetic_fixture=True`. These are not policies or demonstrations.

Run the meaningful offline positive, cross-persona, and adversarial checks:

```bash
python3 -m unittest discover -s tests -p test_transfer_tasks.py
```
'''
        if ident in (68, 69):
            docs += f'''
## Native controller and benchmark adapter

{"A and B each have a recorded physical completion." if ident == 68 else "Persona A has a recorded physical completion. Persona B's body-grasp controller remains experimental and has no accepted full-task completion."}
This establishes feasibility on the authored layout, not a success-rate claim.

`native_policy:create_policy` is a privileged, fixed-layout scripted baseline.
It reads measured object poses and robot joints, solves IK from the authored
G1 joint frames, and sends joint position targets to the native drives. The
pelvis stays fixed; the controller does not attach objects or write their poses.
The shared start, endpoint, object dimensions/mass and acceptance criteria remain
the same for both personas. The revised table-side mount makes both endpoints
reachable; archived preview images may show the earlier mount.

```bash
bash scripts/isaac_python.sh tasks/{folder}/run_task.py --persona A --mode simulate --headless --steps 18000 --policy native_policy:create_policy --report /tmp/{folder}_A.json
bash scripts/isaac_python.sh tasks/{folder}/run_task.py --persona B --mode simulate --headless --steps 18000 --policy native_policy:create_policy --report /tmp/{folder}_B.json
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
'''
        docs = with_task_previews(docs, root)
        if ident in (68, 69):
            docs = docs.replace("Static renders show directly authored reference layouts; robot execution is unverified.",
                "These static renders show authored reference layouts. Physical execution evidence is documented separately below.")
        (root/"README.md").write_text(docs)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT))
    generate()
