"""Clip 140: contact-driven clearing of rigid food slices from an authored board.

The fixed board, tray, twelve slices and Cartesian blade are declared proxies.
This is not recovered source motion, a human grasp, or deformable food physics.
Only robot joint drives receive commands after initialization.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCOPE = "AUTHORED_FIXED_BOARD_RIGID_SLICES_CARTESIAN_PUSHER"
ORIGIN = np.array([.48, -.20, .95])
RADIUS = .022
HEIGHT = .006
TOP = .84
SUPPORT_TOPS = {"board": TOP, "tray": TOP - .002}
BOUNDS = {"board": [.50, .80, -.16, .16], "tray": [.80, 1.18, -.18, .18]}
PERSONA = {"id": None, "status": "N/A", "reason": "No validated clip 140 persona checker"}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def source_sample():
    frozen = ROOT / "source_sample.json"
    if frozen.is_file():
        sample = json.loads(frozen.read_text())
    else:
        sample = next(s for s in json.loads((ROOT / "motion_player/index.json").read_text())["samples"] if s["number"] == 140)
    if (sample["number"], sample["dataset"], sample["sample_id"]) != (140, "actionsense", "S02_split2_label016"):
        raise ValueError("Clip 140 source identity mismatch")
    return sample


def original_config():
    path = ROOT / "task_config.json"
    if not path.is_file():
        path = ROOT / "success_check/configs/task_configs/actionsense/S02_split2_label016.json"
    return json.loads(path.read_text())


def scene_spec():
    objects, goals = {}, {}
    for row, y in enumerate([-.09, 0., .09]):
        for col, x in enumerate([.54, .60, .66, .72]):
            name = f"slice_{row}_{col}"
            objects[name] = dict(path=f"/World/Objects/{name}", initial_position=[x, y, TOP + HEIGHT / 2 + .001],
                                 radius=RADIUS, height=HEIGHT, mass=.012,
                                 destination=[.88 + .075 * col, y, SUPPORT_TOPS["tray"] + HEIGHT / 2])
            goals[name] = dict(class_id="cucumber_slice", initial_region="board", final_region="tray",
                               mode="placed", support_id="tray", holder_id="none")
    return dict(number=140, source_sample=source_sample(), task_group="clear_board", checker="board_clearing",
                goals=goals, objects=objects, scope=SCOPE, bounds=BOUNDS, support_tops=SUPPORT_TOPS,
                robot_embodiment="four_axis_actuated_cartesian_tool_stage", source_motion_used=False,
                assumptions=["12 single-layer rigid slices; source count and dimensions are not recovered",
                             "Fixed horizontal board and adjacent tray 2 mm lower replace the hand-held board and pan",
                             "Mounted blunt blade replaces human tool grasp; no acquisition claim",
                             "No loose crumbs or fluid; residue measures projected slice coverage on board"],
                source_persona_evaluation="N/A", persona=PERSONA)


def cylinder_extents(rotation, radius=RADIUS, height=HEIGHT):
    """Exact world-axis bounds for a cylinder whose native axis is Z."""
    r = np.asarray(rotation)
    return radius * np.sqrt(r[:, 0] ** 2 + r[:, 1] ** 2) + height / 2 * np.abs(r[:, 2])


def measure_objects(objects, spec):
    """Use measured poses/contact forces; unsupported or tilted patches stay invalid."""
    from scipy.spatial.transform import Rotation
    from shapely.geometry import MultiPoint, box
    from shapely.ops import unary_union
    from interaction_scoring import signal

    inventory, projected = {}, []
    valid = True
    theta = np.linspace(0, 2 * math.pi, 64, endpoint=False)
    surface = np.concatenate([np.column_stack([RADIUS * np.cos(theta), RADIUS * np.sin(theta), np.full_like(theta, z)])
                              for z in [-HEIGHT / 2, HEIGHT / 2]])
    for name, obj in objects.items():
        pos = np.asarray(obj["position"])
        quat = obj["quaternion_wxyz"]
        rotation = Rotation.from_quat([*quat[1:], quat[0]]).as_matrix()
        ext = cylinder_extents(rotation)
        lo, hi = pos - ext, pos + ext
        footprint = MultiPoint((surface @ rotation.T + pos)[:, :2]).convex_hull
        # Inscribed 64-sided projection; the approximation and resolution are fixed.
        projected.append(footprint.intersection(box(.50, -.16, .80, .16)))
        region, fraction = "outside", 0.
        for label, (xmin, xmax, ymin, ymax) in BOUNDS.items():
            area_fraction = footprint.intersection(box(xmin, ymin, xmax, ymax)).area / footprint.area
            top = SUPPORT_TOPS[label]
            z_fraction = max(0., min(hi[2], top + .15) - max(lo[2], top - .01)) / (hi[2] - lo[2])
            overlap = min(1., area_fraction * z_fraction)
            if overlap > fraction:
                region, fraction = label, overlap
        forces = np.asarray(obj["contact_forces_N"])
        magnitudes = np.linalg.norm(forces, axis=-1)
        support_index = int(np.argmax(magnitudes[:2]))
        support = ["board", "tray"][support_index] if magnitudes[support_index] > .01 else "none"
        tool_force = float(magnitudes[2])
        upright = abs(rotation[2, 2]) > .9998
        touching = support != "none" and abs(lo[2] - SUPPORT_TOPS[support]) < .002
        contact_area = 0.
        if support != "none" and upright and touching:
            xmin, xmax, ymin, ymax = BOUNDS[support]
            contact_area = footprint.intersection(box(xmin, ymin, xmax, ymax)).area
        elif support != "none":
            valid = False
        inventory[name] = dict(class_id="cucumber_slice", region_id=region, contained_fraction=fraction,
                               support_id=support, contact_area_m2=contact_area,
                               held_by="robot_tool" if tool_force > .01 else "none",
                               control_force_n=tool_force, speed_m_s=float(obj["pose_speed_m_s"]))
    return dict(inventory=signal(inventory, "1", valid),
                board_occupants=signal([n for n, v in inventory.items() if v["region_id"] == "board"], "1"),
                residue_fraction=signal(min(1., unary_union(projected).area / (.30 * .32)), "1"))


def build_scene(path, spec):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    physics = UsdPhysics.Scene.Define(stage, "/World/Physics")
    physics.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    physics.CreateGravityMagnitudeAttr(9.81)
    material = UsdShade.Material.Define(stage, "/World/Materials/contact")
    mat = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    mat.CreateStaticFrictionAttr(.45); mat.CreateDynamicFrictionAttr(.35); mat.CreateRestitutionAttr(0.)

    def body(name, position, size=None, color=(.3, .4, .5), dynamic=False, mass=.3):
        prim = UsdGeom.Xform.Define(stage, name).GetPrim()
        xform = UsdGeom.Xformable(prim)
        xform.AddTranslateOp().Set(Gf.Vec3d(*position)); xform.AddOrientOp().Set(Gf.Quatf(1))
        if dynamic:
            UsdPhysics.RigidBodyAPI.Apply(prim)
            UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)
        if size:
            shape = UsdGeom.Cube.Define(stage, name + "/shape")
            shape.CreateSizeAttr(1.)
            shape.AddScaleOp().Set(Gf.Vec3f(*size)); shape.CreateDisplayColorAttr([Gf.Vec3f(*color)])
            UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
            UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(material, materialPurpose="physics")
        return prim

    for name, bounds in BOUNDS.items():
        xmin, xmax, ymin, ymax = bounds
        prim = body(f"/World/Supports/{name}", [(xmin + xmax) / 2, (ymin + ymax) / 2, SUPPORT_TOPS[name] - .015],
                    [xmax - xmin, ymax - ymin, .03], (.64, .42, .21) if name == "board" else (.25, .32, .4), dynamic=True)
        UsdPhysics.RigidBodyAPI(prim).CreateKinematicEnabledAttr(True)
    # A receiving tray has three walls; its open side meets the board.
    for name, pos, size in [("end", [1.187, 0, TOP + .018], [.014, .388, .036]),
                             ("front", [.99, -.187, TOP + .018], [.38, .014, .036]),
                             ("back", [.99, .187, TOP + .018], [.38, .014, .036])]:
        body("/World/TrayWalls/" + name, pos, size, (.25, .32, .4))
    for name, obj in spec["objects"].items():
        prim = body(obj["path"], obj["initial_position"], dynamic=True, mass=obj["mass"])
        shape = UsdGeom.Cylinder.Define(stage, obj["path"] + "/slice")
        shape.CreateAxisAttr("Z"); shape.CreateRadiusAttr(RADIUS); shape.CreateHeightAttr(HEIGHT)
        shape.CreateDisplayColorAttr([Gf.Vec3f(.62, .78, .35)])
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(material, materialPurpose="physics")
        inner = UsdGeom.Cylinder.Define(stage, obj["path"] + "/flesh")
        inner.CreateAxisAttr("Z"); inner.CreateRadiusAttr(RADIUS * .88); inner.CreateHeightAttr(.0002)
        inner.AddTranslateOp().Set(Gf.Vec3d(0, 0, HEIGHT / 2 + .0001))
        inner.CreateDisplayColorAttr([Gf.Vec3f(.86, .91, .61)])
    base = body("/World/ToolRobot/base", ORIGIN, dynamic=True)
    UsdPhysics.ArticulationRootAPI.Apply(base)
    fixed = UsdPhysics.FixedJoint.Define(stage, "/World/ToolRobot/fixed")
    fixed.CreateBody1Rel().SetTargets([base.GetPath()]); fixed.CreateLocalPos0Attr().Set(Gf.Vec3f(*ORIGIN))
    last = base
    for name, axis in [("x", "X"), ("y", "Y"), ("z", "Z"), ("wrist", "Y")]:
        current = body("/World/ToolRobot/" + name, ORIGIN, dynamic=True)
        cls = UsdPhysics.RevoluteJoint if name == "wrist" else UsdPhysics.PrismaticJoint
        joint = cls.Define(stage, "/World/ToolRobot/drive_" + name)
        joint.CreateBody0Rel().SetTargets([last.GetPath()]); joint.CreateBody1Rel().SetTargets([current.GetPath()])
        joint.CreateAxisAttr(axis)
        joint.CreateLowerLimitAttr(-1.); joint.CreateUpperLimitAttr(1.)
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular" if name == "wrist" else "linear")
        drive.CreateTypeAttr("force"); drive.CreateStiffnessAttr(20000.); drive.CreateDampingAttr(250.)
        drive.CreateMaxForceAttr(20.)
        last = current
    blade = UsdGeom.Cube.Define(stage, "/World/ToolRobot/wrist/blade")
    blade.CreateSizeAttr(1.); blade.AddScaleOp().Set(Gf.Vec3f(.003, .048, .020))
    blade.CreateDisplayColorAttr([Gf.Vec3f(.7, .75, .8)])
    UsdPhysics.CollisionAPI.Apply(blade.GetPrim())
    UsdShade.MaterialBindingAPI.Apply(blade.GetPrim()).Bind(material, materialPurpose="physics")
    for link, position, size in [("base", [.12, -.025, .08], [.32, .025, .025]),
                                  ("x", [0, .1, .06], [.025, .3, .025]),
                                  ("y", [0, 0, .045], [.025, .025, .16]),
                                  ("z", [0, 0, .02], [.035, .035, .04])]:
        shape = UsdGeom.Cube.Define(stage, f"/World/ToolRobot/{link}/carriage")
        shape.CreateSizeAttr(1.); shape.AddTranslateOp().Set(Gf.Vec3d(*position))
        shape.AddScaleOp().Set(Gf.Vec3f(*size)); shape.CreateDisplayColorAttr([Gf.Vec3f(.18, .3, .42)])
    body("/World/Table", [.84, 0, .79], [.9, .6, .05], (.28, .25, .23))
    light = UsdLux.DomeLight.Define(stage, "/World/Light"); light.CreateIntensityAttr(1500.)
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prim.CreateAttribute("physxRigidBody:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(32)
            prim.CreateAttribute("physxRigidBody:solverVelocityIterationCount", Sdf.ValueTypeNames.Int).Set(8)
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(.0002)
            prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.)
    stage.GetRootLayer().Save()


class BoardEnvironment:
    def __init__(self, args, spec):
        import omni.physx
        from isaacsim.core.api import World
        from isaacsim.core.prims import Articulation, RigidPrim
        self.args, self.spec = args, spec
        self.dt, self.time, self.step = 1 / 480, 0., 0
        self.trace, self.frames, self.events = [], [], []
        self.command = np.zeros(4, np.float32)
        self.phase = "initial_settle"
        self.world = World(physics_dt=self.dt, rendering_dt=self.dt, physics_prim_path="/World/Physics", device="cpu")
        self.robot = self.world.scene.add(Articulation("/World/ToolRobot", name="tool_robot"))
        self.names = list(spec["objects"])
        filters = ["/World/Supports/board", "/World/Supports/tray", "/World/ToolRobot/wrist"]
        self.bodies = self.world.scene.add(RigidPrim([spec["objects"][n]["path"] for n in self.names], name="slices",
            reset_xform_properties=False, track_contact_forces=True,
            contact_filter_prim_paths_expr=[filters for _ in self.names], max_contact_count=16384))
        self.world.reset()
        self.joint_names = list(self.robot.dof_names)
        if self.joint_names != ["drive_x", "drive_y", "drive_z", "drive_wrist"]:
            raise RuntimeError("Unexpected tool joint ordering: " + repr(self.joint_names))
        self.robot.set_joint_positions(self.command[None]); self.robot.set_joint_velocities(np.zeros((1, 4), np.float32))
        self.sim = omni.physx.get_physx_simulation_interface()
        self.move(self.command, 1., "initial_settle")
        self.initial = copy.deepcopy(self.frames[-1])
        if set(self.initial["measurements"]["board_occupants"]["value"]) != set(self.names):
            raise RuntimeError("Initial board does not contain all authored slices")

    def advance(self, q):
        self.robot.set_joint_position_targets(np.asarray(q, np.float32)[None])
        self.sim.simulate(self.dt, self.time); self.sim.fetch_results()
        self.time += self.dt; self.step += 1
        if self.step % 8 == 0:
            self.sample()

    def sample(self):
        positions, quats = self.bodies.get_world_poses()
        velocities = self.bodies.get_velocities()
        forces = np.asarray(self.bodies.get_contact_force_matrix(dt=self.dt))
        if not np.isfinite(np.r_[positions.ravel(), quats.ravel(), velocities.ravel(), forces.ravel()]).all():
            raise RuntimeError("Nonfinite simulator measurements")
        objects = {}
        for i, name in enumerate(self.names):
            speed = (float(np.linalg.norm(positions[i] - np.asarray(self.trace[-1]["objects"][name]["position"])) /
                           (self.time - self.trace[-1]["t"])) if self.trace else float(np.linalg.norm(velocities[i, :3])))
            objects[name] = dict(position=positions[i].tolist(), quaternion_wxyz=quats[i].tolist(),
                                 velocity=velocities[i].tolist(), pose_speed_m_s=speed,
                                 contact_forces_N=forces[i].tolist())
        measured = measure_objects(objects, self.spec)
        row = dict(t=self.time, phase=self.phase, objects=objects,
                   joint_positions_rad=self.robot.get_joint_positions()[0].tolist(),
                   board_occupants=measured["board_occupants"]["value"], residue_fraction=measured["residue_fraction"]["value"])
        self.trace.append(row); self.frames.append(dict(t=self.time, measurements=measured))

    def move(self, target, seconds, phase):
        self.phase = phase
        start = self.robot.get_joint_positions()[0].copy()
        target = np.asarray(target, np.float32)
        steps = max(1, round(seconds / self.dt))
        for i in range(steps):
            w = (i + 1) / steps; w = w * w * (3 - 2 * w)
            self.advance(start * (1 - w) + target * w)
        self.command = target.copy()

    def move_world(self, position, seconds, phase):
        self.move(np.r_[np.asarray(position) - ORIGIN, 0.], seconds, phase)

    def check(self):
        from interaction_scoring import score
        return score(self.spec, original_config(), self.initial, self.frames)

    def remaining(self):
        return [n for n, obj in self.frames[-1]["measurements"]["inventory"]["value"].items()
                if obj["region_id"] != "tray" or obj["contained_fraction"] < .9 or obj["support_id"] != "tray"]

    def observe(self):
        return dict(time_s=self.time, clip_id=140, source_sample=self.spec["source_sample"], scope=SCOPE,
                    persona=PERSONA, inventory=self.frames[-1]["measurements"],
                    object_positions={n: o["position"] for n, o in self.trace[-1]["objects"].items()},
                    remaining_targets=self.remaining(), finished_task_checker=self.check()[0],
                    suggested_order=sorted(self.remaining(), key=lambda n: self.trace[-1]["objects"][n]["position"][0], reverse=True),
                    remaining_model_decisions=self.args.max_decisions-len(self.planner.decisions) if hasattr(self, "planner") else self.args.max_decisions,
                    remaining_sim_seconds=max(0., 160. - self.time),
                    skill_contract="push_slice physically pushes one named slice along +X into its tray slot. Clear larger-X slices first to avoid pushing through neighbors. Uses measured source position and robot drives. Inspect failures; observe allows settling. done terminates.")

    def execute(self, action):
        skill = action["skill"]
        if skill == "done":
            return dict(status="success", finished=True, task_checker=self.check()[0])
        if skill == "observe":
            self.move(self.command, float(action["duration_s"]), "observe")
            return dict(status="success")
        target = action["target"]
        if skill != "push_slice" or target not in self.remaining() or action["object"] != target:
            return dict(status="failed", reason="Unsupported skill, completed target, or object/target mismatch")
        pos = np.array(self.trace[-1]["objects"][target]["position"])
        if not (.48 < pos[0] < 1.17 and abs(pos[1]) < .17 and abs(pos[2] - (TOP + HEIGHT / 2)) < .02):
            return dict(status="failed", reason="Slice is outside the planar pushing skill workspace")
        speed = float(action["speed_scale"])
        current = ORIGIN + self.command[:3]
        self.move_world([current[0], current[1], .94], .5 / speed, "retract")
        behind = [pos[0] - RADIUS - .006, pos[1], .94]
        self.move_world(behind, .7 / speed, "align_" + target)
        behind[2] = TOP + .0105
        self.move_world(behind, .6 / speed, "insert_" + target)
        destination = self.spec["objects"][target]["destination"]
        endpoint = [destination[0] - RADIUS - .0015, pos[1], behind[2]]
        self.move_world(endpoint, max(2., (endpoint[0] - behind[0]) / .09) / speed, "push_" + target)
        self.move_world([endpoint[0], endpoint[1], .94], .6 / speed, "retract")
        self.move(self.command, .4, "settle")
        return dict(status="success" if target not in self.remaining() else "failed", remaining_targets=self.remaining())

    def record(self, events):
        self.events = events
        write_json(self.args.out / "execution_events.json", events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", type=int, choices=[140], default=140)
    parser.add_argument("--mode", choices=["reference", "no-action", "astra"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--planner-spool", type=Path)
    parser.add_argument("--max-decisions", type=int, default=15)
    args = parser.parse_args(); args.out = args.out.resolve(); args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "original_task_config.json", original_config())
    from isaacsim import SimulationApp
    gpu = int(os.environ.get("ISAAC_GPU_INDEX", "0"))
    app = SimulationApp(dict(headless=True, multi_gpu=False, active_gpu=gpu, physics_gpu=gpu, limit_cpu_threads=8,
        create_new_stage=False, extra_args=["--/app/vulkan=true", "--/renderer/multiGpu/enabled=false", "--/renderer/asyncInit=false"]))
    env = planner = None
    spec = scene_spec()
    report = dict(parameters={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  clip_id=140, source_sample=spec["source_sample"], scope=SCOPE, status="FAILED",
                  persona_evaluation_scope="task_only_no_persona_checker", source_persona_evaluation="N/A",
                  persona_checker=dict(outcome="N/A", reason=PERSONA["reason"]),
                  source_motion_status="NOT_VALIDATED_NATIVE_QUATERNION_FAILURE", object_pose_updates_after_reset=0,
                  external_object_forces=0, hand_object_constraints=0, source_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    try:
        import omni.usd
        build_scene(args.out / "initial.usda", spec); write_json(args.out / "scene.json", spec)
        omni.usd.get_context().open_stage(str(args.out / "initial.usda"))
        for _ in range(8): app.update()
        env = BoardEnvironment(args, spec)
        if args.mode == "astra":
            from v2d_autonomous_policy import AutonomousPlanner, run_loop, schema
            if args.planner_spool is None: raise ValueError("--planner-spool required")
            task = dict(key="v2d_clip140_board_components", clip_id=140, source_sample=spec["source_sample"],
                        instruction="Clear all twelve modeled cucumber slices from the board into the receiving tray; release the tool and let slices come to rest.",
                        scope=SCOPE, assumptions=spec["assumptions"], persona=PERSONA, success_criteria=original_config(),
                        skill_contract=env.observe()["skill_contract"])
            planner = AutonomousPlanner(args.planner_spool, task, schema(["push_slice", "observe", "done"], env.names, env.names),
                                         max_decisions=args.max_decisions)
            env.planner = planner
            report["loop"] = run_loop(env, planner, max_actions=40, max_sim_seconds=160.)
        elif args.mode == "reference":
            for target in sorted(env.names, key=lambda n: spec["objects"][n]["initial_position"][0], reverse=True):
                action = dict(skill="push_slice", object=target, target=target, speed_scale=1.)
                start = env.time; result = env.execute(action)
                env.events.append(dict(start_s=start, end_s=env.time, action=action, result=result))
                print("BOARD_ACTION", target, json.dumps(result), flush=True)
        env.move(env.command, 1., "completion_window")
        report["status"] = "EXECUTED"
    except Exception as exc:
        report.update(error=repr(exc), traceback=traceback.format_exc())
        print(report["traceback"], flush=True)
    finally:
        if planner is not None:
            report["astra_decisions"] = planner.decisions
            planner.close("failed" if report.get("error") else "completed")
        if env is not None and env.trace:
            result, bound, data = env.check()
            speeds = [np.linalg.norm(o["velocity"][:3]) for row in env.trace for o in row["objects"].values()]
            positions = [np.linalg.norm(np.asarray(o["position"]) - [.84, 0, TOP]) for row in env.trace for o in row["objects"].values()]
            runaway = max(speeds) > 20. or max(positions) > 5.
            report.update(task_checker=result, physics_validation="FAIL_RUNAWAY_DYNAMICS" if runaway else "PASS",
                          physics_health=dict(max_linear_speed_m_s=float(max(speeds)), max_distance_m=float(max(positions))),
                          joint_names=env.joint_names, joint_units=["m", "m", "m", "rad"], final_sim_seconds=env.time,
                          final_board_occupants=env.trace[-1]["board_occupants"], final_residue_fraction=env.trace[-1]["residue_fraction"])
            for name, value in [("trace.json", env.trace), ("measurements.json", env.frames), ("execution_events.json", env.events),
                                ("checker_config.json", bound), ("checker_input.json", data)]:
                write_json(args.out / name, value)
        write_json(args.out / "verification.json", report)
        print("BOARD_RESULT", json.dumps({k: v for k, v in report.items() if k not in ("loop", "astra_decisions")}), flush=True)
        app.close()
    return 1 if report.get("error") else 0


if __name__ == "__main__":
    raise SystemExit(main())
