"""Measured coarse food manipulation with an actuated Cartesian tool robot.

Reuses repository-authored coarse food meshes and breakable material bonds. The fixture and
four-axis tool stage are authored adaptations, NOT recovered human grasping or
continuum cutting. Only robot joint drives receive commands during simulation.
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
SOURCE_BYTES = Path(__file__).read_bytes()
REGISTRY_BYTES = Path(__file__).with_name('components_b05_registry.py').read_bytes()
SCOPE = "AUTHORED_CARTESIAN_TOOL_ROBOT_COARSE_BREAKABLE_MATERIAL"
ROBOT_HOME = np.array([0., -.15, .15, 0.], dtype=np.float32)
from components_b05_registry import FOOD_CLIPS as CLIPS, FOOD_GROUPS as GROUPS

SLOT_TOL = .006  # spread="topple": a piece already within this of its slot is left where it landed (no blade landing next to the chain)
# Recovery states of separate_slice. No branch fires in the recorded reference and wrong-persona slice controls of the current tables, so the frozen paths keep their numbers.
SEEK_CLEARANCE = .001  # a free interval must leave at least this on both sides of the piece (the checker's 1 mm gap threshold, unchanged)
SEEK_MARGIN = .002  # a target that has to move stops this far clear of the piece behind, when the interval has the room
BLADE_STANDOFF = .001  # a swept piece stops this short of the sweep goal: the blade centre stops 3 mm behind its face and the blade half width is 2 mm
RIDE_CLEARANCE = .0015  # topple path: blade bottom this far above the measured top of the piece under it
RIDE_ENGAGEMENT = .002  # topple path: the target's blade-side rim must reach this far above the riding blade bottom, or the blade would pass over it
# Authored peel colliders from motion_player/task_models/groups/<group>/initial.usda: core cylinder (axis world Y) radius and half length, strip box full size in its local x, y, z.
PEEL_COLLIDERS = {"peel_potato": dict(core_radius=.03572, core_half_length=.0425, strip_box=(.011, .085, .0025)),
                  "peel_cucumber": dict(core_radius=.0235, core_half_length=.09, strip_box=(.008, .18, .0025))}


def clip_group(clip):
    return CLIPS[clip][0]


def peel_core_radius(group):
    """Core collider radius a peel group runs with: the table value, else the authored one."""
    return GROUPS[group].get("core_radius", PEEL_COLLIDERS[group]["core_radius"])


def bonded_strip_gap(group):
    """Clearance between a bonded strip's inner face and the core collider; negative is an overlap. The nearest point is the middle of the face."""
    return GROUPS[group]["peel_radius"] - PEEL_COLLIDERS[group]["strip_box"][2] / 2 - peel_core_radius(group)


def strip_core_approach(trace, group, radius=None):
    """Closest approach of the strips to the core axis over a whole trace, against the core radius.

    Diagnostic only, nothing scores it. Centres are measured wherever the strip is, and again only while the centre lies along
    the core's length. Box penetration samples the strip box and counts sampled points inside the core cylinder. Trace rows are
    the 60 Hz samples of the recorded states, so a shorter event can fall between two rows.
    """
    from scipy.spatial.transform import Rotation
    geometry = PEEL_COLLIDERS[group]; radius = peel_core_radius(group) if radius is None else radius; half = geometry["core_half_length"]
    hx, hy, hz = (size / 2 for size in geometry["strip_box"])
    points = np.array([[x, y, z] for x in (-hx, 0, hx) for y in np.linspace(-hy, hy, 9) for z in (-hz, hz)])
    any_centre, along_core, deepest = (math.inf, None, None), (math.inf, None, None), (0., None, None)
    for row in trace:
        core = np.array(row["objects"]["food_core"]["position"])
        for name, obj in row["objects"].items():
            if not name.startswith("peel_strip_"):continue
            centre = np.array(obj["position"]) - core
            distance = float(np.hypot(centre[0], centre[2]))
            if distance < any_centre[0]:any_centre = (distance, name, row["t"])
            if abs(centre[1]) < half and distance < along_core[0]:along_core = (distance, name, row["t"])
            w, x, y, z = obj["quaternion_wxyz"]
            # The strip collider sits on the body with its own authored turn about Y, index * 22.5 degrees.
            turn = Rotation.from_euler("y", int(name.rsplit("_", 1)[1]) * 22.5, degrees=True)
            world = points @ (Rotation.from_quat([x, y, z, w]) * turn).as_matrix().T + centre
            inside = world[np.abs(world[:, 1]) < half]
            depth = radius - float(np.hypot(inside[:, 0], inside[:, 2]).min()) if len(inside) else -math.inf
            if depth > deepest[0]:deepest = (depth, name, row["t"])
    def entry(best):return dict(distance_m=None if best[1] is None else best[0], strip=best[1], t=best[2])
    return dict(core_radius_m=radius, closest_centre=entry(any_centre), closest_centre_along_core=entry(along_core), deepest_box_penetration_m=deepest[0], deepest_box_penetration_strip=deepest[1], deepest_box_penetration_t=deepest[2],
                centres_outside_core=any_centre[0] >= radius)


def episode_seconds(clip):
    return GROUPS[clip_group(clip)]["episode_s"]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def support_extents(group, rotation):
    """Exact world-axis support bounds of one piece collider from GROUPS: cylinder (axis local Y) or box."""
    kind,*size=GROUPS[group]["extents"];r=np.asarray(rotation)
    if kind=="cylinder":return size[0]*np.sqrt(r[:,0]**2+r[:,2]**2)+size[1]*np.abs(r[:,1])
    return np.abs(r)@np.asarray(size[0])


def collider_points(group):
    """Outline points of one piece collider in its local frame, for measured heights of a tilted piece."""
    kind,*size=GROUPS[group]["extents"]
    if kind=="cylinder":
        a=np.linspace(0,2*np.pi,72,endpoint=False)
        return np.concatenate([np.column_stack([size[0]*np.cos(a),np.full_like(a,y),size[0]*np.sin(a)]) for y in (-size[1],size[1])])
    return np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])*np.asarray(size[0])


def cylinder_world_extents(rotation):
    """Cucumber slice cylinder bounds (frozen runner API; identical arithmetic to support_extents)."""
    return support_extents("slice_cucumber",rotation)


def build_scene(stage, clip, out):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    group, sample_id = CLIPS[clip]; P = GROUPS[group]; peel = group.startswith("peel_")
    source = ROOT / "motion_player/task_models/groups" / group
    spec = json.loads((source / "scene.json").read_text())
    stage.GetRootLayer().subLayerPaths = [str(source / "initial.usda")]
    stage.OverridePrim("/World/Robot").SetActive(False)
    stage.OverridePrim("/World/Objects/knife").SetActive(False)
    UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath("/World/Objects/cutting_board")).GetKinematicEnabledAttr().Set(True)

    def body(path, position, size=None, color=(.15, .4, .65), mass=.3):
        prim = UsdGeom.Xform.Define(stage, path).GetPrim()
        x = UsdGeom.Xformable(prim)
        x.AddTranslateOp().Set(Gf.Vec3d(*position))
        x.AddOrientOp().Set(Gf.Quatf(1))
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)
        if size:
            shape = UsdGeom.Cube.Define(stage, path + "/shape")
            shape.CreateSizeAttr(1.)
            shape.AddScaleOp().Set(Gf.Vec3f(*size))
            shape.CreateDisplayColorAttr([Gf.Vec3f(*color)])
            UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
        return prim

    center = np.array([.7, .07, P["center_z"]])
    if peel:
        # Lift the authored core (scene.json height) into the clamp; the strips follow.
        dz = center[2] - spec["objects"]["food_core"]["initial_position"][2]
        for name, obj in spec["objects"].items():
            if name == "food_core" or name.startswith("peel_strip_"):
                pos = np.array(obj["initial_position"]) + [0, 0, dz]
                stage.GetPrimAtPath(obj["path"]).GetAttribute("xformOp:translate").Set(Gf.Vec3d(*pos))
                obj["initial_position"] = pos.tolist()
        fixed = UsdPhysics.FixedJoint.Define(stage, "/World/Workholding/core_clamp")
        fixed.CreateBody1Rel().SetTargets(["/World/Objects/food_core"])
        fixed.CreateLocalPos0Attr().Set(Gf.Vec3f(*center))
        # Visible fixed clamp supports the food at its unscored end face.
        clamp = body("/World/Workholding/clamp", center + [0, P["clamp_dy"], P.get("clamp_dz", -.06)], list(P.get("clamp_size", (.06, .035, .16))), (.35, .4, .45))
        UsdPhysics.RigidBodyAPI(clamp).CreateKinematicEnabledAttr(True)
        if P.get("strip_core_collision"):
            # A joint pair filtered at the start is not re-filtered when the joint breaks: changing the joint afterwards does not bring the contact back.
            # So the pair is collidable from the start, and the bonded strip must start clear of the core (bonded_strip_gap).
            for bond in spec["material_bonds"]:
                UsdPhysics.Joint(stage.GetPrimAtPath(bond["path"])).CreateCollisionEnabledAttr(True)
            if "core_radius" in P:
                UsdGeom.Cylinder(stage.GetPrimAtPath(spec["objects"]["food_core"]["path"] + "/Core")).GetRadiusAttr().Set(P["core_radius"])
            spec["strip_core_collision"] = dict(enabled=True, core_collider_radius_m=peel_core_radius(group), authored_core_radius_m=PEEL_COLLIDERS[group]["core_radius"], bonded_strip_gap_m=bonded_strip_gap(group),
                                                clamp_size_m=list(P.get("clamp_size", (.06, .035, .16))), clamp_dz_m=P.get("clamp_dz", -.06))
    else:
        # PhysX joint pairs otherwise remain collision-filtered after fracture.
        # The bonded slices start with a real 0.5 mm gap, so explicitly keep
        # neighboring bodies collidable throughout the entire episode.
        for bond in spec['material_bonds']:
            UsdPhysics.Joint(stage.GetPrimAtPath(bond['path'])).CreateCollisionEnabledAttr(True)
        # Authored long sorting board gives the detached rigid slices room to
        # separate even when they topple flat. This is declared fixture geometry,
        # not a change to the original food-material thresholds.
        stage.GetPrimAtPath('/World/Objects/cutting_board/Board').GetAttribute('xformOp:scale').Set(Gf.Vec3f(.36,.90,.024))
        # A narrow fixed channel prevents discs rolling while retaining food dynamics; None = no rails.
        for i, x in enumerate([] if P["rail_dx"] is None else [.7 - P["rail_dx"], .7 + P["rail_dx"]]):
            rail = body(f"/World/Workholding/rail{i}", [x, .07, .835], [.012, .86, .022], (.3, .32, .35))
            UsdPhysics.RigidBodyAPI(rail).CreateKinematicEnabledAttr(True)

    robot_center = center + ROBOT_HOME[:3]
    base = body("/World/ToolRobot/base", robot_center, None)
    UsdPhysics.ArticulationRootAPI.Apply(base)
    fixed = UsdPhysics.FixedJoint.Define(stage, "/World/ToolRobot/base_fixed")
    fixed.CreateBody1Rel().SetTargets([base.GetPath()])
    fixed.CreateLocalPos0Attr().Set(Gf.Vec3f(*robot_center))
    last = base
    for name, axis in [("x", "X"), ("y", "Y"), ("z", "Z"), ("wrist", "Y")]:
        current = body("/World/ToolRobot/" + name, robot_center, None)
        joint_type = UsdPhysics.RevoluteJoint if name == "wrist" else UsdPhysics.PrismaticJoint
        joint = joint_type.Define(stage, "/World/ToolRobot/drive_" + name)
        joint.CreateBody0Rel().SetTargets([last.GetPath()])
        joint.CreateBody1Rel().SetTargets([current.GetPath()])
        joint.CreateAxisAttr(axis)
        joint.CreateLowerLimitAttr(-181 if name == "wrist" else -.6)
        joint.CreateUpperLimitAttr(181 if name == "wrist" else .6)
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular" if name == "wrist" else "linear")
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(10000. if name == "wrist" else P["drive"][0])
        drive.CreateDampingAttr(400. if name == "wrist" else P["drive"][1])
        drive.CreateMaxForceAttr(200. if name == "wrist" else P["drive"][2])
        last = current
    # Tool is rigidly installed in the wrist, as on a Cartesian food machine.
    # No acquisition success is claimed for this deliberately scoped fixture.
    blade = UsdGeom.Cube.Define(stage, "/World/ToolRobot/wrist/blade")
    blade.CreateSizeAttr(1.)
    blade.AddScaleOp().Set(Gf.Vec3f(*P["blade"]))
    blade.CreateDisplayColorAttr([Gf.Vec3f(.7, .76, .81)])
    UsdPhysics.CollisionAPI.Apply(blade.GetPrim())
    handle = UsdGeom.Cube.Define(stage, "/World/ToolRobot/wrist/handle")
    handle.CreateSizeAttr(1.)
    handle.AddTranslateOp().Set(Gf.Vec3d(-.06, 0, .025))
    handle.AddScaleOp().Set(Gf.Vec3f(.09, .018, .022))
    handle.CreateDisplayColorAttr([Gf.Vec3f(.10, .18, .22)])
    # Handle is visual-only: the explicit blade is the sole tool collider.
    for path,offset,size,color in [
        ('/World/ToolRobot/base/mount',[.18,0,.04],[.055,.12,.22],[.20,.25,.31]),
        ('/World/ToolRobot/x/carriage',[.10,0,.10],[.20,.025,.025],[.45,.50,.55]),
        ('/World/ToolRobot/y/carriage',[.07,0,.07],[.025,.30,.025],[.45,.50,.55]),
        ('/World/ToolRobot/z/carriage',[.07,0,.04],[.025,.025,.16],[.45,.50,.55]),
        ('/World/ToolRobot/wrist/motor',[-.10,0,.025],[.045,.045,.045],[.13,.32,.48])]:
        shape=UsdGeom.Cube.Define(stage,path);shape.CreateSizeAttr(1.)
        shape.AddTranslateOp().Set(Gf.Vec3d(*offset));shape.AddScaleOp().Set(Gf.Vec3f(*size));shape.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prim.CreateAttribute("physxRigidBody:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(32)
            prim.CreateAttribute("physxRigidBody:solverVelocityIterationCount", Sdf.ValueTypeNames.Int).Set(8)
            if not peel:
                prim.CreateAttribute("physxRigidBody:enableSpeculativeCCD", Sdf.ValueTypeNames.Bool).Set(True)
            if not peel and str(prim.GetPath()).startswith("/World/Objects/food_segment_"):
                # Bound solver depenetration correction for the 12-25 g pieces; no body
                # pose/velocity commands are applied during execution.
                prim.CreateAttribute("physxRigidBody:maxDepenetrationVelocity", Sdf.ValueTypeNames.Float).Set(.5)
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(P["contact"])
            prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.)
    stage.GetRootLayer().Save()
    stage.Flatten().Export(str(out / "initial_flattened.usda"))
    sample = next(s for s in json.loads((ROOT / "motion_player/index.json").read_text())["samples"] if s["number"] == clip)
    if sample["sample_id"] != sample_id:raise ValueError(f"motion_player/index.json maps clip {clip} to {sample['sample_id']}; CLIPS table says {sample_id}")
    spec.update(number=clip, source_sample=sample, task_group=group, checker="food_peeling" if peel else "food_slicing", goals={},
                source_scene=str(source.relative_to(ROOT)), scope=SCOPE, robot_embodiment="four_axis_actuated_cartesian_tool_stage",
                tool_attachment="rigidly installed wrist blade; no human grasp/acquisition claim", fixture="fixed core clamp" if peel else "authored 0.90 m sorting board" + ("" if P["rail_dx"] is None else " and anti-roll channel"))
    write_json(out / "scene.json", spec)
    return spec, center


class FoodEnvironment:
    def __init__(self, args, app, stage, spec, center):
        import omni.physx
        from omni.physx.bindings._physx import SimulationEvent
        from pxr import PhysicsSchemaTools
        from isaacsim.core.api import World
        from isaacsim.core.prims import Articulation, RigidPrim

        self.args, self.app, self.stage, self.spec, self.center = args, app, stage, spec, center
        self.dt = 1 / 480
        self.time, self.counter = 0., 0
        self.trace, self.frames, self.events, self.break_events = [], [], [], []
        self.broken = set()
        self.label = "reset"
        self.persona_hold_s = 0.
        self.stationary_hold_run_s = 0.
        self.last_measured_joints = None
        self.peak_tool_contact_N = 0.
        self.first_contact_time = None
        self.actions_processed = []
        self.recoveries = []
        self.world = World(physics_dt=self.dt, rendering_dt=self.dt, physics_prim_path="/World/Physics", device="cpu")
        self.robot = self.world.scene.add(Articulation("/World/ToolRobot", name="tool_robot"))
        self.names = [n for n in spec["objects"] if n not in ("knife", "cutting_board")]
        self.body = self.world.scene.add(RigidPrim([spec["objects"][n]["path"] for n in self.names], name="food", reset_xform_properties=False,
                            track_contact_forces=True, contact_filter_prim_paths_expr=[["/World/ToolRobot/wrist"] for _ in self.names], max_contact_count=16384))

        def on_event(event):
            if event.type == int(SimulationEvent.JOINT_BREAK):
                path = str(PhysicsSchemaTools.decodeSdfPath(*event.payload["jointPath"]))
                self.broken.add(path)
                entry=dict(t=self.time,path=path,phase=self.label,source='PhysX_JOINT_BREAK_event')
                if hasattr(self,'joint_names'):
                    entry['measured_tool_position_m']=(self.center+ROBOT_HOME[:3]+self.robot.get_joint_positions()[0][:3]).tolist()
                self.break_events.append(entry)
                if self.first_contact_time is None:self.first_contact_time=self.time

        self.subscription = omni.physx.get_physx_interface().get_simulation_event_stream_v2().create_subscription_to_pop(on_event)
        self.world.reset()
        self.joint_names = list(self.robot.dof_names)
        self.command = ROBOT_HOME.copy()
        # Initialization only; every post-reset action uses physical joint drives.
        self.robot.set_joint_positions((self.command-ROBOT_HOME)[None])
        self.robot.set_joint_velocities(np.zeros((1, 4), np.float32))
        self.robot.set_joint_position_targets((self.command-ROBOT_HOME)[None])
        self.sim = omni.physx.get_physx_simulation_interface()
        self.move(self.command, .8, "initial_settle")
        self.initial = copy.deepcopy(self.frames[-1])
        self.initial_broken = list(self.broken)

    @property
    def group(self):return clip_group(self.args.clip)
    @property
    def peel(self):return self.group.startswith("peel_")
    @property
    def params(self):return GROUPS[self.group]

    def advance(self, q):
        self.robot.set_joint_position_targets((np.asarray(q, np.float32)-ROBOT_HOME)[None])
        self.sim.simulate(self.dt, self.time)
        self.sim.fetch_results()
        self.time += self.dt
        self.counter += 1
        force=np.linalg.norm(np.asarray(self.body.get_contact_force_matrix(dt=self.dt)),axis=-1)
        peak=float(force.max())
        self.peak_tool_contact_N=max(self.peak_tool_contact_N,peak)
        if peak>.01 and self.label!="initial_settle" and self.first_contact_time is None:self.first_contact_time=self.time
        measured=self.robot.get_joint_positions()[0]
        stable=self.last_measured_joints is not None and np.max(np.abs(measured[:3]-self.last_measured_joints[:3]))/self.dt<.001 and abs(measured[3]-self.last_measured_joints[3])/self.dt<.01
        if self.label=="hold" and self.first_contact_time is None and stable:
            self.stationary_hold_run_s+=self.dt
            self.persona_hold_s=max(self.persona_hold_s,self.stationary_hold_run_s)
        else:self.stationary_hold_run_s=0.
        self.last_measured_joints=measured.copy()
        if self.counter % 8 == 0:
            # Fetch event stream without advancing physics a second time.
            self.sim.get_simulation_event_stream_v2().pump() if hasattr(self.sim, "get_simulation_event_stream_v2") else None
            self.sample()

    def sample(self):
        from scipy.spatial.transform import Rotation
        from task_material_metrics import slice_components
        from interaction_scoring import signal

        positions, quaternions = self.body.get_world_poses()
        velocities = self.body.get_velocities()
        contact = np.linalg.norm(np.asarray(self.body.get_contact_force_matrix(dt=self.dt)), axis=-1).sum(axis=1)
        assert np.isfinite(np.r_[positions.ravel(), quaternions.ravel(), velocities.ravel(), contact]).all()
        objects = {n: dict(position=np.asarray(p).tolist(), quaternion_wxyz=np.asarray(q).tolist(), velocity=np.asarray(v).tolist(), tool_contact_N=float(f))
                   for n, p, q, v, f in zip(self.names, positions, quaternions, velocities, contact)}
        if max(contact, default=0) > .01 and self.label != "initial_settle" and self.first_contact_time is None:
            self.first_contact_time = self.time
        if self.peel:
            core = np.array(objects["food_core"]["position"])
            eligible = []
            for bond in self.spec["material_bonds"]:
                n = bond["objects"][1]
                initial = np.array(self.spec["objects"][n]["initial_position"]) - self.center
                measured = np.array(objects[n]["position"]) - core
                # Both physical bond break and actual geometric displacement are required.
                if bond["path"] in self.broken and np.linalg.norm(measured-initial) >= .01:
                    eligible.append(n)
            peeled = len(eligible)/16
            core_in_fixture = np.linalg.norm(core-self.center) < .01
            retained = float(core_in_fixture)
            measurements = {"peeled_fraction": signal(peeled, "1"), "retained_fraction": signal(retained, "1")}
            material = dict(peeled_fraction=peeled, detached_skin_ids=eligible, retained_fraction=retained)
        else:
            topology = slice_components(self.spec, self.broken)
            # Conservative world-axis separation of bounding boxes containing
            # measured oriented pieces (cylinders or boxes). Positive gap certifies separation;
            # overlap is never treated as proof of separation.
            boxes = {}
            for n in self.names:
                q = objects[n]["quaternion_wxyz"]
                r = Rotation.from_quat([*q[1:], q[0]]).as_matrix()
                boxes[n] = (np.array(objects[n]["position"]), r)
            centers=np.array([boxes[n][0] for n in self.names])
            extents=np.array([support_extents(self.group,boxes[n][1]) for n in self.names])
            pair_gaps=np.maximum(0.,(np.abs(centers[:,None]-centers[None,:])-extents[:,None]-extents[None,:]).max(axis=2))
            indexes={n:i for i,n in enumerate(self.names)}
            def box_gap(a,b):return float(pair_gaps[indexes[a],indexes[b]])
            components = {}
            for component in topology["components"]:
                others = [n for n in self.names if n not in component]
                gap = min([box_gap(a,b) for a in component for b in others], default=0.)
                components["+".join(sorted(component))] = dict(thickness_m=self.params["thickness"]*len(component), gap_m=gap)
            retained = sum(.52 < objects[n]["position"][0] < .88 and -.38 < objects[n]["position"][1] < .52 and .79 < objects[n]["position"][2] < .98 for n in self.names)/len(self.names)
            material = dict(components=components, uncut_fraction=topology["uncut_fraction"], retained_fraction=retained)
            measurements = {"cut_state": signal(material, "1")}
        row = dict(t=self.time, phase=self.label, joint_positions_rad=self.robot.get_joint_positions()[0].tolist(), objects=objects,
                   broken_joint_paths=sorted(self.broken), material=material, contact_max_N=float(max(contact, default=0.)))
        self.trace.append(row)
        self.frames.append(dict(t=self.time, measurements=measurements))
        return row

    def move(self, q, seconds, label):
        self.label = label
        start = self.command.copy()
        target = np.asarray(q, dtype=np.float32)
        for i in range(max(1, round(seconds/self.dt))):
            w=min(1., (i+1)*self.dt/seconds);w=w*w*(3-2*w)
            self.advance(start*(1-w)+target*w)
        self.command=target.copy()

    def observe(self):
        r=self.trace[-1];noun=self.params["noun"]
        decisions_used=len(self.planner.decisions) if hasattr(self,'planner') else 0
        return dict(time_s=self.time, clip_id=self.args.clip, task=self.spec["task_group"], scope=SCOPE,
                    episode_sim_budget_s=episode_seconds(self.args.clip),remaining_sim_seconds=max(0.,episode_seconds(self.args.clip)-self.time),
                    remaining_model_decisions=self.args.max_decisions-decisions_used,remaining_actions=65-len(self.events),
                    primitive_nominal_cost_seconds={"peel_strip":3.4,"cut_seam":dict(no_wedge=2.7,with_wedge=3.6),"separate_slice":6.1 if self.params.get("spread","push")=="push" else dict(flat_piece=6.1,upright_piece=9.2),"hold_or_observe":"requested duration_s"},
                    motion_speed_contract="Motion skill time equals nominal cost / speed_scale; hold and observe use duration_s.",
                    material=r["material"], broken_joint_count=len(self.broken), remaining_targets=self.remaining(),
                    robot_joint_positions=r["joint_positions_rad"], qualifying_persona_hold_s=self.persona_hold_s,
                    first_tool_contact_time_s=self.first_contact_time, executed_target_order=self.actions_processed,
                    preferred_separation_order=[f'food_segment_{i:02d}' for i in self.params["order"]],
                    last_tool_contact_N=r["contact_max_N"], finished_task_checker=self.check()["outcome"],
                    persona=dict(id=self.args.persona, source="designed_explicit_preference_not_source_identity",
                                 instruction=(f"Pause at least 2 seconds before the first food contact; process peel strips in increasing index order, or cut {noun} from low Y to high Y." if self.args.persona=="A" else
                                 f"Do not deliberately pause before first food contact; process peel strips in decreasing index order, or cut {noun} from high Y to low Y.")))

    def remaining(self):
        if self.peel:
            detached=set(self.trace[-1]["material"]["detached_skin_ids"])
            return [n for n in self.names if n.startswith("peel_strip_") and n not in detached]
        seams=[f"seam_{i:02d}" for i,b in enumerate(self.spec["material_bonds"]) if b["path"] not in self.broken]
        if seams:return seams
        return [name for name,piece in self.trace[-1]['material']['components'].items() if '+' not in name and piece['gap_m']<.001]

    def check(self):
        from interaction_scoring import score
        config=json.loads((ROOT / "success_check/configs/task_configs/actionsense" / (self.spec["source_sample"]["sample_id"]+".json")).read_text())
        result, bound, data=score(self.spec, config, self.initial if hasattr(self,"initial") else self.frames[0], self.frames)
        return result

    def execute(self, action):
        skill=action["skill"]
        if skill=="done":return dict(status="success",finished=True,task_checker=self.check())
        if skill in ("observe","hold"):
            duration=float(action["duration_s"])
            self.move(self.command,duration,skill)
            return dict(status="success",qualifying_persona_hold_s=self.persona_hold_s)
        target=action["target"]
        valid_spread=not self.peel and skill=="separate_slice" and len(self.broken)==len(self.spec["material_bonds"]) and target in self.names
        if target not in self.remaining() and not valid_spread:return dict(status="failed",reason="Target absent or already processed; inspect remaining_targets")
        if skill not in ("peel_strip","cut_seam","separate_slice"):return dict(status="failed",reason="Unknown tool skill")
        speed=float(action["speed_scale"])
        before=len(self.broken)
        if self.peel and skill=="peel_strip":
            index=int(target.rsplit("_",1)[1]);angle=index*2*math.pi/16
            wrist=(angle+math.pi)%(2*math.pi)-math.pi
            radial=np.array([math.sin(angle),0,math.cos(angle)])
            # Travel away from food before wrist/index changes.
            q=self.command.copy();q[1]=-.15
            self.move(q,.5/speed,"peel_retract")
            q=np.r_[radial*self.params["peel_radius"],wrist];q[1]=-.10
            self.move(q,.7/speed,"peel_align_"+target)
            q[1]=.115
            self.move(q,1.5/speed,"peel_contact_"+target)
            q[1]=-.15
            self.move(q,.7/speed,"peel_retract")
        elif not self.peel and skill=="cut_seam":
            index=int(target.rsplit("_",1)[1])
            bond=self.spec['material_bonds'][index]
            points=[np.array(self.trace[-1]['objects'][name]['position']) for name in bond['objects']]
            middle=(points[0]+points[1])/2-self.center
            q=self.command.copy();q[2]=.10
            self.move(q,.4/speed,"cut_retract")
            q=np.array([middle[0],middle[1],.10,0.]);self.move(q,.4/speed,"cut_align_"+target)
            q[2]=-.008;self.move(q,1.4/speed,"cut_contact_"+target)
            if bond["path"] not in self.broken:
                # A force-limited blunt blade can press two rigid slices equally;
                # a short physical lateral wedge stroke creates differential load.
                q[1]+=.003;self.move(q,.45/speed,"cut_contact_"+target)
                q[1]-=.006;self.move(q,.45/speed,"cut_contact_"+target)
            q[2]=.10;self.move(q,.5/speed,"cut_retract")
        elif not self.peel and skill=="separate_slice":
            if self.params.get("spread","push")=="topple":return self.separate_topple(target,speed)  # batch-B groups; below = frozen batch-A push path
            from scipy.spatial.transform import Rotation
            index=int(target.rsplit('_',1)[1]);obj=self.trace[-1]['objects'][target]
            pos=np.array(obj['position']);quat=obj['quaternion_wxyz']
            rot=Rotation.from_quat([*quat[1:],quat[0]]).as_matrix()
            extent=float(support_extents(self.group,rot)[1])
            desired=self.params["slot0"]+index*self.params["pitch"]
            sign=1 if desired>pos[1] else -1
            desired=self.seek_free_interval(target,desired,sign)
            q=self.command.copy();q[2]=.12;self.move(q,.4/speed,'spread_retract')
            if desired is None:return self.separation_result(target)  # seek_free_interval: clear on both sides, the blade stays up
            q=np.array([pos[0]-self.center[0],pos[1]-self.center[1]-sign*(extent+.003),.12,0.])
            self.move(q,.5/speed,'spread_align_'+target)
            # Start above this particular piece's measured bottom. For a
            # stacked upper slice this avoids pushing the lower slice too.
            bottom=max(.8245,float(pos[2]-support_extents(self.group,rot)[2]+.001))
            q[2]=bottom+.0175-self.center[2]
            self.move(q,.7/speed,'spread_insert_'+target)
            start=q.copy();seconds=4./speed;self.label='spread_contact_'+target
            for step in range(round(seconds/self.dt)):
                live=self.trace[-1]['objects'][target];quat=live['quaternion_wxyz']
                live_rot=Rotation.from_quat([*quat[1:],quat[0]]).as_matrix()
                live_extent=support_extents(self.group,live_rot)
                w=min(1.,(step+1)*self.dt/seconds);w=w*w*(3-2*w)
                goal=start.copy()
                goal[1]=start[1]+w*(desired-self.center[1]-sign*(live_extent[1]+.003)-start[1])
                goal[2]=max(.8245,float(live['position'][2]-live_extent[2]+.001))+.0175-self.center[2]
                # Physical position targets follow measured geometry with a
                # bounded tool velocity; food receives no state commands.
                q+=np.clip(goal-q,-.18*self.dt,.18*self.dt)
                self.advance(q)
            self.command=q.copy()
            q[2]=.12;self.move(q,.5/speed,'spread_retract')
            return self.separation_result(target)
        else:return dict(status="failed",reason="Skill does not apply to this task")
        if len(self.broken)>before:self.actions_processed.append(target)
        return dict(status="success" if len(self.broken)>before else "failed", newly_broken_joints=len(self.broken)-before, remaining_targets=self.remaining(), material=self.trace[-1]["material"])

    def separation_result(self,target):
        gap=self.trace[-1]['material']['components'].get(target,{}).get('gap_m',0.)
        return dict(status='success' if gap>=.001 else 'failed',measured_gap_m=gap,remaining_targets=self.remaining())

    def spread_pose(self,name):
        """Live centre, rotation and world support extents of one piece."""
        from scipy.spatial.transform import Rotation
        o=self.trace[-1]['objects'][name];w=o['quaternion_wxyz'];r=Rotation.from_quat([*w[1:],w[0]]).as_matrix()
        return np.array(o['position']),r,support_extents(self.group,r)

    def seek_free_interval(self,target,desired,sign,sorted_only=True):
        """Recovery: the slide to the indexed slot would shove the piece ahead into contact and leave it there, so the two never open a gap. Separation needs
        measured gaps, not index order, so in that state the target never slides past the free interval it is in. Returns where the sweep should end:
        - outcome 'move': just clear of the piece behind (or the piece it lies on or against), when the target has under SEEK_CLEARANCE behind and the interval to the piece ahead has room. It stops SEEK_MARGIN
          clear, or at the middle of a narrower interval. A longer sweep carries the blade further: in the 162 B and 172 B replays a sweep to the middle reached 07 on the rail and tipped it to under 1 mm beside 09;
        - outcome 'clear', returns None: at least SEEK_CLEARANCE on both sides already, nothing to do and the blade stays up. A retry from the stop lands here, so it cannot shrink the gap ahead;
        - outcome 'no_room': the target's own y. The blade comes down as usual, and reports a stall as usual, but the sweep has zero length.
        Every such call is logged. The indexed slot comes back only when the slide is free or the gate below does not apply.
        Push path (sorted_only): only when the piece ahead already sits at its own slot, since reference runs do shove unsorted pieces (162 B, 172 B: 09 and 08).
        Topple path: for any piece ahead, since the shipped slot tables leave every reference slide free (109 A attempt 3516769: 02, 00, 03)."""
        pos,_,ext=self.spread_pose(target);front=pos[1]+sign*ext[1];back=pos[1]-sign*ext[1];ahead=[];rear=None
        for name in self.names:
            if name==target:continue
            p,_,e=self.spread_pose(name)
            if abs(p[0]-pos[0])>=e[0]+ext[0] or p[2]-e[2]>=pos[2]+ext[2]:continue  # beside the channel lane or resting wholly above the target
            near,far=p[1]-sign*e[1],p[1]+sign*e[1]
            if sign*(near-front)>=-SEEK_CLEARANCE:  # wholly ahead, or touching ahead with a bounding-box overlap under the checker's threshold
                if sign*(near-(desired+sign*ext[1]))<0:ahead.append((sign*(near-front),near,name,p[1]))
            elif rear is None or sign*(far-rear)>0:rear=far  # behind, or lying on or against the target: it must clear this far face, whichever centre is further along
        if not ahead:return desired
        _,near,name,y=min(ahead,key=lambda a:a[0])
        if sorted_only and abs(y-(self.params["slot0"]+int(name.rsplit('_',1)[1])*self.params["pitch"]))>SLOT_TOL:return desired
        behind_clear=rear is None or sign*(back-rear)>=SEEK_CLEARANCE;ahead_clear=sign*(near-front)>=SEEK_CLEARANCE
        room=None if rear is None else sign*(near-rear)-2*ext[1]  # free space left over by the target anywhere in the interval
        if behind_clear and ahead_clear:outcome='clear'
        elif not behind_clear and room>=2*SEEK_CLEARANCE:outcome='move'
        else:outcome='no_room'
        goal=float(rear+sign*(ext[1]+min(SEEK_MARGIN,room/2))) if outcome=='move' else float(pos[1])
        self.recoveries.append(dict(t=self.time,target=target,kind='seek_free_interval',outcome=outcome,indexed_slot_y_m=float(desired),piece_ahead=name,goal_y_m=goal))
        if outcome=='clear':return None
        return goal+sign*BLADE_STANDOFF if outcome=='move' else goal

    def blade_floor(self,target,q):
        """Measured top of the highest other piece under the blade at command q, or None when the blade column over the board is clear."""
        x,y=q[0]+self.center[0],q[1]+self.center[1];half=self.params["blade"]
        tops=[float(p[2]+e[2]) for name in self.names if name!=target for p,_,e in [self.spread_pose(name)]
              if abs(p[0]-x)<e[0]+half[0]/2 and abs(p[1]-y)<e[1]+half[1]/2]
        return max(tops,default=None)

    def ride_height(self,target,q,sign):
        """Topple-path recovery: blade bottom height that clears the piece under the blade and still meets the target's rim, or None.
        109 A, 114 A: 01 leans on the edge of 02 with its blade-side rim raised 5.5 mm above 02's top. The bottom of the tilted piece is its far rim, so
        the measured-height insertion stalls on 02, but the raised rim can be pushed by a blade riding just above 02."""
        floor=self.blade_floor(target,q)
        if floor is None:return None
        pos,rot,_=self.spread_pose(target);world=pos+collider_points(self.group)@rot.T
        side=world[np.abs(world[:,1]-(world[:,1].min() if sign>0 else world[:,1].max()))<=.004]  # blade side: opposite the slide direction
        bottom=floor+RIDE_CLEARANCE
        return bottom if float(side[:,2].max())>=bottom+RIDE_ENGAGEMENT else None

    def separate_topple(self,target,speed):
        """spread="topple" separate_slice. A 4 mm blade cannot enter a 0.5 mm bond gap: the push path lands on the neighbour's top and
        its 20 N friction drag topples thin tall chains (r1/r2 109, 105). An upright target is instead gripped on its own top and tipped
        outward about its outer bottom edge into measured free space, then pushed flat at board level; a blade that stalls on another
        piece never sweeps. Persona scoring reads bond-break events and cut strokes only; nothing here touches them."""
        index=int(target.rsplit('_',1)[1]);desired=self.params["slot0"]+index*self.params["pitch"];c=self.center
        pos,rot,ext=self.spread_pose(target);sign=1 if desired>pos[1] else -1
        others=[(p[1]-e[1],p[1]+e[1]) for n in self.names if n!=target for p,_,e in [self.spread_pose(n)]]
        def clearance(lo,hi):return min([l-hi if l>=hi else lo-h if h<=lo else -1. for l,h in others]+[1.])  # free margin of a y interval, -1 when another piece overlaps it
        q=self.command.copy();q[2]=.12;self.move(q,.4/speed,'spread_retract')
        toppled=None
        if abs(rot[2,1])<.5:  # upright: piece normal (local Y) still near horizontal
            face=pos[1]+sign*ext[1];zone=(face,face+2*ext[2]) if sign>0 else (face-2*ext[2],face)  # flat footprint after tipping about the outer bottom edge
            if clearance(*zone)>=.005:
                q=np.array([pos[0]-c[0],pos[1]-c[1],.12,0.]);self.move(q,.5/speed,'spread_align_'+target)  # over the target's own top: 4 mm blade inside a 9.5 mm rim
                q[2]=pos[2]+ext[2]-.001+.0175-c[2];self.move(q,.7/speed,'spread_insert_'+target)  # 1 mm into the top; the drive caps at 20 N, friction grips the top
                q[1]+=sign*2*ext[2];self.move(q,1.5/speed,'spread_topple_'+target)  # drag the top one piece height outward at fixed z: tips past 7-18 deg, falls into the zone
                q[2]=.12;self.move(q,.4/speed,'spread_retract')
                pos,rot,ext=self.spread_pose(target);toppled=bool(abs(rot[2,1])>=.85)
        blocked=False
        desired=self.seek_free_interval(target,desired,sign,sorted_only=False) if abs(desired-pos[1])>SLOT_TOL else None  # within SLOT_TOL: left where it landed
        if desired is not None:
            q=np.array([pos[0]-c[0],pos[1]-c[1]-sign*(ext[1]+.003),.12,0.]);self.move(q,.5/speed,'spread_align_'+target)
            bottom=max(.8245,float(pos[2]-ext[2]+.001));q[2]=bottom+.0175-c[2];self.move(q,.7/speed,'spread_insert_'+target)
            blocked=bool(self.trace[-1]['joint_positions_rad'][2]+ROBOT_HOME[2]+c[2]-.0175-bottom>.006)  # blade bottom stalled on another piece
            ride=self.ride_height(target,q,sign) if blocked else None
            if ride is not None:
                q[2]=ride+.0175-c[2];self.move(q,.3/speed,'spread_ride_'+target)
                self.recoveries.append(dict(t=self.time,target=target,kind='ride_over',blade_bottom_z_m=float(ride)))
            if not blocked or ride is not None:
                start=q.copy();seconds=4./speed;self.label='spread_contact_'+target
                for step in range(round(seconds/self.dt)):
                    live,live_rot,live_extent=self.spread_pose(target)
                    w=min(1.,(step+1)*self.dt/seconds);w=w*w*(3-2*w)
                    goal=start.copy()
                    goal[1]=start[1]+w*(desired-c[1]-sign*(live_extent[1]+.003)-start[1])
                    goal[2]=max(.8245,float(live[2]-live_extent[2]+.001))+.0175-c[2]
                    if ride is not None:
                        floor=self.blade_floor(target,q)  # stays clear of the piece it rides over, then follows the target down to board level
                        if floor is not None:goal[2]=max(goal[2],floor+RIDE_CLEARANCE+.0175-c[2])
                    q+=np.clip(goal-q,-.18*self.dt,.18*self.dt)
                    self.advance(q)
                self.command=q.copy()
            q[2]=.12;self.move(q,.5/speed,'spread_retract')
        gap=self.trace[-1]['material']['components'].get(target,{}).get('gap_m',0.)
        return dict(status='success' if gap>=.001 else 'failed',measured_gap_m=gap,remaining_targets=self.remaining(),toppled=toppled,insert_blocked=blocked)

    def record(self, events):
        self.events=events
        write_json(self.args.out/"execution_events.json",events)

    def persona_check(self):
        # Order is derived solely from actual physical bond-break events.
        groups={}
        for event in self.break_events:
            if '/MaterialBonds/' not in event['path']:continue
            name=event['path'].rsplit('/',1)[1]
            index=int(name.rsplit('_',1)[1]) if self.peel else int(name.split('__')[0].rsplit('_',1)[1])
            groups.setdefault(event['t'],[]).append(index)
        unique=[]
        for _,ids in sorted(groups.items()):unique.extend(sorted(ids,reverse=self.args.persona=='B'))
        order=unique==sorted(unique,reverse=self.args.persona=="B")
        cut_positions=[]
        if not self.peel:
            # A cut may propagate into a neighboring material bond. Score the
            # measured location of actual irreversible cutting strokes, not the
            # order in which PhysX delivers adjacent fracture callbacks.
            strokes={}
            for event in self.break_events:
                if event['phase'].startswith('cut_contact_') and event.get('measured_tool_position_m'):
                    strokes.setdefault(event['phase'],[]).append(event['measured_tool_position_m'][1])
            cut_positions=[float(np.mean(v)) for v in strokes.values()]
            delta=np.diff(cut_positions)
            order=bool(len(cut_positions)>0 and (np.all(delta>=-.001) if self.args.persona=='A' else np.all(delta<=.001)))
        hold=self.persona_hold_s>=1.98 if self.args.persona=="A" else self.persona_hold_s<.25
        passed=self.check()["outcome"]=="PASS" and order and hold and len(unique)>0
        return dict(outcome="PASS" if passed else "FAIL", source="designed_explicit_preference_not_source_identity", hold_s=self.persona_hold_s, order=unique, measured_cut_stroke_y_m=cut_positions,
                    order_evidence=f'Skin: PhysX joint-break indices. {self.params["noun"].capitalize()}: measured blade Y at irreversible fracture strokes; adjacent fracture propagation is not a separate commanded cut.',order_pass=order,hold_pass=hold)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--clip",type=int,choices=sorted(CLIPS),required=True)
    parser.add_argument("--mode",choices=["reference","no-action","wrong-action","wrong-persona","astra"],required=True)
    parser.add_argument("--persona",choices=["A","B"],default="A")
    parser.add_argument("--planner-spool",type=Path)
    parser.add_argument("--max-decisions",type=int,default=15)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args();args.out=args.out.resolve();args.out.mkdir(parents=True,exist_ok=False)
    (args.out/"driver_snapshot.py").write_bytes(SOURCE_BYTES)
    (args.out/"registry_snapshot.py").write_bytes(REGISTRY_BYTES)
    from isaacsim import SimulationApp
    app=SimulationApp(dict(headless=True,multi_gpu=False,active_gpu=int(os.getenv("ISAAC_GPU_INDEX","1")),physics_gpu=int(os.getenv("ISAAC_GPU_INDEX","1")),limit_cpu_threads=8,create_new_stage=False,
                           extra_args=["--/app/vulkan=true","--/renderer/multiGpu/enabled=false","--/renderer/asyncInit=false"]))
    report=dict(component_implementation='b05_components_v1',parameters={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},scope=SCOPE,
                status="FAIL",object_pose_updates_after_reset=0,manual_joint_breaks=0,food_external_forces=0,
                source_code_sha256=hashlib.sha256(SOURCE_BYTES).hexdigest(),
                source_registry_sha256=hashlib.sha256(REGISTRY_BYTES).hexdigest())
    env=None;planner=None
    try:
        import omni.usd
        from pxr import Usd
        path=args.out/"initial.usda"
        stage=Usd.Stage.CreateNew(str(path));spec,center=build_scene(stage,args.clip,args.out)
        ctx=omni.usd.get_context();ctx.open_stage(str(path));stage=ctx.get_stage()
        for _ in range(8):app.update()
        env=FoodEnvironment(args,app,stage,spec,center)
        report["initial_broken_joints"]=env.initial_broken
        if env.initial_broken:raise RuntimeError("Food broke during initial settling; invalid episode")
        if args.mode=="astra":
            from v2d_autonomous_policy import AutonomousPlanner,schema,run_loop
            if not args.planner_spool:raise ValueError("--planner-spool required")
            skills=["observe","hold","done","peel_strip"] if env.peel else ['observe','hold','done','cut_seam','separate_slice']
            targets=env.remaining()+([] if env.peel else list(env.names))
            from component_source_context import load_context, attach_context
            source_bundle = load_context(ROOT, args.clip)
            task=dict(key=f'v2d_clip{args.clip}_food_components',clip_id=args.clip,instruction=spec["source_sample"]["action"],scope=SCOPE,robot_embodiment=spec["robot_embodiment"],
                      persona=env.observe()["persona"],skill_contract=f"Select individual remaining strip/seam targets. After all {env.params['noun']} bonds are cut, use separate_slice on remaining food_segment targets to achieve the physical gap. Process all {env.params['pieces']} slice targets once in observation preferred_separation_order, including temporarily separated pieces; then retry remaining_targets if needed. This avoids disturbing an already sorted neighbor; subsequent spreading order is not the persona material-processing order. Tool moves use joint drives and physical contact. Check measured outcomes; retry/replan if failed. hold before processing implements the persona pause. done ends the episode.",
                      success_criteria=json.loads((ROOT/"success_check/configs/task_group_configs/actionsense"/(spec["task_group"]+".json")).read_text()))
            task = attach_context(task, source_bundle)
            report['component_implementation'] = 'b05_components_v1'
            planner=AutonomousPlanner(args.planner_spool,task,schema(skills,["food"],targets),max_decisions=args.max_decisions)
            env.planner=planner
            report["loop"]=run_loop(env,planner,max_actions=65,max_sim_seconds=episode_seconds(args.clip))
            report["astra_decisions"]=planner.decisions
        elif args.mode in ("reference","wrong-persona"):
            execution_persona=args.persona if args.mode=='reference' else ('B' if args.persona=='A' else 'A')
            if execution_persona=="A":env.execute(dict(skill="hold",duration_s=2.1))
            targets=env.remaining()
            if execution_persona=="B":targets=targets[::-1]
            for target in targets:
                result=env.execute(dict(skill="peel_strip" if env.peel else "cut_seam",target=target,speed_scale=1.))
                env.events.append(dict(action=target,result=result));print("FOOD_ACTION",target,json.dumps(result),flush=True)
            if not env.peel:
                spread_order=[f'food_segment_{i:02d}' for i in env.params["order"]]
                for pass_index in range(2):
                    for target in spread_order:
                        if len(env.broken)==len(spec['material_bonds']) and (pass_index==0 or target in env.remaining()):
                            result=env.execute(dict(skill='separate_slice',target=target,speed_scale=1.))
                            env.events.append(dict(action=target,result=result));print('FOOD_SEPARATE',target,json.dumps(result),flush=True)
        elif args.mode=="wrong-action":
            # Same-length physical motion away from food. No material commands.
            for _ in range(4):
                env.move([.20,-.13,.15,0.],.5,"wrong_action_air_sweep")
                env.move([.22,.13,.15,0.],.5,"wrong_action_air_sweep")
        env.move(env.command,1.,"completion_window")
        max_speed=max(float(np.linalg.norm(o["velocity"][:3])) for row in env.trace for o in row["objects"].values())
        max_distance=max(float(np.linalg.norm(np.asarray(o["position"])-env.center)) for row in env.trace for o in row["objects"].values())
        physics_health=dict(max_food_linear_speed_m_s=max_speed,max_food_distance_from_initial_center_m=max_distance,runaway_dynamics=max_speed>20. or max_distance>5.)
        report.update(status="EXECUTED",physics_validation="FAIL_RUNAWAY_DYNAMICS" if physics_health["runaway_dynamics"] else "PASS",physics_health=physics_health,task_checker=env.check(),persona_checker=env.persona_check(),
                      final_material=env.trace[-1]["material"],joint_break_count=len(env.broken),
                      max_tool_contact_N=env.peak_tool_contact_N,joint_names=env.joint_names,joint_units=["m","m","m","rad"],
                      source_sample=spec["source_sample"],robot_embodiment=spec["robot_embodiment"],fixture=spec["fixture"],
                      final_sim_seconds=env.time)
    except Exception as exc:
        report.update(error=repr(exc),traceback=traceback.format_exc());print(report["traceback"],flush=True)
        if isinstance(exc,RuntimeError) and str(exc)=='Astra decision budget exhausted; no scripted fallback':
            report.update(status='EXECUTED',termination_reason='decision_limit',loop=dict(status='decision_limit',events=env.events))
    finally:
        if planner is not None:
            report['astra_decisions']=planner.decisions
            planner.close("failed" if report.get("error") else "completed")
        if env is not None:
            report["separation_recoveries"]=env.recoveries
            if env.peel:
                report["strip_core_collision"]=bool(env.params.get("strip_core_collision"))
                report["strip_core_approach"]=strip_core_approach(env.trace,env.group)
            for name,data in [("trace.json",env.trace),("measurements.json",env.frames),("joint_break_events.json",env.break_events),("execution_events.json",env.events)]:write_json(args.out/name,data)
            # A model decision cap is an executed trial, not missing evidence.
            # Save the actual terminal state even when run_loop raises; do not
            # move the robot or add a completion window after that exception.
            if 'task_checker' not in report and env.trace:
                try:
                    max_speed=max(float(np.linalg.norm(o['velocity'][:3])) for row in env.trace for o in row['objects'].values())
                    max_distance=max(float(np.linalg.norm(np.asarray(o['position'])-env.center)) for row in env.trace for o in row['objects'].values())
                    runaway=max_speed>20. or max_distance>5.
                    report.update(physics_validation='FAIL_RUNAWAY_DYNAMICS' if runaway else 'PASS',
                        physics_health=dict(max_food_linear_speed_m_s=max_speed,max_food_distance_from_initial_center_m=max_distance,runaway_dynamics=runaway),
                        task_checker=env.check(),persona_checker=env.persona_check(),final_material=env.trace[-1]['material'],
                        joint_break_count=len(env.broken),max_tool_contact_N=env.peak_tool_contact_N,
                        joint_names=env.joint_names,joint_units=['m','m','m','rad'],source_sample=env.spec['source_sample'],
                        robot_embodiment=env.spec['robot_embodiment'],fixture=env.spec['fixture'],final_sim_seconds=env.time)
                except Exception as scoring_exc:
                    report['terminal_scoring_error']=repr(scoring_exc)
        write_json(args.out/"verification.json",report)
        print("FOOD_RESULT",json.dumps(report),flush=True)
        app.close()
    return 1 if report.get("error") else 0


if __name__=="__main__":raise SystemExit(main())
