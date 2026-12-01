"""Isaac Sim 6.0 backend: PhysX contact dynamics for the benchmark environment.

Import only after `SimulationApp` has started. The task folder's own
`isaac_task.PersonalizedTask` adapter reads object state (including garment
fold angles and hanger contacts), so physics-side state matches the native
evaluators exactly.
"""
import json
import math
import re

import numpy as np
import omni.usd
from isaacsim.core.experimental.prims import RigidPrim
from isaacsim.core.simulation_manager import SimulationManager
from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics

from ..backends.kinematic import LIFT_TABLE_SPEED_MPS
from ..control.motion import matrix_pose, object_matrix
from ..kinematics import matrix_to_quat, pose_matrix
from .fixture_frames import fixture_motion_delta, measured_fixture_value, parent_motion
from .fixture_articulations import set_articulated_fixture
from .base_support import KinematicBaseSupport, world_anchor_paths, write_root_pose


def _np(value):
    return value.numpy() if hasattr(value, "numpy") else np.asarray(value)


class IsaacBackend:
    name = "isaac"
    physics = True
    scope = "runtime"

    def __init__(self, task, adapter, dt, render_every=0, render=None):
        self.task, self.adapter, self.dt = task, adapter, dt
        self.robot = adapter.robot
        self.joint_names = list(self.robot.dof_names)
        self.render_every, self.render = render_every, render
        stage = omni.usd.get_context().get_stage()
        self.base_support = KinematicBaseSupport(
            self.robot, world_anchor_paths(stage),
            permitted=task.key != "painter_speaker_volume" and not getattr(task.native, "FIXED_BASE", False))
        self.link_paths = {p.GetName(): str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath("/World/Robot"))
                           if p.HasAPI(UsdPhysics.RigidBodyAPI)}
        self.links = {}
        self.held = {}
        self.physical_grasps = {}
        self._replay_xforms = {}  # USD views of kinematic objects, for replay rendering (`pose`)
        self.steps = 0
        self.grasp_contacts = {}
        self._contact_subscription = None
        if any(c.get("physical_grasp", False) for c in task.config.get("objects", {}).values()):
            from omni.physx import get_physx_simulation_interface
            for cfg in task.config["objects"].values():
                if cfg.get("physical_grasp", False):
                    with Usd.EditContext(stage, stage.GetSessionLayer()):
                        report = PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(cfg["prim_path"]))
                        report.CreateThresholdAttr().Set(0.0)
            self._contact_subscription = get_physx_simulation_interface().subscribe_contact_report_events(self._record_grasp_contacts)
        self.base_command = None
        self._last_joint_targets = {}
        self._native_audit_active = False
        # Articulated fixtures must be positioned through their DOFs; PhysX
        # rejects RigidPrim transform writes to non-root articulation links.
        # Non-articulated adapters retain the existing rigid-link assist.
        self.fixture_joints = {}
        # Physics uses the scene-authored model even when a skill temporarily
        # overrides a planner handle. Parent corrections must be applied once.
        self.fixture_models = dict(task.fixtures)
        self.fixture_parent_authored = {}
        xforms = UsdGeom.XformCache()
        for name in task.config.get("fixtures", {}):
            joint = next(p for p in Usd.PrimRange(stage.GetPrimAtPath(task.config["fixtures"][name]["prim_path"]))
                         if p.IsA(UsdPhysics.Joint)
                         and [str(t) for t in UsdPhysics.Joint(p).GetBody1Rel().GetTargets()]
                         == [task.config["fixtures"][name]["link_path"]])
            self.fixture_joints[name] = joint
            parent = task.config["fixtures"][name].get("parent_fixture")
            if parent:
                prim = stage.GetPrimAtPath(task.config["fixtures"][parent]["link_path"])
                self.fixture_parent_authored[name] = np.asarray(xforms.GetLocalToWorldTransform(prim)).T
        self.reset_diagnostics()

    # ----------------------------------------------------------- diagnostics
    def reset_diagnostics(self):
        self.diag = {"base_position_error_m": [], "base_yaw_error_rad": [], "held_drift_m": [], "steps": 0}
        self.base_support.applied_steps = 0

    def diagnostics(self):
        """How closely physics followed the assisted commands during the episode."""
        out = {"physics_steps": self.diag["steps"], "base_support": self.base_support.disclosure(),
               "base_support_steps": self.base_support.applied_steps}
        for key in ("base_position_error_m", "base_yaw_error_rad", "held_drift_m"):
            values = np.asarray(self.diag[key], float)
            out[key] = {"max": float(values.max()) if len(values) else 0.0,
                        "p95": float(np.percentile(values, 95)) if len(values) else 0.0}
        return out

    def _measure(self):
        if self.base_command is not None and self.steps % 4 == 0:
            actual = self.base_pose()
            self.diag["base_position_error_m"].append(float(np.linalg.norm(actual[:3, 3] - self.base_command[:3, 3])))
            r = actual[:3, :3].T @ self.base_command[:3, :3]
            self.diag["base_yaw_error_rad"].append(abs(math.atan2(r[1, 0], r[0, 0])))
        for name, target in self.held.items():
            if target is not None:
                self.diag["held_drift_m"].append(float(np.linalg.norm(self.object_matrix(name)[:3, 3] - target[:3, 3])))
        self.diag["steps"] += 1

    def _link(self, name):
        if name not in self.links:
            self.links[name] = RigidPrim(self.link_paths[name])
        return self.links[name]

    # ---------------------------------------------------------------- episode
    def reset(self, object_state, joint_positions, base_matrix):
        self._native_audit_active = False
        self.grasp_contacts.clear()
        for name in list(self.physical_grasps):
            self._release_physical_grasp(name)
        self._lift_goal = self._lift_target = None
        try:
            self.adapter.reset(reset_objects=True)
        except TypeError:  # the shared-desk adapter always resets objects
            self.adapter.reset()
        if hasattr(self.adapter, "configure_episode"):
            self.adapter.configure_episode(object_state)
        for name, pose in object_state.items():
            if name not in self.task.config.get("objects", {}) and name not in self.fixture_joints:
                continue
            if name in self.fixture_joints:
                self.set_fixture(name, pose["joint_position"])  # the task adapters' reset skips fixtures
            else:
                self._set_object(name, pose)
        if self.task.config.get("objects", {}).get("tabletop", {}).get("kind") == "lift_table_top":
            # A previous episode's lift command stays on the drive: back to the authored height,
            # or the reset tabletop is driven away from its start pose during the episode.
            stage = omni.usd.get_context().get_stage()
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                UsdPhysics.DriveAPI(stage.GetPrimAtPath("/World/LiftTable/HeightJoint"),
                                    "linear").GetTargetPositionAttr().Set(0.0)
        self.set_base_pose(base_matrix)
        q = np.array([[joint_positions.get(n, 0.0) for n in self.joint_names]], dtype=np.float32)
        self.robot.set_dof_positions(q)
        self.robot.set_dof_velocities(np.zeros_like(q))
        self.robot.set_dof_position_targets(q)
        self._last_joint_targets = dict(joint_positions)
        self.held.clear()
        settle_steps = getattr(self.task.native, "BENCHMARK_SETTLE_STEPS", 10)
        if hasattr(self.adapter, "begin_benchmark_reset"):
            self.adapter.begin_benchmark_reset()
        for step in range(-settle_steps, 0):  # contacts settle before the episode clock starts
            if hasattr(self.adapter, "before_benchmark_settle"):
                self.adapter.before_benchmark_settle(step, self.dt)
            self._physics_step()
        self.steps = 0
        self.grasp_contacts.clear()
        self.reset_diagnostics()
        if hasattr(self.task.native, "record_episode_evidence"):
            self.adapter.record_step(0)
        if hasattr(self.adapter, "start_benchmark_audit"):
            self.adapter.start_benchmark_audit()
            self._native_audit_active = True

    def pose(self, state):
        """Put the scene in a recorded state (`replay.scene_state`) for rendering: fixtures first (a
        drawer carries what rests in it), then objects, garment folds, the base and every joint. One
        physics step brings the articulations' render state up to date; with zero velocities and joint
        targets at the positions, nothing moves measurably in it."""
        for name in list(self.physical_grasps):
            self._release_physical_grasp(name)
        self.grasp_contacts.clear()
        self.held.clear()
        objects = state["objects"]
        for name, pose in objects.items():
            if name in self.fixture_joints and "joint_position" in pose:
                self.set_fixture(name, pose["joint_position"])
        if state.get("table_surface_height_m") is not None:
            self.set_table_height(state["table_surface_height_m"])
        for name, pose in objects.items():
            if name not in self.fixture_joints and "position" in pose:
                self._set_object(name, pose)
                cfg = self.task.config["objects"][name]
                if cfg.get("kinematic", False):
                    # PhysX writes no kinematic body's pose back to USD (USD drives kinematic bodies), so the
                    # renderer would keep the participant at its start: author the pose on the USD prim too.
                    # A plain XformPrim, since RigidPrim's pose setters go to the physics view.
                    if name not in self._replay_xforms:
                        from isaacsim.core.experimental.prims import XformPrim
                        self._replay_xforms[name] = XformPrim(cfg["prim_path"])
                    self._replay_xforms[name].set_world_poses(positions=[pose["position"]],
                                                              orientations=[pose["orientation_wxyz"]])
            if pose.get("fold_angles_rad") and name in getattr(self.adapter, "garments", {}):
                garment = self.adapter.garments[name]
                values = np.array([[next((a for k, a in pose["fold_angles_rad"].items() if re.search(k, dof)), 0.0)
                                    for dof in garment.dof_names]], dtype=np.float32)
                garment.set_dof_positions(np.nan_to_num(values))
                garment.set_dof_velocities(np.zeros_like(values))
        if state.get("base_pose") is not None:
            self.set_base_pose(pose_matrix(state["base_pose"][:3], state["base_pose"][3:7]))
        if state.get("joint_positions"):
            q = np.array([[state["joint_positions"].get(n, 0.0) for n in self.joint_names]], dtype=np.float32)
            self.robot.set_dof_positions(q)
            self.robot.set_dof_velocities(np.zeros_like(q))
            self.robot.set_dof_position_targets(q)
        self._physics_step()

        # Recorded indicators are restored only by pose replay, never by reset,
        # actions, or scoring. This hook changes materials, not physical state.
        if "visual_state" in state and hasattr(self.task.native, "restore_replay_visual_state"):
            self.task.native.restore_replay_visual_state(self.adapter, state["visual_state"])

    def _set_object(self, name, pose):
        self._note_native_mutation("object_pose", object=name)
        cfg = self.task.config["objects"][name]
        articulated = {**getattr(self.adapter, "garments", {}), **getattr(self.adapter, "articulated", {})}
        if name in articulated:
            garment = articulated[name]
            garment.set_world_poses(positions=[pose["position"]], orientations=[pose["orientation_wxyz"]])
            garment.set_velocities(linear_velocities=[[0, 0, 0]], angular_velocities=[[0, 0, 0]])
        else:
            prim = self.adapter.objects[name]
            prim.set_world_poses(positions=[pose["position"]], orientations=[pose["orientation_wxyz"]])
            if cfg.get("movable", True) and not cfg.get("kinematic", False):
                # a kinematic participant (a person, a receiving hand) has no velocity to clear; PhysX rejects it
                prim.set_velocities(linear_velocities=[[0, 0, 0]], angular_velocities=[[0, 0, 0]])

    def time(self):
        return self.steps * self.dt

    def _physics_step(self):
        if self.base_support.before_step():
            self._note_native_mutation("kinematic_base_support")
        SimulationManager.step()
        if self.render_every and self.render and self.steps % self.render_every == 0:
            self.render()

    def step(self):
        native_recording = hasattr(self.task.native, "record_episode_evidence")
        # Pre-step work is optional for evidence tasks; a task whose fixtures author
        # scripted coupling (coupled_to_fixture) needs it inside the rollout: the
        # follower drive must track the leader every physics step, not only at reset.
        config = getattr(self.task, "config", None) or {}
        coupled = any(fixture.get("coupled_to_fixture")
                      for fixture in config.get("fixtures", {}).values())
        if native_recording or coupled or getattr(self.adapter, "needs_before_step", False):
            # Missing callbacks are a no-op, while errors in a supplied callback
            # must still stop the episode before advancing physics.
            before_step = getattr(self.adapter, "before_step", None)
            if before_step is not None:
                before_step(self.dt)
        self._advance_lift()
        self._physics_step()
        self.steps += 1
        if native_recording:
            self.adapter.record_step(self.dt, targets=self._last_joint_targets)
        self._measure()

    def native_evidence(self):
        """Native high-rate sensor samples, captured during actual PhysX steps."""
        if hasattr(self.adapter, "benchmark_evidence"):
            return self.adapter.benchmark_evidence()
        return getattr(self.adapter, "trace", [])

    def _note_native_mutation(self, kind, **details):
        if self._native_audit_active and hasattr(self.adapter, "benchmark_mutation"):
            self.adapter.benchmark_mutation(kind, **details)

    # ------------------------------------------------------------------ robot
    def set_joint_targets(self, targets):
        names = [n for n in targets if n in self.joint_names]
        if names:
            self._last_joint_targets.update({n: float(targets[n]) for n in names})
            self.robot.set_dof_position_targets([[float(targets[n]) for n in names]],
                                                dof_indices=[self.joint_names.index(n) for n in names])

    def joint_positions(self):
        return dict(zip(self.joint_names, _np(self.robot.get_dof_positions())[0].tolist()))

    def joint_velocities(self):
        return dict(zip(self.joint_names, _np(self.robot.get_dof_velocities())[0].tolist()))

    def set_base_pose(self, base_matrix):
        """Update assisted root command; floating roots retain it between base moves."""
        self._note_native_mutation("base_pose")
        m = np.asarray(base_matrix, float)
        self.base_command = m
        self.base_support.set_command(m)
        write_root_pose(self.robot, m)

    def configure_kinematic_base(self, enabled):
        self.base_support.configure(enabled)

    def base_assist_metadata(self):
        return self.base_support.disclosure()

    def base_pose(self):
        return self.link_pose("pelvis")

    def link_pose(self, link):
        p, q = self._link(link).get_world_poses()
        return pose_matrix(_np(p)[0], _np(q)[0])

    # ---------------------------------------------------------------- objects
    def object_matrix(self, name):
        p, q = self.adapter.objects[name].get_world_poses()
        return pose_matrix(_np(p)[0], _np(q)[0])

    def set_object_matrix(self, name, matrix):
        if name in self.physical_grasps:
            # The target is diagnostic only. PhysX owns the constrained object's state.
            self.held[name] = np.asarray(matrix, float)
            return
        self._set_object(name, matrix_pose(matrix))
        if name in self.held:
            self.held[name] = np.asarray(matrix, float)

    def _record_grasp_contacts(self, headers, contact_data):
        from pxr import PhysicsSchemaTools
        for header in headers:
            if header.num_contact_data == 0:
                continue
            paths = [str(PhysicsSchemaTools.intToSdfPath(actor)) for actor in (header.actor0, header.actor1)]
            impulse = sum(float(np.linalg.norm(np.asarray(row.impulse, float)))
                          for row in contact_data[header.contact_data_offset:
                                                  header.contact_data_offset + header.num_contact_data])
            for name, cfg in self.task.config["objects"].items():
                if cfg.get("physical_grasp", False) and cfg["prim_path"] in paths:
                    other = paths[1] if paths[0] == cfg["prim_path"] else paths[0]
                    for side in ("left", "right"):
                        if other.startswith("/World/Robot/") and f"{side}_hand" in other:
                            if np.isfinite(impulse) and impulse > 0:
                                self.grasp_contacts[(side, name)] = self.steps

    def has_grasp_contact(self, side, name):
        last_contact = self.grasp_contacts.get((side, name))
        return last_contact is not None and 0 <= self.steps - last_contact <= round(1 / (30 * self.dt))

    def attach_physical_grasp(self, side, name):
        """Create an assisted rigid grasp only at a measured hand/object contact envelope.

        This opt-in uses a PhysX constraint, never object pose or velocity commands.
        The 4 mm envelope is the sum of the hand/plate 2 mm contact offsets.
        """
        from ..control import g1
        from pxr import Gf
        if not self.task.config["objects"][name].get("physical_grasp", False):
            return None
        q = self.joint_positions()
        palm = self.link_pose(g1.PALM[side])
        base = palm @ np.linalg.inv(g1.model().fk(q, g1.PALM[side]))
        points = g1.collision_points(q, base, (side,))[side]
        hand = np.array(["hand" in link for link in g1.sample_links(side)])
        obj = self.object_matrix(name)
        cfg = self.task.config["objects"][name]
        local = (points[hand] - obj[:3, 3]) @ obj[:3, :3] - np.asarray(cfg.get("bounds_offset", [0, 0, 0]))
        excess = np.maximum(np.abs(local) - np.asarray(cfg["size"]) / 2, 0)
        contact_gap = float(np.linalg.norm(excess, axis=1).min())
        if contact_gap > 0.004:
            return False
        if not self.has_grasp_contact(side, name):
            return False
        relative = np.linalg.inv(palm) @ obj
        pose = matrix_pose(relative)
        stage = omni.usd.get_context().get_stage()
        path = f"/World/PhysicalGrasp_{side}"
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            joint = UsdPhysics.FixedJoint.Define(stage, path)
            joint.CreateBody0Rel().SetTargets([self.link_paths[g1.PALM[side]]])
            joint.CreateBody1Rel().SetTargets([cfg["prim_path"]])
            joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*pose["position"]))
            joint.CreateLocalRot0Attr().Set(Gf.Quatf(pose["orientation_wxyz"][0], Gf.Vec3f(*pose["orientation_wxyz"][1:])))
            joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0))
            joint.CreateLocalRot1Attr().Set(Gf.Quatf(1))
            joint.CreateExcludeFromArticulationAttr().Set(True)
        self.physical_grasps[name] = path
        return contact_gap

    def _release_physical_grasp(self, name):
        path = self.physical_grasps.pop(name, None)
        if path:
            stage = omni.usd.get_context().get_stage()
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                stage.RemovePrim(path)

    def set_held(self, name, held):
        self._note_native_mutation("assisted_grasp", object=name, held=bool(held))
        if held:
            self.held[name] = None
        else:
            self._release_physical_grasp(name)
            self.held.pop(name, None)

    def object_state(self):
        return self.adapter.object_state()

    def runtime_checks(self):
        stationary = True
        # An object under a live adapter grasp is robot-controlled: PhysX
        # friction contacts keep its prim velocity above any stillness limit.
        # Adapters can report those objects; released ones are checked again.
        held = set(self.adapter.grasp_held_objects()) if hasattr(self.adapter, "grasp_held_objects") else set()
        prims = [p for n, p in self.adapter.objects.items()
                 if self.task.config["objects"][n].get("movable", True) and n not in held]
        prims += list(getattr(self.adapter, "links", {}).values())
        for prim in prims:
            linear, angular = prim.get_velocities()
            stationary &= bool(np.linalg.norm(_np(linear)[0]) < .015 and np.linalg.norm(_np(angular)[0]) < .1)
        return {"objects_stationary": stationary}

    # -------------------------------------------------------------- fixtures
    def _fixture_pose(self, name):
        p, q = self.adapter.fixture_links[name].get_world_poses()
        return pose_matrix(_np(p)[0], _np(q)[0])

    def fixture_value(self, name):
        config = self.task.config["fixtures"][name]
        parent = config.get("parent_fixture")
        return measured_fixture_value(config, self._fixture_pose(name), self._fixture_pose(parent) if parent else None)

    def set_fixture(self, name, value):
        """Assisted fixture motion (joint set directly); a drawer carries the objects resting in it."""
        self._note_native_mutation("assisted_fixture", fixture=name)
        fixture = self.fixture_models[name]
        config = self.task.config["fixtures"][name]
        parent = config.get("parent_fixture")
        now = self._fixture_pose(name)
        parent_pose = self._fixture_pose(parent) if parent else None
        authored_parent = self.fixture_parent_authored.get(name)
        old = measured_fixture_value(config, now, parent_pose)
        parent_transform = parent_motion(parent_pose, authored_parent)
        if fixture.type == "prismatic":
            shift = parent_transform[:3, :3] @ fixture.axis * (float(value) - old)
            for other in self.task.movable_objects():
                m = self.object_matrix(other)
                authored_point = (np.linalg.inv(parent_transform) @ np.append(m[:3, 3], 1))[:3]
                if other not in self.held and fixture.contains(authored_point, old):
                    m[:3, 3] += shift
                    self.set_object_matrix(other, m)
        world_anchored = not UsdPhysics.Joint(self.fixture_joints[name]).GetBody0Rel().GetTargets()
        if not set_articulated_fixture(self.adapter, config, value, world_anchored):
            link = self.adapter.fixture_links[name]
            moved = fixture_motion_delta(fixture, old, value, parent_pose, authored_parent) @ now
            pose = matrix_pose(moved)
            link.set_world_poses(positions=[pose["position"]], orientations=[pose["orientation_wxyz"]])
            link.set_velocities(linear_velocities=[[0, 0, 0]], angular_velocities=[[0, 0, 0]])
        joint = self.fixture_joints[name]
        kind = "angular" if fixture.type == "revolute" else "linear"
        if joint.HasAPI(UsdPhysics.DriveAPI, kind):
            stage = omni.usd.get_context().get_stage()
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                UsdPhysics.DriveAPI(joint, kind).GetTargetPositionAttr().Set(
                    math.degrees(value) if fixture.type == "revolute" else float(value))

    # --------------------------------------------------- assisted task skills
    def set_table_height(self, height_m):
        """Command the lift motor. The HeightJoint drive target ramps toward the goal at the
        rated motor speed (one step per physics step, `_advance_lift`): a target set at once
        slams the tabletop at several m/s (audit-measured -3.61 m/s), which the validity check
        no_drops scores as a drop. The kinematic backend models the same motor speed."""
        self._note_native_mutation("table_height")
        cfg = self.task.config["objects"]["tabletop"]
        self._lift_goal = height_m - (cfg["initial_position"][2] + cfg["size"][2] / 2)
        if getattr(self, "_lift_target", None) is None:
            stage = omni.usd.get_context().get_stage()
            current = UsdPhysics.DriveAPI(stage.GetPrimAtPath("/World/LiftTable/HeightJoint"),
                                          "linear").GetTargetPositionAttr().Get()
            self._lift_target = float(current or 0.0)

    def _advance_lift(self):
        goal = getattr(self, "_lift_goal", None)
        if goal is None or self._lift_target == goal:
            return
        step = LIFT_TABLE_SPEED_MPS * self.dt
        self._lift_target = min(goal, self._lift_target + step) if goal > self._lift_target \
            else max(goal, self._lift_target - step)
        stage = omni.usd.get_context().get_stage()
        drive = UsdPhysics.DriveAPI(stage.GetPrimAtPath("/World/LiftTable/HeightJoint"), "linear")
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            drive.GetTargetPositionAttr().Set(self._lift_target)

    def supports_fold(self, name):
        """Generic panel folding requires a declared, live garment articulation.

        A lid's ``fold_joints`` describes its measured state; it does not imply
        that this garment assist is implemented by its adapter.
        """
        from ..control.skills import generic_fold_objects

        garment = getattr(self.adapter, "garments", {}).get(name)
        return (name in generic_fold_objects(self.task) and garment is not None
                and callable(getattr(garment, "set_dof_positions", None))
                and callable(getattr(garment, "set_dof_velocities", None)))

    def set_fold(self, name, folded):
        from ..control.skills import SkillFailed

        if not self.supports_fold(name):
            raise SkillFailed(f"Generic fold/unfold is unsupported for object {name!r} by this adapter")
        garment = self.adapter.garments[name]
        goals = json.loads((self.task.root / "config" / "reference_goals.json").read_text())
        signs = {}
        for persona_goals in goals.values():
            angles = persona_goals.get(name, {}).get("fold_angles_rad", {}) if isinstance(persona_goals, dict) else {}
            if any(abs(a) > 1.0 for a in angles.values()):
                signs = {k: math.copysign(1.0, a) for k, a in angles.items()}
        joints = self.task.config["objects"][name]["fold_joints"]
        values = np.zeros((1, len(garment.dof_names)), dtype=np.float32)
        for i, dof in enumerate(garment.dof_names):
            key = next((k for k in joints if re.search(k, dof)), None)
            if folded and key is not None:
                values[0, i] = signs.get(key, 1.0) * math.radians(176)
        self._note_native_mutation("fold", object=name)
        garment.set_dof_positions(values)
        garment.set_dof_velocities(np.zeros_like(values))
