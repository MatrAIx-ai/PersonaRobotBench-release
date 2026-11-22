"""Sensor-grounded native G1 bottle pick/place motor skill.

The host chooses a bottle and, later, a destination using its sensor/model
interface. This module receives only metric geometry and measured initial
robot joints. It emits named joint-position targets and never changes object
poses, creates grasp attachments, reads personas, or evaluates task success.

Motion mechanics and native friction-grasp calibration are adapted from
``tasks/beverage_selection/native_policy.py``. Robot USD joints and static
collision geometry are the only stage inputs. Dynamic non-robot bodies are
excluded from the idle-arm clearance model; their poses/semantics cannot be
used to infer a bottle or destination. PhysX execution remains the host's job.
"""
from __future__ import annotations

import copy
import math
from numbers import Real

import numpy as np

TCP_LOCAL_M = (.11, -.045, 0.)
CLOSED_HAND_RAD = {
    "left_hand_index_0_joint": -.9, "left_hand_index_1_joint": -.9,
    "left_hand_middle_0_joint": -.9, "left_hand_middle_1_joint": -.9,
    "left_hand_thumb_0_joint": 0., "left_hand_thumb_1_joint": .5,
    "left_hand_thumb_2_joint": .9,
}


def _scalar(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    return float(value)


def _vector(value, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must contain three finite world coordinates")
    return result.copy()


def _root_frame(matrix):
    root = np.asarray(matrix, dtype=float)
    if (root.shape != (4, 4) or not np.isfinite(root).all()
            or not np.allclose(root[3], [0, 0, 0, 1], atol=1e-7)
            or not np.allclose(root[:3, :3].T @ root[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(root[:3, :3]), 1., atol=1e-6)):
        raise ValueError("Robot root pose must be a proper rigid column-vector transform")
    if np.dot(root[:3, 2], [0, 0, 1]) < .999:
        raise ValueError("This fixed-base motor skill requires an upright G1 pelvis")
    return root.copy()


def _rotation(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def bottle_pick_geometry(bottle_center_m, grasp_height_m, bottle_bottom_z_m, robot_root_pose):
    """Derive approach poses from sensed bottle geometry and the robot frame."""
    center = _vector(bottle_center_m, "bottle_center_m")
    grasp_z = _scalar(grasp_height_m, "grasp_height_m")
    bottom_z = _scalar(bottle_bottom_z_m, "bottle_bottom_z_m")
    if not bottom_z < center[2] or not .02 <= grasp_z - bottom_z <= .35:
        raise ValueError("Sensed bottle bottom/center/grasp height are inconsistent")
    root = _root_frame(robot_root_pose)
    forward, left, origin = root[:3, 0], root[:3, 1], root[:3, 3]
    right, up = -left, np.array([0., 0., 1.])
    grasp = center.copy()
    grasp[2] = grasp_z
    lateral = float(np.dot(center - origin, left))
    # Near the torso centerline, an outward diagonal palm gives the left wrist
    # more clearance. This continuous rule uses lateral distance, not identity.
    blend = float(np.clip((.10 - lateral) / .10, 0., 1.))
    forward_yaw = math.atan2(forward[1], forward[0])
    grasp_yaw = forward_yaw - math.radians(45.) * blend
    ready = origin + .18 * left + .21 * forward
    ready[2] = grasp_z + .17
    return {
        "bottle_center_m": center.tolist(), "grasp_height_m": grasp_z,
        "bottle_bottom_z_m": bottom_z, "grasp_to_bottom_m": grasp_z - bottom_z,
        "robot_root_pose": root.tolist(), "forward_world": forward.tolist(),
        "right_world": right.tolist(), "lateral_left_of_pelvis_m": lateral,
        "diagonal_blend": blend, "grasp_yaw_degrees": math.degrees(grasp_yaw),
        "grasp_rotation": _rotation(grasp_yaw).tolist(),
        "carry_rotation": _rotation(forward_yaw - math.pi / 2).tolist(),
        "waist_yaw_upper_rad": .45 + .35 * blend,
        "geometry_rule": "blend=clip((0.10m-lateral_left_of_pelvis)/0.10m,0,1); palm yaw=forward-45deg*blend",
        "waypoints": {"ready": ready.tolist(),
                      "pregrasp": (grasp - .14 * forward + .17 * up).tolist(),
                      "overhead": (grasp + .17 * up).tolist(), "approach": grasp.tolist(),
                      "lift": (grasp + .10 * up).tolist(),
                      "retreat": (grasp - .12 * forward + .10 * up).tolist()},
    }


def bottle_place_geometry(destination_surface_m, pick_geometry, *, release_clearance_m=.005):
    """Place above a sensed support surface using the retained grasp offset."""
    destination = _vector(destination_surface_m, "destination_surface_m")
    clearance = _scalar(release_clearance_m, "release_clearance_m")
    if not 0 <= clearance <= .02:
        raise ValueError("Release clearance must lie between 0 and 20 mm")
    grasp = np.asarray(pick_geometry["waypoints"]["approach"])
    forward, right = np.asarray(pick_geometry["forward_world"]), np.asarray(pick_geometry["right_world"])
    up = np.array([0., 0., 1.])
    offset = pick_geometry["grasp_to_bottom_m"]
    crossing = grasp - .12 * forward + right * np.dot(destination - grasp, right) + .14 * up
    above = destination + (offset + .12) * up
    lower = destination + (offset + clearance) * up
    return {"destination_surface_m": destination.tolist(), "release_clearance_m": clearance,
            "grasp_to_bottom_m": offset,
            "lowering_rule": "sensed support Z + sensed grasp-to-bottom offset + release clearance",
            "waypoints": {"clearance_lift": (grasp - .12 * forward + .14 * up).tolist(),
                          "front_crossing": crossing.tolist(), "transfer": above.tolist(),
                          "lower": lower.tolist(), "withdraw": (above + .13 * up).tolist(),
                          "return_front": crossing.tolist()}}


class _StaticIdleArmPlanner:
    """Native neutral-wrist candidate search with robot/static obstacles only."""
    def __init__(self, stage, kinematics, robot_prim):
        from itertools import product
        from pxr import Usd, UsdPhysics
        from tasks.beverage_selection._support.clearance import Collider
        from tasks.beverage_selection._support.motion import arm_joint_names

        self.k = kinematics
        self.colliders, self.excluded_dynamic_body_count = [], 0
        excluded = set()
        for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
            if not prim.HasAPI(UsdPhysics.CollisionAPI) or prim.GetAttribute("physics:collisionEnabled").Get() is False:
                continue
            parent = prim
            while parent and not parent.HasAPI(UsdPhysics.RigidBodyAPI):
                parent = parent.GetParent()
            body = str(parent.GetPath()) if parent else None
            if body and not body.startswith(robot_prim + "/"):
                excluded.add(body)
                continue  # Do not construct/read geometry or transforms for dynamic task bodies.
            self.colliders.append(Collider(stage, prim, body))
        self.excluded_dynamic_body_count = len(excluded)
        self.robot = [c for c in self.colliders if c.path.startswith(robot_prim + "/")]
        self.adjacent = {frozenset((j.parent, j.child)) for j in self.k.by_name.values()}
        bodies = {c.body for c in self.robot}
        for body in bodies:
            current = body
            while current in self.k.by_child:
                parent = self.k.by_child[current].parent
                self.adjacent.add(frozenset((body, parent)))
                if parent in bodies:
                    break
                current = parent
        self.names = arm_joint_names("right")
        self.right = [c for c in self.robot if any("/" + name in c.path for name in
                      ("right_shoulder", "right_elbow", "right_wrist", "right_hand"))]
        self.right_paths = {c.path for c in self.right}
        self.neutral = np.array([.4, -.15, 0., .4, 0., 0., 0.])
        self.candidates = [np.r_[values, 0., 0., 0.] for values in product(
            [.1, .25, .4, .55, .7], [-.15, -.225, -.3, -.375, -.45],
            [-.6, -.3, 0., .3, .6], [.2, .4, .6, .8, 1.])]
        self.calls = 0

    def choose(self, positions):
        from tasks.beverage_selection._support.clearance import convex_distance
        for collider in self.robot:
            collider.pose = self.k.fk(positions, collider.body) @ collider.local
        static = {c.path: c.bounds() for c in self.colliders if c.path not in self.right_paths}
        previous = np.array([positions[n] for n in self.names])
        previous[4:] = 0.
        weights = np.array([1., 2., .6, .5, 1., 1., 1.])
        candidates = [previous, self.neutral] + self.candidates
        candidates.sort(key=lambda v: float(np.sum(weights * (v-self.neutral)**2) + 2.*np.sum((v-previous)**2)))
        for candidate in candidates:
            q = dict(positions)
            q.update(zip(self.names, candidate))
            for collider in self.right:
                collider.pose = self.k.fk(q, collider.body) @ collider.local
            bounds = dict(static)
            bounds.update({c.path: c.bounds() for c in self.right})
            safe = True
            for a in self.right:
                if not safe:
                    break
                for b in self.colliders:
                    if (a.path == b.path or (a.body and a.body == b.body)
                            or (b.body and frozenset((a.body, b.body)) in self.adjacent)):
                        continue
                    if b.path in self.right_paths and b.path < a.path:
                        continue
                    margin = .005 if b.path in self.right_paths else .015
                    alo, ahi = bounds[a.path]
                    blo, bhi = bounds[b.path]
                    if np.linalg.norm(np.maximum(0., np.maximum(alo-bhi, blo-ahi))) >= margin:
                        continue
                    lower, _ = convex_distance(a.support, b.support)
                    if lower < margin:
                        safe = False
                        break
            if safe:
                self.calls += 1
                return dict(zip(self.names, candidate.tolist()))
        raise ValueError("No neutral-wrist idle-arm candidate clears robot/static collision geometry")


class VisualBottleController:
    """Two-stage pick/place skill retaining collision-aware incoming joint paths.

    Construct once from measured robot joints; call start_pick(), then step(dt)
    until done. Select a destination from a fresh camera/depth observation,
    call start_place(), and continue step(dt). A done flag means motor sequence
    completion only. The host independently measures grasp/delivery success.
    """
    def __init__(self, stage, initial_joint_positions_rad, *, robot_prim="/World/Robot",
                 robot_root_pose=None, max_joint_speed_rad_s=.7,
                 tcp_local_m=TCP_LOCAL_M, closed_hand_rad=None):
        from tasks.beverage_selection._support.kinematics import USDJointKinematics
        from tasks.beverage_selection._support.motion import arm_joint_names

        self.k = USDJointKinematics(stage, robot_path=robot_prim, root_pose=robot_root_pose)
        self.root_pose = _root_frame(self.k.root_pose)
        self.speed = _scalar(max_joint_speed_rad_s, "max_joint_speed_rad_s", positive=True)
        self.initial_measured = {n: _scalar(v, "initial joint " + n) for n, v in initial_joint_positions_rad.items()}
        if not self.initial_measured or not set(self.initial_measured).issubset(self.k.by_name):
            raise ValueError("Measured initial joints must be known native robot joints")
        self.names = arm_joint_names("left") + ["waist_yaw_joint"]
        self.moving_names = self.names + arm_joint_names("right")
        self.closed = dict(CLOSED_HAND_RAD if closed_hand_rad is None else closed_hand_rad)
        if set(self.closed) != set(CLOSED_HAND_RAD):
            raise ValueError("Finger calibration must name exactly the seven native left-hand joints")
        if not set(self.moving_names + list(self.closed)).issubset(self.initial_measured):
            raise ValueError("Measured initial joints omit an arm, waist, or required native finger")
        self.closed = {n: _scalar(v, "closed finger " + n) for n, v in self.closed.items()}
        if any(not self.k.by_name[n].lower <= v <= self.k.by_name[n].upper for n, v in self.closed.items()):
            raise ValueError("Finger calibration exceeds native joint limits")
        self.opened = {name: 0. for name in self.closed}
        self.q = {n: float(np.clip(v, self.k.by_name[n].lower, self.k.by_name[n].upper))
                  for n, v in self.initial_measured.items()}
        self.initial_command = self.q.copy()
        self.tcp = _vector(tcp_local_m, "tcp_local_m")
        self.link = robot_prim + "/left_hand/left_hand_palm_link"
        self.idle = _StaticIdleArmPlanner(stage, self.k, robot_prim)
        self.mode, self.index, self.elapsed = "idle", 0, 0.
        self.total_time_s, self.control_calls = 0., 0
        self.step_dt_s, self.constant_step_dt = None, True
        self.phases, self.segments, self.operations, self.completion_holds = [], [], [], []
        self.motion, self.pick, self.place = None, None, None
        self.saved_paths = {}

    @property
    def done(self):
        return self.mode != "idle" and self.index >= len(self.phases)

    def start_pick(self, bottle_center_m, *, grasp_height_m, bottle_bottom_z_m):
        if self.mode != "idle":
            raise ValueError("Create a new controller for a new pick episode")
        self.pick = bottle_pick_geometry(bottle_center_m, grasp_height_m, bottle_bottom_z_m, self.root_pose)
        rotation = np.asarray(self.pick["grasp_rotation"])
        p = self.pick["waypoints"]
        self.bounds = {"waist_yaw_joint": (-1.3, self.pick["waist_yaw_upper_rad"]),
                       "left_shoulder_roll_joint": (.12, 2.2),
                       "left_wrist_yaw_joint": (-1.5, 1.5), "left_wrist_pitch_joint": (-1.35, 1.35)}
        self._operation("pick", [
            ("initial", "hold", .5), ("ready", "move", p["ready"], rotation, 3.),
            ("pregrasp", "move", p["pregrasp"], rotation, 2.),
            ("overhead", "move", p["overhead"], rotation, 2.),
            ("approach", "move", p["approach"], rotation, 2.),
            ("close", "fingers", self.closed, 1.), ("lift", "move", p["lift"], rotation, 2.),
            ("retreat", "move", p["retreat"], rotation, 2.)])

    def start_place(self, destination_surface_m, *, release_clearance_m=.005):
        if self.mode != "pick" or not self.done:
            raise ValueError("Place requires a completed pick motor sequence")
        self.place = bottle_place_geometry(destination_surface_m, self.pick, release_clearance_m=release_clearance_m)
        p = self.place["waypoints"]
        rotation, carry = np.asarray(self.pick["grasp_rotation"]), np.asarray(self.pick["carry_rotation"])
        self._operation("place", [
            ("clearance_lift", "move", p["clearance_lift"], rotation, 2.),
            ("front_crossing", "move", p["front_crossing"], carry, 4.),
            ("transfer", "move", p["transfer"], carry, 4.),
            ("lower", "move", p["lower"], carry, 2.), ("release", "fingers", self.opened, 1.),
            ("withdraw", "move", p["withdraw"], carry, 2.), ("settle", "hold", 1.),
            ("return_front", "move", p["return_front"], carry, 3.),
            ("align_front", "align", "front_crossing", 2.),
            *[("return_" + phase, "reverse", phase) for phase in
              ("front_crossing", "clearance_lift", "retreat", "lift", "approach", "overhead", "pregrasp", "ready")],
            ("rest", "hold", 1.)])

    def _operation(self, mode, phases):
        self.mode, self.phases, self.index, self.elapsed, self.motion = mode, phases, 0, 0., None
        self.operations.append({"mode": mode, "start_control_call": self.control_calls,
                                "start_controller_time_s": self.total_time_s,
                                "initial_joint_targets_rad": self.q.copy()})

    def _weighted_path(self, knots):
        weights = [max(abs(b[n] - a[n]) for n in self.moving_names) for a, b in zip(knots, knots[1:])]
        cumulative = np.r_[0., np.cumsum(np.maximum(weights, 1e-9))]
        return (cumulative / cumulative[-1]).tolist(), float(cumulative[-1])

    def _start_segment(self):
        from scipy.spatial.transform import Rotation
        phase = self.phases[self.index]
        name, kind = phase[:2]
        m = {"index": len(self.segments), "mode": self.mode, "phase": name,
             "kind": kind, "initial_joint_targets_rad": self.q.copy(),
             "start_control_call": self.control_calls, "start_controller_time_s": self.total_time_s,
             "steps_executed": 0, "elapsed_s": 0., "completed": False}
        if kind == "hold":
            m.update(duration_s=phase[2], dwell_s=0., controlled_joint_names=[])
        elif kind == "reverse":
            original = self.saved_paths[phase[2]]
            knots = list(reversed(copy.deepcopy(original["joint_knots_rad"])))
            cumulative, _ = self._weighted_path(knots)
            m.update(kind="move", joint_knots_rad=knots, cumulative=cumulative,
                     duration_s=original["duration_s"], dwell_s=.5,
                     controlled_joint_names=self.moving_names.copy(), reverse_of=phase[2])
        elif kind in ("align", "fingers"):
            target = (dict(phase[2]) if kind == "fingers" else
                      {n: self.saved_paths[phase[2]]["joint_knots_rad"][-1][n] for n in self.moving_names})
            duration = phase[3]
            if kind == "align":
                duration = max(duration, 1.875 * max(abs(target[n] - self.q[n]) for n in target) / self.speed)
            m.update(kind="fingers" if kind == "fingers" else "joints", target_joint_positions_rad=target,
                     duration_s=duration, dwell_s=.5, controlled_joint_names=list(target))
        else:
            point, rotation, duration = np.asarray(phase[2]), phase[3], phase[4]
            start = self.k.fk(self.q, self.link)
            start_point = (start @ np.r_[self.tcp, 1.])[:3]
            rv = Rotation.from_matrix(rotation @ start[:3, :3].T).as_rotvec()
            count = max(2, math.ceil(np.linalg.norm(point-start_point) / .01), math.ceil(np.linalg.norm(rv) / .04))
            knots, work, reports = [self.q.copy()], self.q.copy(), []
            for fraction in np.linspace(0., 1., count + 1)[1:]:
                target, report = self.k.solve(
                    self.link, start_point + fraction * (point-start_point), work, self.names,
                    local_point=self.tcp, target_rotation=Rotation.from_rotvec(fraction*rv).as_matrix() @ start[:3, :3],
                    position_tolerance=.004, joint_bounds=self.bounds)
                work.update(target)
                work.update(self.idle.choose(work))
                knots.append(work.copy())
                reports.append(report)
            cumulative, length = self._weighted_path(knots)
            duration = max(duration, 1.875 * length / self.speed)
            m.update(joint_knots_rad=knots, cumulative=cumulative, duration_s=duration, dwell_s=.5,
                     controlled_joint_names=self.moving_names.copy(), target_tcp_world_m=point.tolist(),
                     target_rotation_world=rotation.tolist(), requested_duration_s=phase[4],
                     ik_reports=reports, joint_bounds_rad=self.bounds.copy())
            self.saved_paths[name] = m
        self.motion, self.elapsed = m, 0.
        self.segments.append(m)

    def step(self, dt):
        dt = _scalar(dt, "dt", positive=True)
        if self.mode == "idle":
            raise ValueError("Call start_pick before stepping")
        if self.step_dt_s is None:
            self.step_dt_s = dt
        elif not math.isclose(self.step_dt_s, dt, rel_tol=0., abs_tol=1e-12):
            self.constant_step_dt = False
        if self.done:
            self.completion_holds.append({"mode": self.mode, "control_call": self.control_calls,
                                          "controller_time_s": self.total_time_s, "dt_s": dt})
            self.total_time_s += dt
            self.control_calls += 1
            return {"joint_targets_rad": self.q.copy(), "phase": self.mode + "_complete", "done": True}
        if self.motion is None:
            self._start_segment()
        m = self.motion
        t = min(1., self.elapsed / m["duration_s"])
        if m["kind"] in ("fingers", "joints"):
            blend = t if m["kind"] == "fingers" else 10*t**3 - 15*t**4 + 6*t**5
            self.q.update({n: m["initial_joint_targets_rad"][n] + blend * (v-m["initial_joint_targets_rad"][n])
                           for n, v in m["target_joint_positions_rad"].items()})
        elif m["kind"] == "move":
            blend = 10*t**3 - 15*t**4 + 6*t**5
            cumulative, knots = m["cumulative"], m["joint_knots_rad"]
            index = min(len(knots)-2, max(0, int(np.searchsorted(cumulative, blend, side="right") - 1)))
            local = (blend-cumulative[index]) / (cumulative[index+1]-cumulative[index])
            self.q.update({n: knots[index][n] + local * (knots[index+1][n]-knots[index][n])
                           for n in self.moving_names})
        phase = m["phase"]
        self.elapsed += dt
        self.total_time_s += dt
        self.control_calls += 1
        m["steps_executed"] += 1
        m["elapsed_s"] = self.elapsed
        if self.elapsed >= m["duration_s"] + m["dwell_s"]:
            m["completed"] = True
            self.index += 1
            self.motion = None
        return {"joint_targets_rad": self.q.copy(), "phase": phase, "done": False}

    def metadata(self):
        return copy.deepcopy({
            "schema_version": 1, "skill": "sensor_grounded_native_bottle_pick_place",
            "mode": self.mode, "motor_sequence_done": self.done,
            "initial_measured_joint_positions_rad": self.initial_measured,
            "initial_clamped_joint_targets_rad": self.initial_command,
            "tcp_local_m": self.tcp.tolist(), "closed_hand_rad": self.closed,
            "arm_max_joint_speed_rad_s": self.speed,
            "finger_interpolation": "linear over 1 second, then 0.5 second dwell; native calibration",
            "calibration_provenance": "beverage_selection physical_execution.json TCP/finger closure and native_policy.py motion mechanics; no task height or goal lookup",
            "geometry": {"pick": self.pick, "place": self.place},
            "operations": self.operations, "trajectory_segments": self.segments,
            "completion_holds": self.completion_holds,
            "static_clearance": {"robot_and_static_colliders": len(self.idle.colliders),
                                 "excluded_dynamic_bodies": self.idle.excluded_dynamic_body_count,
                                 "idle_arm_searches": self.idle.calls,
                                 "scope": "sampled robot/static collider clearance; dynamic body poses are excluded"},
            "replay_protocol": {"sample_order": "sample_then_increment_elapsed",
                                "joint_and_path_time_blend": "10*t^3 - 15*t^4 + 6*t^5",
                                "path_interpolation": "linear between recorded joint knots at recorded cumulative fractions",
                                "finger_time_blend": "linear", "carry_segment_overshoot": False,
                                "hold_behavior": "retain preceding full joint target map",
                                "completion": "done on next step call after final segment; retain targets and record the hold tick"},
            "step_dt_s": self.step_dt_s, "constant_step_dt": self.constant_step_dt,
            "control_calls": self.control_calls, "controller_time_s": self.total_time_s,
            "limits": "Fixed-base friction grasp with native fingers; no attachment or object writes. Done is not success.",
        })
