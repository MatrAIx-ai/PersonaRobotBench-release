"""Kinematic stand-in for Isaac Sim: no contact physics.

Joints follow their targets with a first-order lag, link poses come from
forward kinematics, held objects follow the hand, and a released object drops
straight down onto the highest static surface or object below it. Results are
labelled `physics: false`; use it to develop policies and test the pipeline,
not to report benchmark numbers.
"""
import copy
import math

import numpy as np

from ..control import g1, stations
from ..control.motion import matrix_pose, object_matrix
from ..kinematics import quat_to_matrix


DRAWER_FLOOR_M = 0.012

# Rated lift-table motor speed; shared with the Isaac backend's drive cap so both
# backends model the same motor.
LIFT_TABLE_SPEED_MPS = 0.08


class KinematicBackend:
    name = "kinematic"
    physics = False
    scope = "geometry_only"

    def __init__(self, task, dt=1.0 / 120, joint_lag_s=0.04):
        self.task = task
        self.dt = dt
        self.lag = joint_lag_s
        self.model = g1.model()
        self.joint_names = self.model.revolute_joints()

    def reset(self, object_state, joint_positions, base_matrix):
        self.state = copy.deepcopy(object_state)
        self.q = {n: float(joint_positions.get(n, 0.0)) for n in self.joint_names}
        self.targets = dict(self.q)
        self.base = np.asarray(base_matrix, float)
        self.held = set()
        self.falling = {}
        self.lift_target = None
        self.t = 0.0

    def time(self):
        return self.t

    def step(self):
        alpha = min(1.0, self.dt / self.lag)
        for n in self.joint_names:
            self.q[n] += (self.targets[n] - self.q[n]) * alpha
        for name, fall in list(self.falling.items()):
            fall["speed"] += 9.81 * self.dt
            z = self.state[name]["position"][2] - fall["speed"] * self.dt
            if z <= fall["rest_z"]:
                z = fall["rest_z"]
                del self.falling[name]
            self.state[name]["position"][2] = float(z)
        if self.lift_target is not None:
            z = self.state["tabletop"]["position"][2]
            step = float(np.clip(self.lift_target - z, -LIFT_TABLE_SPEED_MPS * self.dt, LIFT_TABLE_SPEED_MPS * self.dt))
            self.state["tabletop"]["position"][2] = z + step
        self.t += self.dt

    def set_joint_targets(self, targets):
        for name, value in targets.items():
            if name not in self.targets:
                raise ValueError(f"Unknown joint {name}")
            self.targets[name] = float(value)

    def joint_positions(self):
        return dict(self.q)

    def joint_velocities(self):
        return {n: 0.0 for n in self.joint_names}

    def set_base_pose(self, base_matrix):
        self.base = np.asarray(base_matrix, float)

    def base_pose(self):
        return self.base

    def link_pose(self, link):
        return self.model.fk(self.q, link, self.base)

    def object_matrix(self, name):
        return object_matrix(self.state[name])

    def set_object_matrix(self, name, matrix):
        self.falling.pop(name, None)
        self.state[name].update(matrix_pose(matrix))

    def set_held(self, name, held):
        if held:
            self.held.add(name)
        else:
            self.held.discard(name)
            self._drop(name)

    def object_state(self):
        return copy.deepcopy(self.state)

    def runtime_checks(self):
        return {}

    def set_table_height(self, height_m):
        top = self.task.config["objects"]["tabletop"]
        self.lift_target = height_m - top["size"][2] / 2

    def fixture_value(self, name):
        return float(self.state[name]["joint_position"])

    def set_fixture(self, name, value):
        """Assisted fixture motion; a drawer carries the objects resting in it."""
        fixture = self.task.fixtures[name]
        old = self.fixture_value(name)
        if fixture.type == "prismatic":
            shift = fixture.axis * (float(value) - old)
            for other in self.task.movable_objects():
                if other not in self.held and fixture.contains(self.state[other]["position"], old):
                    self.falling.pop(other, None)
                    self.state[other]["position"] = [float(a + b) for a, b in zip(self.state[other]["position"], shift)]
        self.state[name]["joint_position"] = float(value)
        # Coupled followers track their leader (the native adapter drives them every
        # physics step in setup_task_isaac._sync_fixture_followers); 1:1, clipped to
        # the follower's own limits (config limits are degrees for revolute joints).
        for follower, cfg in self.task.config["fixtures"].items():
            if cfg.get("coupled_to_fixture") == name:
                lo, hi = cfg["limits"]
                self.state[follower]["joint_position"] = min(math.radians(hi),
                                                             max(math.radians(lo), float(value)))

    def set_fold(self, name, folded):
        joints = self.task.config["objects"][name].get("fold_joints", {})
        signs = _fold_signs(self.task, name)
        self.state[name]["fold_angles_rad"] = {k: (signs.get(k, 1.0) * np.pi if folded else 0.0) for k in joints}

    def _drop(self, name):
        """Settle a released object onto the highest support below its footprint."""
        cfg = self.task.config["objects"][name]
        if cfg.get("disable_gravity"):
            return
        pose = self.state[name]
        p = np.asarray(pose["position"], float)
        r = quat_to_matrix(pose["orientation_wxyz"])
        half = np.abs(r) @ (np.asarray(cfg["size"], float) / 2)
        offset = r @ np.asarray(cfg.get("bounds_offset", [0, 0, 0]), float)
        bottom = p[2] + offset[2] - half[2]
        center = p[:2] + offset[:2]
        support = 0.0
        boxes = [(b["min"], b["max"]) for b in stations.obstacles(self.task.key)]
        for other, other_cfg in self.task.config["objects"].items():
            if other == name or other in self.held:
                continue
            q = np.asarray(self.state[other]["position"], float)
            h = np.abs(quat_to_matrix(self.state[other]["orientation_wxyz"])) @ (np.asarray(other_cfg["size"]) / 2)
            boxes.append((q - h, q + h))
        for fixture_name, fixture in self.task.fixtures.items():
            low, high = fixture.box(self.fixture_value(fixture_name))
            if fixture.type == "prismatic" and low[2] < bottom < high[2]:
                high = np.array([high[0], high[1], low[2] + DRAWER_FLOOR_M])  # resting inside the drawer
            boxes.append((low, high))
        for low, high in boxes:
            inside = all(low[i] - half[i] * 0.5 <= center[i] <= high[i] + half[i] * 0.5 for i in range(2))
            if inside and high[2] <= bottom + 0.02:
                support = max(support, high[2])
        self.falling[name] = {"speed": 0.0, "rest_z": float(p[2] - (bottom - support))}


def _fold_signs(task, name):
    """Fold direction of each garment hinge, read from any reference goal that folds it."""
    import json
    goals = json.loads((task.root / "config" / "reference_goals.json").read_text())
    for persona_goals in goals.values():
        angles = persona_goals.get(name, {}).get("fold_angles_rad", {}) if isinstance(persona_goals, dict) else {}
        if any(abs(a) > 1.0 for a in angles.values()):
            return {k: float(np.sign(a)) or 1.0 for k, a in angles.items()}
    return {}
