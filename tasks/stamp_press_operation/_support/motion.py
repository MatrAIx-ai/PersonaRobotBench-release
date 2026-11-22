"""Drive-only, rate-limited robot motion and measured end-effector diagnostics."""
from dataclasses import dataclass
import numpy as np


def as_numpy(value):
    return value.numpy() if hasattr(value, "numpy") else np.asarray(value)


@dataclass
class JointSegment:
    name: str
    target: dict
    duration_s: float
    dwell_s: float = 0.0


class JointTrajectory:
    """Quintic interpolation between targets, followed by an explicit dwell.

    Produces drive targets only; neither articulation positions nor passive
    fixture state can be changed through this class.
    """
    def __init__(self, initial_positions, segments, max_joint_speed_rad_s=.8):
        self.initial = dict(initial_positions)
        self.segments = list(segments)
        self.max_joint_speed = float(max_joint_speed_rad_s)
        self.index, self.elapsed = 0, 0.
        self.start = self.initial.copy()
        self.last = self.initial.copy()
        self.completed = []
        if self.max_joint_speed <= 0:
            raise ValueError("max_joint_speed_rad_s must be positive")
        for segment in self.segments:
            if segment.duration_s <= 0 or segment.dwell_s < 0:
                raise ValueError("Motion duration must be positive and dwell nonnegative")

    def step(self, dt):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite")
        if self.index >= len(self.segments):
            return {"joint_targets_rad": self.last.copy(), "done": True, "phase": "complete"}
        segment = self.segments[self.index]
        largest_delta = max((abs(segment.target[name] - self.start.get(name, 0.)) for name in segment.target), default=0.)
        duration = max(segment.duration_s, 1.875 * largest_delta / self.max_joint_speed)
        self.elapsed += dt
        t = min(1., self.elapsed / duration)
        blend = 10 * t**3 - 15 * t**4 + 6 * t**5
        self.last.update({name: self.start.get(name, 0.) + blend * (value - self.start.get(name, 0.))
                          for name, value in segment.target.items()})
        phase = segment.name
        if self.elapsed >= duration + segment.dwell_s:
            self.completed.append(segment.name)
            self.start = self.last.copy()
            self.elapsed = 0.
            self.index += 1
        return {"joint_targets_rad": self.last.copy(), "done": False, "phase": phase}


def arm_joint_names(side="right"):
    return [side + "_" + name + "_joint" for name in
            ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]


def read_joint_positions(robot):
    return dict(zip(robot.dof_names, as_numpy(robot.get_dof_positions())[0].tolist()))


def apply_targets(robot, targets):
    if not targets:
        return
    names = list(robot.dof_names)
    if not set(targets).issubset(names):
        raise ValueError("Unknown G1 joints: " + str(sorted(set(targets) - set(names))))
    if not all(np.isfinite(value) for value in targets.values()):
        raise ValueError("Nonfinite drive target")
    robot.set_dof_position_targets([list(targets.values())], dof_indices=[names.index(name) for name in targets])
