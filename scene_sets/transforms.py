"""Rigid station frames, independent of Isaac Sim and task scoring.

Task geometry and preferences stay in their original authored frame. Only the
scene placement changes: Z-up translation and yaw, with no scale conversion.
"""
from __future__ import annotations

from dataclasses import dataclass
import copy
import math
from numbers import Real
import re


def _vector(value, length, label):
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"{label} must contain {length} numbers")
    if any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) for v in value):
        raise ValueError(f"{label} must contain finite numbers")
    return tuple(float(v) for v in value)


def _quaternion(value):
    values = _vector(value, 4, "orientation_wxyz")
    length = math.sqrt(sum(v * v for v in values))
    if length < 1e-8:
        raise ValueError("Quaternion cannot be zero")
    return tuple(v / length for v in values)


def _multiply(a, b):
    w, x, y, z = a
    v, i, j, k = b
    return [w*v-x*i-y*j-z*k, w*i+x*v+y*k-z*j,
            w*j-x*k+y*v+z*i, w*k+x*j-y*i+z*v]


@dataclass(frozen=True)
class StationFrame:
    translation_m: tuple[float, float, float]
    yaw_degrees: float = 0.0

    def __post_init__(self):
        object.__setattr__(self, "translation_m", _vector(self.translation_m, 3, "translation_m"))
        if (isinstance(self.yaw_degrees, bool) or not isinstance(self.yaw_degrees, Real)
                or not math.isfinite(self.yaw_degrees)):
            raise ValueError("yaw_degrees must be finite")

    def _rotate(self, value, inverse=False):
        x, y, z = _vector(value, 3, "vector")
        angle = math.radians(self.yaw_degrees) * (-1 if inverse else 1)
        c, s = math.cos(angle), math.sin(angle)
        return [c*x-s*y, s*x+c*y, z]

    def to_world_vector(self, value):
        return self._rotate(value)

    def to_local_vector(self, value):
        return self._rotate(value, inverse=True)

    def to_world_position(self, value):
        return [v+t for v, t in zip(self.to_world_vector(value), self.translation_m)]

    def to_local_position(self, value):
        value = _vector(value, 3, "position")
        return self.to_local_vector([v-t for v, t in zip(value, self.translation_m)])

    def _orientation(self, value, inverse=False):
        half = math.radians(self.yaw_degrees) / 2 * (-1 if inverse else 1)
        return _multiply((math.cos(half), 0., 0., math.sin(half)), _quaternion(value))

    def to_world_orientation(self, value):
        return self._orientation(value)

    def to_local_orientation(self, value):
        return self._orientation(value, inverse=True)

    def _state(self, state, inverse=False):
        result = copy.deepcopy(state)
        position = self.to_local_position if inverse else self.to_world_position
        orientation = self.to_local_orientation if inverse else self.to_world_orientation
        for pose in result.values():
            pose["position"] = position(pose["position"])
            pose["orientation_wxyz"] = orientation(pose["orientation_wxyz"])
            if "world_corners" in pose:
                pose["world_corners"] = [position(p) for p in pose["world_corners"]]
        return result

    def to_world_state(self, state):
        return self._state(state)

    def to_local_state(self, state):
        return self._state(state, inverse=True)


def station_prim_path(authored_path, station_root):
    """Map a task's /World subtree below its station, including static fixtures."""
    identifier = r"[A-Za-z_][A-Za-z_0-9]*"
    if not isinstance(authored_path, str) or not re.fullmatch(rf"/World(?:/{identifier})+", authored_path):
        raise ValueError("Task prim paths must begin with /World/")
    if not isinstance(station_root, str) or not re.fullmatch(rf"/World/Stations/{identifier}", station_root):
        raise ValueError("Station root must be below /World/Stations")
    return station_root + authored_path[len("/World"):]
