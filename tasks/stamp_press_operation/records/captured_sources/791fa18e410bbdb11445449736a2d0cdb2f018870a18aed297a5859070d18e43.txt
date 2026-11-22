"""Passive physical control fixtures for the new contribution experiments.

This module only authors initial USD mechanics.  It never moves a fixture during
an episode.  A button's linear drive is a fixed spring-return mechanism, not a
task actuator.  Runtime controls must target robot joints alone.

Coordinates are world coordinates, in metres, with Z up.  Positive ``stroke``
always means inward, independently of the chosen signed world axis.  Imports
from pxr are deliberately deferred until authoring, so sensor logic can be
tested with an ordinary Python installation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Sequence


AXES = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}


@dataclass(frozen=True)
class SpringButtonSpec:
    """A broad cap, constrained to one axis, returned by a passive spring.

    The default horizontal axis avoids gravitational sag.  Use an inward stroke
    target around 0.020 m for robust contact and stay below the 0.040 m stop.
    Housing rails are visual/collision geometry with 6 mm clearance to the cap.
    A rear guard is beyond the joint stop, so it cannot covertly shorten travel.
    """

    name: str
    position: tuple[float, float, float]
    axis: str = "Y"
    direction: int = 1
    travel: float = 0.040
    cap_width: float = 0.120
    cap_depth: float = 0.018
    mass: float = 0.080
    stiffness: float = 250.0
    damping: float = 3.0
    cap_color: tuple[float, float, float] = (0.15, 0.54, 0.78)
    housing_color: tuple[float, float, float] = (0.22, 0.25, 0.29)

    def __post_init__(self):
        if self.axis not in AXES or self.direction not in (-1, 1):
            raise ValueError("axis must be X/Y/Z and direction must be -1/+1")
        if not self.name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_" for c in self.name):
            raise ValueError("name must be a nonempty USD-safe identifier")
        numeric = (*self.position, self.travel, self.cap_width, self.cap_depth,
                   self.mass, self.stiffness, self.damping)
        if not all(math.isfinite(v) for v in numeric):
            raise ValueError("fixture values must be finite")
        if min(self.travel, self.cap_width, self.cap_depth, self.mass, self.stiffness) <= 0 or self.damping < 0:
            raise ValueError("dimensions/mass/stiffness must be positive, damping nonnegative")


@dataclass(frozen=True)
class PassiveSliderSpec:
    """A captive slider with physical stops and no position drive."""

    name: str
    position: tuple[float, float, float]
    axis: str = "X"
    limits: tuple[float, float] = (-0.10, 0.10)
    cap_size: tuple[float, float, float] = (0.055, 0.065, 0.075)
    mass: float = 0.18
    damping: float = 4.0
    color: tuple[float, float, float] = (0.83, 0.44, 0.16)

    def __post_init__(self):
        if self.axis not in ("X", "Y"):
            raise ValueError("passive sliders use horizontal X/Y axes")
        if not self.name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_" for c in self.name):
            raise ValueError("name must be a nonempty USD-safe identifier")
        vals = (*self.position, *self.limits, *self.cap_size, self.mass, self.damping)
        if not all(math.isfinite(v) for v in vals):
            raise ValueError("fixture values must be finite")
        if not self.limits[0] <= 0 <= self.limits[1] or self.limits[0] == self.limits[1]:
            raise ValueError("limits must contain the initial zero position")
        if min(*self.cap_size, self.mass) <= 0 or self.damping < 0:
            raise ValueError("dimensions and mass must be positive")


def _cube(stage, path, position, size, color, collision=True):
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.AddTranslateOp().Set(Gf.Vec3d(*position))
    cube.AddScaleOp().Set(Gf.Vec3f(*size))
    cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    if collision:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        cube.GetPrim().AddAppliedSchema("PhysxCollisionAPI")
        cube.GetPrim().CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(0.001)
        cube.GetPrim().CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.0)
    return cube


def _moving_link(stage, root, position, mass):
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics
    UsdGeom.Xform.Define(stage, root)
    body = UsdGeom.Xform.Define(stage, root + "/Cap")
    body.AddTranslateOp().Set(Gf.Vec3d(*position))
    body.AddOrientOp().Set(Gf.Quatf(1.0))
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim()).CreateRigidBodyEnabledAttr(True)
    UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(mass)
    body.GetPrim().AddAppliedSchema("PhysxRigidBodyAPI")
    body.GetPrim().CreateAttribute("physxRigidBody:enableCCD", Sdf.ValueTypeNames.Bool).Set(True)
    body.GetPrim().CreateAttribute("physxRigidBody:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(32)
    body.GetPrim().CreateAttribute("physxRigidBody:solverVelocityIterationCount", Sdf.ValueTypeNames.Int).Set(8)
    body.GetPrim().CreateAttribute("physxRigidBody:linearDamping", Sdf.ValueTypeNames.Float).Set(0.0)
    body.GetPrim().CreateAttribute("physxRigidBody:angularDamping", Sdf.ValueTypeNames.Float).Set(0.0)
    body.GetPrim().AddAppliedSchema("PhysxContactReportAPI")
    body.GetPrim().CreateAttribute("physxContactReport:threshold", Sdf.ValueTypeNames.Float).Set(0.0)
    return body


def _joint(stage, root, position, axis, limits, stiffness, damping):
    from pxr import Gf, Sdf, UsdPhysics
    joint = UsdPhysics.PrismaticJoint.Define(stage, root + "/SlideJoint")
    # No body0 denotes a world-fixed joint.  Thus fixture bodies are genuinely
    # dynamic while the mounting plate is fixed, as for a physical wall button.
    joint.CreateBody1Rel().SetTargets([root + "/Cap"])
    joint.CreateAxisAttr(axis)
    joint.CreateLocalPos0Attr(Gf.Vec3f(*position))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0.0))
    joint.CreateLocalRot0Attr(Gf.Quatf(1.0))
    joint.CreateLocalRot1Attr(Gf.Quatf(1.0))
    joint.CreateLowerLimitAttr(limits[0])
    joint.CreateUpperLimitAttr(limits[1])
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
    drive.CreateTypeAttr("force")
    drive.CreateStiffnessAttr(stiffness)
    drive.CreateDampingAttr(damping)
    drive.CreateTargetPositionAttr(0.0)
    drive.CreateTargetVelocityAttr(0.0)
    drive.CreateMaxForceAttr(1000.0)
    joint.GetPrim().AddAppliedSchema("PhysxJointAPI")
    joint.GetPrim().CreateAttribute("physxJoint:jointFriction", Sdf.ValueTypeNames.Float).Set(0.0)
    joint.GetPrim().AddAppliedSchema("PhysicsJointStateAPI:linear")
    joint.GetPrim().CreateAttribute("state:linear:physics:position", Sdf.ValueTypeNames.Float, custom=False).Set(0.0)
    joint.GetPrim().CreateAttribute("state:linear:physics:velocity", Sdf.ValueTypeNames.Float, custom=False).Set(0.0)
    # Deliberately use an ordinary rigid-body constraint, not a reduced
    # articulation.  A single-body articulation anchored by its root prismatic
    # joint is interpreted as a fixed base by PhysX and cannot slide.  These
    # fixtures are sensed through body poses and need no articulation wrapper.
    return joint


def build_spring_button(stage, spec: SpringButtonSpec, parent="/World/Controls") -> dict:
    """Author one spring-return button and return its paths and calibration.

    Returned metadata is plain JSON-compatible data.  The cap's reported world
    position is enough to recover travel; a stage/robot reset is unnecessary.
    """
    root = f"{parent}/{spec.name}"
    _moving_link(stage, root, spec.position, spec.mass)
    axis_i = "XYZ".index(spec.axis)
    cap_size = [spec.cap_width] * 3
    cap_size[axis_i] = spec.cap_depth
    _cube(stage, root + "/Cap/ContactSurface", (0, 0, 0), cap_size, spec.cap_color)
    limits = (0.0, spec.travel) if spec.direction > 0 else (-spec.travel, 0.0)
    _joint(stage, root, spec.position, spec.axis, limits, spec.stiffness, spec.damping)

    # Four sleeve rails never touch the cap: the joint supplies its guide, and
    # rail geometry provides visible mechanical context without artificial
    # contact filtering.  Robot contact remains enabled on all components.
    rail_thickness, clearance = 0.010, 0.006
    rail_depth = spec.travel + spec.cap_depth + 0.016
    for perpendicular_i in range(3):
        if perpendicular_i == axis_i:
            continue
        for sign in (-1, 1):
            size = [spec.cap_width + 2 * clearance + 2 * rail_thickness] * 3
            size[axis_i] = rail_depth
            size[perpendicular_i] = rail_thickness
            pos = list(spec.position)
            pos[axis_i] += spec.direction * (spec.travel / 2 + 0.004)
            pos[perpendicular_i] += sign * (spec.cap_width / 2 + clearance + rail_thickness / 2)
            _cube(stage, root + f"/Sleeve_{perpendicular_i}_{'P' if sign > 0 else 'M'}", pos, size, spec.housing_color)
    back_size = [spec.cap_width + 0.032] * 3
    back_size[axis_i] = 0.014
    back_pos = list(spec.position)
    back_pos[axis_i] += spec.direction * (spec.travel + spec.cap_depth / 2 + 0.012)
    _cube(stage, root + "/BackGuard", back_pos, back_size, spec.housing_color)
    result = asdict(spec)
    result.update(root_path=root, body_path=root + "/Cap", joint_path=root + "/SlideJoint",
                  contact_surface_path=root + "/Cap/ContactSurface",
                  sensor_note="stroke_m is measured body translation; elastic_load_N=k*stroke_m is a calibrated spring-load proxy, not a measured contact force")
    return result


def build_passive_slider(stage, spec: PassiveSliderSpec, parent="/World/Sliders") -> dict:
    """Author a captive horizontal tile/slider with damping and hard stops."""
    root = f"{parent}/{spec.name}"
    _moving_link(stage, root, spec.position, spec.mass)
    _cube(stage, root + "/Cap/ContactSurface", (0, 0, 0), spec.cap_size, spec.color)
    _joint(stage, root, spec.position, spec.axis, spec.limits, 0.0, spec.damping)
    # Keep its guide below the tile by 6 mm; prismatic constraints prevent tile
    # lifting and rotation without deactivating gravity or using pose writes.
    size = list(spec.cap_size)
    axis_i = "XYZ".index(spec.axis)
    size[axis_i] += spec.limits[1] - spec.limits[0] + 0.02
    size[2] = 0.012
    pos = list(spec.position)
    pos[axis_i] += (spec.limits[0] + spec.limits[1]) / 2
    pos[2] -= spec.cap_size[2] / 2 + 0.012
    _cube(stage, root + "/Guide", pos, size, (0.26, 0.28, 0.30))
    result = asdict(spec)
    result.update(root_path=root, body_path=root + "/Cap", joint_path=root + "/SlideJoint",
                  contact_surface_path=root + "/Cap/ContactSurface")
    return result


def measured_stroke(spec: SpringButtonSpec, body_world_position: Sequence[float]) -> float:
    """Recover signed inward travel from an observed dynamic body's pose."""
    if len(body_world_position) != 3 or not all(math.isfinite(float(v)) for v in body_world_position):
        raise ValueError("body pose must have three finite components")
    i = "XYZ".index(spec.axis)
    return spec.direction * (float(body_world_position[i]) - spec.position[i])


class PressReleaseSensor:
    """Hysteretic, debounced events generated from measured button travel.

    A press must stay past the activation threshold for ``debounce_s``.  A new
    press is possible only after travel remains below the release threshold for
    the same duration.  A held cap generates one event, never repeated events.
    Event time records the first sample of the confirmed stable interval.
    """

    def __init__(self, press_m=0.015, release_m=0.005, debounce_s=0.050):
        if not all(math.isfinite(v) for v in (press_m, release_m, debounce_s)):
            raise ValueError("sensor thresholds must be finite")
        if not 0 <= release_m < press_m or debounce_s <= 0:
            raise ValueError("require 0 <= release < press and positive debounce")
        self.press_m, self.release_m, self.debounce_s = press_m, release_m, debounce_s
        self.pressed = False
        self.candidate_start = None
        self.last_time = None
        self.events = []

    def update(self, time_s: float, stroke_m: float) -> dict | None:
        if not math.isfinite(time_s) or not math.isfinite(stroke_m):
            raise ValueError("sensor samples must be finite")
        if time_s < 0 or (self.last_time is not None and time_s <= self.last_time):
            raise ValueError("sample timestamps must be nonnegative and strictly increasing")
        self.last_time = time_s
        condition = stroke_m <= self.release_m if self.pressed else stroke_m >= self.press_m
        if not condition:
            self.candidate_start = None
            return None
        if self.candidate_start is None:
            self.candidate_start = time_s
            return None
        if time_s - self.candidate_start + 1e-12 < self.debounce_s:
            return None
        self.pressed = not self.pressed
        event = {"kind": "press" if self.pressed else "release", "time_s": self.candidate_start,
                 "confirmed_time_s": time_s, "stroke_m": stroke_m}
        self.events.append(event)
        self.candidate_start = None
        return event
