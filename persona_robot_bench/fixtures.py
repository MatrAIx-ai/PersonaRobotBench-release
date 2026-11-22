"""Articulated fixtures (doors, drawers, knobs, lids): joint geometry and handles.

Geometry is read once from each task's robot scene (`python -m
persona_robot_bench obstacles` refreshes it) into `data/fixtures.json`, so
planning and the kinematic backend need no USD at run time. Joint values use
the native convention: radians for revolute joints, metres for prismatic ones.
The scene authors each link at its configured initial value.
"""
import functools
import json
import math
from pathlib import Path

import numpy as np

FIXTURES_PATH = Path(__file__).resolve().parent / "data" / "fixtures.json"
KNOB_SIZE_M = 0.08
CARRY_HEIGHT_M = 0.15


def _value(fixture_cfg, key):
    value = fixture_cfg[key]
    return math.radians(value) if fixture_cfg["type"] == "revolute" else float(value)


def extract_fixtures(scene_path, config):
    """Joint origin and axis (world) and the link's bounds as authored (needs pxr)."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    stage = Usd.Stage.Open(str(scene_path))
    purposes = [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide]
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), purposes, useExtentsHint=False)
    xforms = UsdGeom.XformCache()
    out = {}
    for name, cfg in config.get("fixtures", {}).items():
        joints = [p for p in Usd.PrimRange(stage.GetPrimAtPath(cfg["prim_path"])) if p.IsA(UsdPhysics.Joint)
                  and [str(t) for t in UsdPhysics.Joint(p).GetBody1Rel().GetTargets()] == [cfg["link_path"]]]
        if len(joints) != 1:
            raise ValueError(f"{scene_path}: expected one joint driving {cfg['link_path']}, found {len(joints)}")
        joint = UsdPhysics.Joint(joints[0])
        body0 = joint.GetBody0Rel().GetTargets()
        frame = xforms.GetLocalToWorldTransform(stage.GetPrimAtPath(body0[0])) if body0 else Gf.Matrix4d(1.0)
        origin = frame.Transform(Gf.Vec3d(joint.GetLocalPos0Attr().Get()))
        q = joint.GetLocalRot0Attr().Get() or Gf.Quatf(1.0)
        rotation = Gf.Matrix4d().SetRotate(Gf.Quatd(q.GetReal(), Gf.Vec3d(q.GetImaginary())))
        unit = Gf.Vec3d(*[float(a == joints[0].GetAttribute("physics:axis").Get()) for a in "XYZ"])
        axis = frame.TransformDir(rotation.TransformDir(unit)).GetNormalized()
        box = bounds.ComputeWorldBound(stage.GetPrimAtPath(cfg["link_path"])).ComputeAlignedRange()
        out[name] = {"type": cfg["type"], "kind": cfg.get("kind", ""), "origin": [round(v, 5) for v in origin],
                     "axis": [round(v, 6) for v in axis], "authored_value": _value(cfg, "initial"),
                     "limits": [_value({**cfg, "v": v}, "v") for v in cfg["limits"]],
                     "box_min": [round(v, 5) for v in box.GetMin()], "box_max": [round(v, 5) for v in box.GetMax()]}
    return out


@functools.lru_cache(maxsize=None)
def _all():
    return json.loads(FIXTURES_PATH.read_text()) if FIXTURES_PATH.exists() else {}


def write_fixtures(entries):
    """`entries` maps task key -> (scene path, task config)."""
    data = dict(_all())
    for key, (scene, config) in entries.items():
        found = extract_fixtures(scene, config)
        if found:
            data[key] = found
        else:
            data.pop(key, None)
    FIXTURES_PATH.write_text(json.dumps(data, indent=1) + "\n")
    _all.cache_clear()
    return {k: list(v) for k, v in data.items()}


def _rotation(axis, angle):
    x, y, z = axis
    c, s, t = math.cos(angle), math.sin(angle), 1 - math.cos(angle)
    return np.array([[t * x * x + c, t * x * y - s * z, t * x * z + s * y],
                     [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
                     [t * x * z - s * y, t * y * z + s * x, t * z * z + c]])


class Fixture:
    def __init__(self, name, data):
        self.name = name
        self.type, self.kind = data["type"], data["kind"]
        self.origin, self.axis = np.asarray(data["origin"], float), np.asarray(data["axis"], float)
        self.authored = float(data["authored_value"])
        self.limits = tuple(data["limits"])
        lo, hi = np.asarray(data["box_min"], float), np.asarray(data["box_max"], float)
        self.corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        self.small = float(np.max(hi - lo)) < KNOB_SIZE_M
        self.declared_handle = None  # a handle the task's benchmark spec declares (`fixture_handles`), see handle()

    def transform(self, value):
        """4x4 motion of the link from its authored pose to joint `value`."""
        m = np.eye(4)
        delta = float(value) - self.authored
        if self.type == "prismatic":
            m[:3, 3] = self.axis * delta
        else:
            r = _rotation(self.axis, delta)
            m[:3, :3] = r
            m[:3, 3] = self.origin - r @ self.origin
        return m

    def points(self, value):
        m = self.transform(value)
        return self.corners @ m[:3, :3].T + m[:3, 3]

    def box(self, value):
        p = self.points(value)
        return p.min(axis=0), p.max(axis=0)

    @property
    def open_direction(self):
        """Sign of joint motion that opens it (the limit farther from zero)."""
        far = max(self.limits, key=abs)
        return 1.0 if far > 0 else -1.0

    @property
    def one_sided_handle(self):
        """The declared handle is approached from its declared outward side only (see handle())."""
        return bool((self.declared_handle or {}).get("one_sided", False))

    def handle(self, value, fraction=1.0, toward=None):
        """A grasp point on the link at `value`, and the outward direction to approach it from.

        Drawers: the front face centre. Knobs: the top centre. Doors and lids:
        a point on the free edge (or `fraction` of the way out from the hinge).
        """
        if self.declared_handle is not None:
            # Declared by the task's spec: a point of the link at its authored pose and the direction it is
            # approached from, taken on the side facing `toward`, `half_thickness_m` out from the point. Where the
            # far edge of a link's box is not something a hand can reach (a door's free edge past the panel), the
            # spec names the surface instead. A `one_sided` handle is a face approached from its own side only.
            m = self.transform(value)
            point = (m @ np.append(np.asarray(self.declared_handle["position"], float), 1.0))[:3]
            normal = m[:3, :3] @ np.asarray(self.declared_handle["outward"], float)
            normal = normal / (np.linalg.norm(normal) or 1.0)
            if toward is not None and normal @ (np.asarray(toward, float) - point) < 0 and not self.one_sided_handle:
                normal = -normal
            return point + normal * float(self.declared_handle.get("half_thickness_m", 0.0)), normal
        lo, hi = self.box(value)
        center = (lo + hi) / 2
        if self.type == "prismatic":
            outward = self.axis * self.open_direction
            face = center + outward * (np.abs(outward) @ (hi - lo)) / 2
            return face, outward
        if self.small:
            return np.array([center[0], center[1], hi[2]]), np.array([0.0, 0.0, 1.0])
        points = self.points(value)
        rel = points - self.origin
        radial = rel - np.outer(rel @ self.axis, self.axis)
        distance = np.linalg.norm(radial, axis=1)
        far = points[distance > distance.max() - 0.02].mean(axis=0)
        foot = self.origin + ((far - self.origin) @ self.axis) * self.axis
        point = foot + (far - foot) * fraction
        normal = np.cross(self.axis, far - foot)
        normal /= np.linalg.norm(normal) or 1.0
        return point, normal

    def contains(self, point, value, margin=0.01):
        """True if `point` rests in or on the link at `value` (drawers carry their contents)."""
        lo, hi = self.box(value)
        p = np.asarray(point, float)
        return (all(lo[i] - margin <= p[i] <= hi[i] + margin for i in range(2))
                and lo[2] - margin <= p[2] <= hi[2] + CARRY_HEIGHT_M)


def fixtures(task_key):
    return {name: Fixture(name, data) for name, data in _all().get(task_key, {}).items()}
