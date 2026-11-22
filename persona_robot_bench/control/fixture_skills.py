"""Choose a real fixture contact surface while retaining the existing operate skill.

The default fixture handle heuristic can average symmetric panel corners onto
the hinge, or choose the unreachable top of a vertical lift. ``operate_handle``
lets the planner select a different surface on an existing collision cube. It
does not change geometry or physics: the usual approach, near-contact hold,
hand-following joint drive, release, and episode checks still execute.
"""
import functools

import numpy as np

from . import skills


@functools.lru_cache(maxsize=64)
def _collision_cubes(scene, link_path):
    from pxr import Usd, UsdGeom, UsdPhysics
    stage = Usd.Stage.Open(scene)
    if stage is None:
        raise skills.SkillFailed("could not read fixture collision geometry")
    link = stage.GetPrimAtPath(link_path)
    if not link:
        raise skills.SkillFailed("fixture link missing from scene")
    xforms = UsdGeom.XformCache()
    cubes = []
    for prim in Usd.PrimRange(link):
        if not prim.IsA(UsdGeom.Cube) or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        half = float(UsdGeom.Cube(prim).GetSizeAttr().Get()) / 2
        cubes.append({"path": str(prim.GetPath()), "half": half,
                      "matrix": np.asarray(xforms.GetLocalToWorldTransform(prim)).T})
    return cubes


def _cubes(task, fixture):
    from ..task_api import scene_path
    return _collision_cubes(str(scene_path(task.entry, task.config)), task.config["fixtures"][fixture]["link_path"])


def _parent_motion(task, fixture, values):
    parent = task.config["fixtures"][fixture].get("parent_fixture")
    if parent is None:
        return np.eye(4)
    return _parent_motion(task, parent, values) @ task.fixtures[parent].transform(values[parent])


def _motion(task, fixture, values):
    return _parent_motion(task, fixture, values) @ task.fixtures[fixture].transform(values[fixture])


def _surface_match(cubes, motion, point, outward, tolerance_m=0.005):
    """Require a point on an actual cube face, not the empty space in a link AABB."""
    for cube in cubes:
        matrix = motion @ cube["matrix"]
        local = (np.linalg.inv(matrix) @ np.append(point, 1))[:3]
        half = cube["half"]
        for axis in range(3):
            for sign in (-1, 1):
                nearest = np.clip(local, -half, half)
                nearest[axis] = sign * half
                world = (matrix @ np.append(nearest, 1))[:3]
                normal = np.linalg.inv(matrix[:3, :3]).T[:, axis] * sign
                normal /= np.linalg.norm(normal)
                if np.linalg.norm(point - world) <= tolerance_m and normal @ outward > 0.7:
                    return cube["path"]
    return None


class _ExplicitHandle:
    def __init__(self, model, parent_motion, value, position, outward):
        self.model, self.parent_motion = model, parent_motion
        self.origin = (parent_motion @ np.append(model.origin, 1))[:3]
        self.axis = parent_motion[:3, :3] @ model.axis
        inverse = np.linalg.inv(self.transform(value))
        self.local_position = inverse @ np.append(position, 1)
        self.local_outward = inverse[:3, :3] @ outward

    def __getattr__(self, name):
        return getattr(self.model, name)

    def transform(self, value):
        return self.parent_motion @ self.model.transform(value)

    def points(self, value):
        matrix = self.transform(value)
        return self.model.corners @ matrix[:3, :3].T + matrix[:3, 3]

    def box(self, value):
        points = self.points(value)
        return points.min(axis=0), points.max(axis=0)

    def handle(self, value, fraction=1.0):
        matrix = self.transform(value)
        return (matrix @ self.local_position)[:3], matrix[:3, :3] @ self.local_outward


def operate_handle(env, fixture, value, handle_position, outward, speed=None, profile="smoothstep", strokes=4):
    """Operate at a specified *current world-space surface* and outward normal.

    Inputs must match a collision-cube face within 5 mm. Parent fixture motion is
    included, so adjusting a monitor's yaw or a mirror's height does not leave its
    child handle at the authored position. No measured state or scene is written
    by this adapter; only the existing contact-assisted operate skill drives it.
    """
    model = env.task.fixtures.get(fixture)
    if model is None:
        raise skills.SkillFailed(f"unknown fixture {fixture!r}")
    point, normal = np.asarray(handle_position, float), np.asarray(outward, float)
    if point.shape != (3,) or normal.shape != (3,) or not np.isfinite([point, normal]).all():
        raise skills.SkillFailed("handle_position and outward must be finite 3-vectors")
    length = np.linalg.norm(normal)
    if length < 1e-6:
        raise skills.SkillFailed("handle outward normal must be nonzero")
    normal = normal / length
    values = {name: env.backend.fixture_value(name) for name in env.task.fixture_names}
    parent = _parent_motion(env.task, fixture, values)
    collider = _surface_match(_cubes(env.task, fixture), parent @ model.transform(values[fixture]), point, normal)
    if collider is None:
        raise skills.SkillFailed("explicit handle is not on a collision-cube face with the supplied outward normal")
    chosen = _ExplicitHandle(model, parent, values[fixture], point, normal)
    env.recorder.event(env.elapsed, "fixture_handle_selected", fixture=fixture, collider=collider,
                       position=point.tolist(), outward=normal.tolist())
    # The override changes only the contact target used by the planner. Restore it
    # even on a failed approach, timeout, or recursive regrasp.
    env.task.fixtures[fixture] = chosen
    try:
        skills.operate(env, fixture, value, speed=speed, profile=profile, strokes=strokes)
    finally:
        env.task.fixtures[fixture] = model


# These are contact surfaces on authored collision cubes, not fixture goal values.
# Coordinates are fractions of the full cube width in its local geometry frame.
_CONTACTS = {
    "auxiliary_table": {"height": ("Part0", [-0.2, -0.5, 0])},
    "mirror_adjustment": {"height": ("Part0", [0, -0.5, 0]), "tilt": ("Part0", [0.25, -0.5, -0.25])},
    "curtain_positioning": {"left": ("Part1", [0, -0.5, 0]), "right": ("Part1", [0, -0.5, 0])},
    "laundry_airer_setup": {"left_wing": ("Part0", [0, -0.5, 0]), "right_wing": ("Part0", [0, -0.5, 0])},
    "monitor_adjustment": {"tilt": ("Part0", [0.25, -0.5, -0.3])},
}


def handle_guidance(task, object_state):
    """Return current measured-joint contact suggestions; the model chooses actions."""
    contacts = _CONTACTS.get(task.key, {})
    if not contacts:
        return {}
    values = {name: object_state[name]["joint_position"] for name in task.fixture_names}
    candidates = []
    for fixture, (part, local) in contacts.items():
        cube = next((c for c in _cubes(task, fixture) if c["path"].endswith("/" + part)), None)
        if cube is None:
            continue
        matrix = _motion(task, fixture, values) @ cube["matrix"]
        position = (matrix @ np.append(np.asarray(local) * (2 * cube["half"]), 1))[:3]
        normal = np.linalg.inv(matrix[:3, :3]).T @ np.array([0, -1., 0])
        normal /= np.linalg.norm(normal)
        candidates.append({"fixture": fixture, "handle_position": position.tolist(), "outward": normal.tolist(),
                           "collider": cube["path"]})
    return {"skill": "operate_handle", "candidates": candidates,
            "semantics": "Use these current world-space contact surfaces with the desired joint value. "
                         "The existing operate skill still approaches, holds, follows and releases the fixture. "
                         "Refresh the contact after moving a parent fixture; do not reuse old coordinates.",
            "evidence": "Initial contact probes reached85B height,95B height,98B left wing and100A tilt "
                        "with faithful CPU geometry. These are not physical passes; full tasks and other "
                        "personas still require recorded physics.96A left reached its setting but had arm penetration."}
