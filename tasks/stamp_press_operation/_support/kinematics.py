"""USD-joint-frame forward/inverse kinematics for the contributed fixed-base G1.

This module never authors robot or task poses. It builds a numerical model from
USD physics joint frames and returns joint-position targets to a controller.
Quaternion convention at the API boundary is wxyz; scipy uses xyzw internally.
"""
from dataclasses import dataclass
import math
from typing import Mapping

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def transform(position=(0., 0., 0.), quaternion=(1., 0., 0., 0.)):
    result = np.eye(4)
    q = np.asarray(quaternion, dtype=float)
    result[:3, :3] = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
    result[:3, 3] = position
    return result


def usd_quaternion(value):
    return np.array([value.GetReal(), *value.GetImaginary()], dtype=float)


def usd_transform(stage, path):
    """Read a USD transform as a column-vector matrix, without changing the stage."""
    from pxr import Usd, UsdGeom
    return np.asarray(UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=float).T


@dataclass(frozen=True)
class Joint:
    name: str
    parent: str
    child: str
    frame_parent: np.ndarray
    frame_child_inverse: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float
    movable: bool

    def child_pose(self, parent_pose, position):
        motion = np.eye(4)
        if self.movable:
            motion[:3, :3] = Rotation.from_rotvec(self.axis * position).as_matrix()
        return parent_pose @ self.frame_parent @ motion @ self.frame_child_inverse


class USDJointKinematics:
    """Read G1's actual joint tree and evaluate it independently of PhysX.

    Build once before physics starts. Pass the measured fixed pelvis pose when
    constructing, or leave root_pose absent to use its authored world pose.
    """

    def __init__(self, stage, robot_path="/World/Robot", root_link="pelvis", root_pose=None):
        from pxr import Usd, UsdPhysics
        self.root_path = robot_path + "/" + root_link
        self.root_pose = usd_transform(stage, self.root_path) if root_pose is None else np.array(root_pose, dtype=float)
        self.by_child = {}
        self.by_name = {}
        for prim in Usd.PrimRange(stage.GetPrimAtPath(robot_path)):
            movable = prim.IsA(UsdPhysics.RevoluteJoint)
            if not movable and not prim.IsA(UsdPhysics.FixedJoint):
                continue
            joint = UsdPhysics.Joint(prim)
            parents, children = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
            if not parents or not children:
                continue  # External base anchor, represented by self.root_pose.
            axis = str(UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get()) if movable else "X"
            lower = math.radians(UsdPhysics.RevoluteJoint(prim).GetLowerLimitAttr().Get()) if movable else 0.
            upper = math.radians(UsdPhysics.RevoluteJoint(prim).GetUpperLimitAttr().Get()) if movable else 0.
            def joint_frame(position_attr, rotation_attr):
                pos = position_attr.Get()
                rot = rotation_attr.Get()
                return transform(pos if pos is not None else (0., 0., 0.), usd_quaternion(rot) if rot is not None else (1., 0., 0., 0.))
            model = Joint(
                name=prim.GetName(), parent=str(parents[0]), child=str(children[0]),
                frame_parent=joint_frame(joint.GetLocalPos0Attr(), joint.GetLocalRot0Attr()),
                frame_child_inverse=np.linalg.inv(joint_frame(joint.GetLocalPos1Attr(), joint.GetLocalRot1Attr())),
                axis=np.eye(3)["XYZ".index(axis)], lower=lower, upper=upper, movable=movable)
            self.by_child[model.child] = model
            self.by_name[model.name] = model

    def chain(self, link_path):
        result, current, seen = [], link_path, set()
        while current != self.root_path:
            if current in seen:
                raise ValueError("Cycle in robot joint graph at " + current)
            seen.add(current)
            if current not in self.by_child:
                raise ValueError("No joint chain to link " + current)
            joint = self.by_child[current]
            result.append(joint)
            current = joint.parent
        return list(reversed(result))

    def fk(self, joint_positions: Mapping[str, float], link_path, local_point=None):
        result = self.root_pose.copy()
        for joint in self.chain(link_path):
            result = joint.child_pose(result, float(joint_positions.get(joint.name, 0.)))
        if local_point is not None:
            return (result @ np.r_[local_point, 1.])[:3]
        return result

    def solve(self, link_path, target_position, start_positions, controlled_joints,
              local_point=(0., 0., 0.), target_rotation=None, orientation_weight=.12,
              regularization=.001, max_nfev=180, position_tolerance=.005, joint_bounds=None):
        """Bounded numerical IK; raises if requested contact pose is unreachable.

        Orientation residuals are axis-angle radians scaled into meter units.
        Small posture regularization avoids unnecessary redundant-arm motion.
        Optional joint_bounds further restrict the physical joint limits for
        task-specific posture clearance. The caller must independently check
        collision/path feasibility in PhysX.
        """
        names = list(controlled_joints)
        lower = np.array([self.by_name[name].lower for name in names]) + 1e-5
        upper = np.array([self.by_name[name].upper for name in names]) - 1e-5
        lower = np.where(np.isfinite(lower), lower, -2. * math.pi)
        upper = np.where(np.isfinite(upper), upper, 2. * math.pi)
        if joint_bounds:
            for i, name in enumerate(names):
                if name in joint_bounds:
                    lower[i] = max(lower[i], float(joint_bounds[name][0]))
                    upper[i] = min(upper[i], float(joint_bounds[name][1]))
        if np.any(lower >= upper):
            raise ValueError("Empty IK joint bound interval")
        q0 = np.clip(np.array([start_positions.get(name, 0.) for name in names]), lower, upper)
        target = np.asarray(target_position, dtype=float)
        desired_rotation = None if target_rotation is None else np.asarray(target_rotation, dtype=float)
        point = np.r_[local_point, 1.]
        positions = dict(start_positions)

        def residual(q):
            positions.update(zip(names, q))
            pose = self.fk(positions, link_path)
            values = [((pose @ point)[:3] - target)]
            if desired_rotation is not None:
                values.append(orientation_weight * Rotation.from_matrix(desired_rotation @ pose[:3, :3].T).as_rotvec())
            values.append(regularization * (q - q0))
            return np.concatenate(values)

        result = least_squares(residual, q0, bounds=(lower, upper), max_nfev=max_nfev,
                               ftol=1e-10, xtol=1e-10, gtol=1e-10)
        positions.update(zip(names, result.x))
        pose = self.fk(positions, link_path)
        position_error = float(np.linalg.norm((pose @ point)[:3] - target))
        orientation_error = (None if desired_rotation is None else
                             float(np.linalg.norm(Rotation.from_matrix(desired_rotation @ pose[:3, :3].T).as_rotvec())))
        metadata = {"position_error_m": position_error, "orientation_error_rad": orientation_error,
                    "optimizer_success": bool(result.success), "evaluations": result.nfev}
        if not np.isfinite(result.x).all() or position_error > position_tolerance:
            raise ValueError(f"Unreachable IK target {target.tolist()}: {metadata}")
        return dict(zip(names, result.x.tolist())), metadata
