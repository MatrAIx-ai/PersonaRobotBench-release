"""The advertised kinematic-base assist for floating robot articulations.

Commands are applied before simulation, never to measured post-step poses.
This is assisted support, not a balance controller or unassisted locomotion.
"""
import numpy as np

from ..kinematics import matrix_to_quat


def world_anchor_paths(stage, robot_path="/World/Robot"):
    """Active, enabled fixed joints connecting this robot to the world."""
    from pxr import UsdPhysics
    anchors = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.FixedJoint):
            continue
        joint = UsdPhysics.FixedJoint(prim)
        if joint.GetJointEnabledAttr().Get() is False:
            continue
        bodies = [joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()]
        for world, body in (bodies, bodies[::-1]):
            if not world and any(str(path) == robot_path or str(path).startswith(robot_path + "/") for path in body):
                anchors.append(str(prim.GetPath()))
    return tuple(anchors)


def write_root_pose(robot, matrix):
    matrix = np.asarray(matrix, float)
    robot.set_world_poses(positions=[matrix[:3, 3].tolist()],
                          orientations=[matrix_to_quat(matrix[:3, :3]).tolist()])


class KinematicBaseSupport:
    """Hold the latest commanded root before each step of an assisted episode."""
    def __init__(self, robot, anchor_paths=(), permitted=True):
        self.robot = robot
        self.anchor_paths = tuple(anchor_paths)
        self.permitted = bool(permitted)
        self.requested = False
        self.command = None
        self.applied_steps = 0

    @property
    def active(self):
        return self.requested and self.permitted and not self.anchor_paths

    def configure(self, enabled):
        self.requested = bool(enabled)

    def set_command(self, matrix):
        self.command = np.array(matrix, float, copy=True)

    def before_step(self):
        if not self.active or self.command is None:
            return False
        write_root_pose(self.robot, self.command)
        self.robot.set_velocities(linear_velocities=[[0., 0., 0.]], angular_velocities=[[0., 0., 0.]])
        self.applied_steps += 1
        return True

    def disclosure(self):
        return {"kind": "kinematic_root_support", "requested": self.requested,
                "applied": self.active, "authored_world_anchors": list(self.anchor_paths),
                "application": "Before every PhysX substep, including reset settling: latest commanded root pose "
                               "and zero root linear/angular velocity. No post-step pose correction.",
                "scope": "Assisted floating-base control only; fixed-base and native speaker episodes unchanged.",
                "unassisted_balance": False}
