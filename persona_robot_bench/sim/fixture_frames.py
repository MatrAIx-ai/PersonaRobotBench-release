"""Simulator-free frame math for measured and assisted fixture joints."""
import numpy as np

from ..kinematics import matrix_to_quat


def measured_fixture_value(config, world_pose, parent_pose=None):
    """Read a child joint in its measured parent's frame, as the native adapter does."""
    from scripts.task_kit import joint_value
    pose = np.asarray(world_pose, float)
    relative = config
    if config.get("parent_fixture"):
        if parent_pose is None:
            raise ValueError("a child fixture requires its measured parent pose")
        pose = np.linalg.inv(parent_pose) @ pose
        relative = dict(config, link_initial_position=config.get("parent_offset", [0, 0, 0]))
    return float(joint_value(relative, pose[:3, 3].tolist(), matrix_to_quat(pose[:3, :3]).tolist()))


def parent_motion(parent_pose=None, authored_parent_pose=None):
    """Rigid motion taking the parent's authored frame to its measured frame."""
    if parent_pose is None and authored_parent_pose is None:
        return np.eye(4)
    if parent_pose is None or authored_parent_pose is None:
        raise ValueError("both measured and authored parent poses are required")
    return np.asarray(parent_pose, float) @ np.linalg.inv(authored_parent_pose)


def fixture_motion_delta(model, old_value, value, parent_pose=None, authored_parent_pose=None):
    """Increment a joint around its current parent-transformed axis and pivot.

    ``model`` is the original scene-authored fixture model, independent of any
    temporary contact-target override used by a skill. Conjugating the motion
    preserves the child joint's pivot when its parent translates or rotates.
    """
    delta = model.transform(value) @ np.linalg.inv(model.transform(old_value))
    parent = parent_motion(parent_pose, authored_parent_pose)
    return parent @ delta @ np.linalg.inv(parent)
