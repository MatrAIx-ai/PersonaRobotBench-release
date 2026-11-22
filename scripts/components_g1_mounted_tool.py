"""Native G1 joint targets for an explicitly fixed palm/tool attachment.

This is a controller for the authored material component. It never replaces,
retimes or writes source motion, and it never commands tool or material poses.
The complete path is checked before any returned joint targets are actuated.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

PALM = '/World/Robot/left_hand/left_hand_palm_link'
VERSION = 'g1_mounted_tool_full_pose_v1'


def sample_joint_path(keyframes, elapsed_s, duration_s, *, max_rate=.45):
    """Sample the existing piecewise-linear path with its smoothstep velocity.

    Pass the executed duration (tick count times physics dt), not an unrounded
    requested duration, to preserve the existing ``tick/ticks`` position law.
    The derivative uses the segment to the right of an internal knot; the
    original linear path has discontinuous velocity at those knots. Velocity
    is zero at/beyond either endpoint. These are drive targets, not state writes.
    """
    keys = np.asarray(keyframes, float)
    if (keys.ndim != 2 or keys.shape[0] < 2 or keys.shape[1] < 1
            or not np.isfinite(keys).all()
            or not np.isfinite([elapsed_s, duration_s, max_rate]).all()
            or duration_s <= 0 or not 0 < max_rate <= .45):
        raise ValueError('Invalid native joint path sample or rate bound')
    slopes = np.diff(keys, axis=0)*(len(keys)-1)
    if 1.5*float(np.abs(slopes).max())/duration_s > max_rate+1e-12:
        raise ValueError('Native joint path exceeds the commanded rate bound for this duration')
    t = float(np.clip(elapsed_s/duration_s, 0., 1.))
    u = t*t*(3-2*t)*(len(keys)-1)
    low = min(int(u), len(keys)-2)
    fraction = u-low
    position = keys[low]*(1-fraction)+keys[low+1]*fraction
    velocity = slopes[low]*(6*t*(1-t)/duration_s)
    return position, velocity


def gravity_biased_targets(reference, gravity, stiffness, max_effort, limits,
                           previous, dt, *, max_rate=.45):
    """Experimental position-drive feedforward, with native caps retained.

    ``gravity`` is the native torque required to counteract gravity and
    ``stiffness`` is the live drive gain in torque/radian. A G/K target bias
    supplies that torque through the existing implicit, force-limited drive.
    This function never changes drive gains, effort limits or physical poses.
    It is used by the isolated probe until physical qualification is complete.
    """
    q, g, k, effort, last = [np.asarray(x, float) for x in
                            (reference, gravity, stiffness, max_effort, previous)]
    bounds = np.asarray(limits, float)
    if (q.ndim != 1 or any(x.shape != q.shape for x in (g, k, effort, last))
            or bounds.shape != (len(q), 2)
            or not np.isfinite(np.r_[q, g, k, effort, last, bounds.ravel(), dt, max_rate]).all()
            or np.any(k <= 0) or np.any(effort <= 0)
            or np.any(bounds[:, 0] >= bounds[:, 1]) or dt <= 0 or max_rate <= 0):
        raise ValueError('Invalid native gravity-compensation input or zero drive stiffness')
    if np.any(last < bounds[:, 0]) or np.any(last > bounds[:, 1]):
        raise ValueError('Previous commanded target is outside native joint limits')
    bias = np.clip(g, -effort, effort)/k
    desired = np.clip(q+bias, bounds[:, 0], bounds[:, 1])
    return np.clip(desired, last-max_rate*dt, last+max_rate*dt)


def retainer_release_geometry(*, diagonal=False, corner_transfers=False):
    """Clear the native G1 hand, rather than parking a cup in its sweep.

    Native USD FK over all four cardinal strokes places the highest robot
    collider under the cup below z=1.278 m. The unchanged cup starts at .874 m
    and has .025 m half-height: .46 m lift leaves >.031 m vertical clearance.
    Existing optional diagonal strokes reach below 1.284 m, leaving >.025 m.
    Local corner paths audited from initial and prior diagonal postures reach
    below 1.287 m; their declared 1.290 m bound leaves at least .019 m.
    The initial G1 pose is outside the entire vertical release corridor.
    """
    return dict(release_lift_m=.46, upper_limit_m=.48,
                robot_swept_height_bound_m=1.290 if corner_transfers else 1.284 if diagonal else 1.278,
                minimum_overhead_clearance_m=.019 if corner_transfers else .025 if diagonal else .031,
                reason='Physical retainer parks above the native G1 hand swept volume')


def tool_from_palm(palm, mount_position, mount_rotation):
    """Forward rigid attachment, with both mount coordinates in the palm frame."""
    palm = np.asarray(palm, float)
    return (palm[:3, 3] + palm[:3, :3] @ np.asarray(mount_position, float),
            palm[:3, :3] @ np.asarray(mount_rotation, float))


def palm_for_tool(position, rotation, mount_position, mount_rotation):
    """Invert the same attachment; a world-fixed offset is wrong during yaw."""
    palm_rotation = np.asarray(rotation, float) @ np.asarray(mount_rotation, float).T
    return (np.asarray(position, float) - palm_rotation @ np.asarray(mount_position, float),
            palm_rotation)


def orientation_error(quaternion_wxyz, target_yaw, *, target_rotation=None):
    q = np.asarray(quaternion_wxyz, float)
    if q.shape != (4,) or not np.isfinite(q).all() or not math.isfinite(target_yaw):
        raise ValueError('Mounted-tool orientation must be finite')
    actual = Rotation.from_quat([*q[1:], q[0]])
    desired = (Rotation.from_euler('z', target_yaw) if target_rotation is None
               else Rotation.from_matrix(np.asarray(target_rotation, float)))
    return float((desired.inv() * actual).magnitude())


def plan_joint_path(stage, names, measured_positions, target, target_yaw,
                    mount_position, mount_rotation, graph, *, samples=13, target_rotation=None):
    """Solve a tool-space line/orientation arc using native left arm/waist DOFs.

    Target tool rotation defaults to world Z yaw with a level blade; another
    mounted controller can provide its explicit world rotation matrix. Native
    joint limits are enforced by palm_ik; nonmoving joints retain measurements.
    A rejected pose returns no partial trajectory and performs no actuation.
    """
    from interaction_geometry import forward_kinematics, palm_ik

    start = np.asarray(measured_positions, float)
    goal = np.asarray(target, float)
    if (start.shape != (len(names),) or len(set(names)) != len(names)
            or goal.shape != (3,) or not np.isfinite(np.r_[start, goal, target_yaw]).all()
            or type(samples) is not int or samples < 2):
        raise ValueError('Invalid mounted-tool path input')
    current = dict(zip(names, start))
    palm = forward_kinematics(*graph, current)[PALM]
    initial_position, initial_rotation = tool_from_palm(palm, mount_position, mount_rotation)
    desired_rotation = (Rotation.from_euler('z', target_yaw).as_matrix() if target_rotation is None
                        else np.asarray(target_rotation, float))
    if (desired_rotation.shape != (3, 3) or not np.isfinite(desired_rotation).all()
            or not np.allclose(desired_rotation.T @ desired_rotation, np.eye(3), atol=1e-7)
            or not np.isclose(np.linalg.det(desired_rotation), 1., atol=1e-7)):
        raise ValueError('Mounted-tool target must be a rigid rotation')
    rotations = Slerp([0., 1.], Rotation.from_matrix([initial_rotation, desired_rotation]))
    keys = [start.copy()]
    errors = []
    for weight in np.linspace(0., 1., samples)[1:]:
        tool_position = initial_position * (1. - weight) + goal * weight
        tool_rotation = rotations(weight).as_matrix()
        position, rotation = palm_for_tool(tool_position, tool_rotation, mount_position, mount_rotation)
        current, error = palm_ik(stage, current, 'left', position, rotation, graph, movable_waist=True)
        actual = forward_kinematics(*graph, current)[PALM]
        actual_position, actual_rotation = tool_from_palm(actual, mount_position, mount_rotation)
        position_error = float(np.linalg.norm(actual_position - tool_position))
        rotation_error = float(Rotation.from_matrix(tool_rotation.T @ actual_rotation).magnitude())
        if (not np.isfinite([*current.values(), position_error, rotation_error]).all()
                or error['position_m'] > .006 or position_error > .006 or rotation_error > .03):
            raise RuntimeError('IK mounted-tool pose error ' + str(dict(
                tool_position_m=position_error, tool_rotation_rad=rotation_error, palm=error)))
        keys.append([current[name] for name in names])
        errors.append(dict(tool_position_m=position_error, tool_rotation_rad=rotation_error))
    keys = np.asarray(keys, float)
    # The caller samples a smoothstep time law; its maximum derivative is 1.5.
    # Bound every linear segment, including a short, fast local IK transition.
    maximum_slope = float(np.abs(np.diff(keys, axis=0)).max()) * (len(keys) - 1)
    minimum_duration = 1.5 * maximum_slope / .45
    return keys, minimum_duration, errors
