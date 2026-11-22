"""Declared hardware motor capabilities; no object targets or grasp solutions."""
from __future__ import annotations

import copy
import math
import re

CAPABILITY_VERSION = "arctic.mounted_hand_motor_capabilities/1"
WRIST_JOINT_NAMES = ("wrist_rx", "wrist_ry", "wrist_rz")
WRIST_ROTATION_ORDER = "serial intrinsic XYZ before the fixed source palm mount orientation"
WRIST_LIMIT_RAD = math.pi
MOTOR_ZERO_EPS_RAD = 1e-12


def reviewed_close_positions(source_hand_joints, hand_joint_limits_rad, fraction):
    """Scale the initial posture, explicitly canonicalizing numerical zero only.

    Retargeted inputs occasionally contain signed roundoff around 1e-18 at a
    zero joint stop. Source arrays and physical limits remain unchanged. This
    is not a generic boundary clamp: any other out-of-range target is rejected.
    """
    if not _number(fraction) or not 0 <= fraction <= 1:
        raise ValueError("Closing fraction must lie in [0,1]")
    positions, corrections = {}, {}
    for name, (lower, upper) in hand_joint_limits_rad.items():
        source = source_hand_joints.get(name)
        if not _number(source):
            raise ValueError("Closing posture lacks a finite native finger target")
        unrounded = float(source) * fraction
        command = unrounded
        if lower <= 0 <= upper and unrounded != 0 and abs(unrounded) <= MOTOR_ZERO_EPS_RAD:
            command = 0.0
            corrections[name] = {"unrounded_target_rad": unrounded,
                                 "commanded_target_rad": command,
                                 "absolute_zero_epsilon_rad": MOTOR_ZERO_EPS_RAD}
        if not lower <= command <= upper:
            raise ValueError("Reviewed closing primitive exceeds original hand joint limits")
        positions[name] = command
    return positions, corrections


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def motor_capabilities(hand_joint_limits_rad, *, wrist_enabled=True):
    value = {"version": CAPABILITY_VERSION, "wrist_enabled": wrist_enabled,
             "wrist_joint_names": list(WRIST_JOINT_NAMES) if wrist_enabled else [],
             "wrist_limits_rad": [-WRIST_LIMIT_RAD, WRIST_LIMIT_RAD] if wrist_enabled else [],
             "wrist_rotation_order": WRIST_ROTATION_ORDER if wrist_enabled else None,
             "finger_joint_limits_rad": copy.deepcopy(hand_joint_limits_rad)}
    return validate_motor_capabilities(value)


def validate_motor_capabilities(value):
    expected = {"version", "wrist_enabled", "wrist_joint_names", "wrist_limits_rad",
                "wrist_rotation_order", "finger_joint_limits_rad"}
    if (not isinstance(value, dict) or set(value) != expected
            or value["version"] != CAPABILITY_VERSION
            or type(value["wrist_enabled"]) is not bool):
        raise ValueError("Unknown or incomplete mounted-hand motor capabilities")
    wrist = value["wrist_enabled"]
    if (value["wrist_joint_names"] != (list(WRIST_JOINT_NAMES) if wrist else [])
            or value["wrist_limits_rad"] != ([-WRIST_LIMIT_RAD, WRIST_LIMIT_RAD] if wrist else [])
            or value["wrist_rotation_order"] != (WRIST_ROTATION_ORDER if wrist else None)):
        raise ValueError("Wrist motor frame, names or limits differ from the declared hardware")
    limits = value["finger_joint_limits_rad"]
    if not isinstance(limits, dict) or not limits or len(limits) > 40:
        raise ValueError("Actual native finger joint limits are required")
    for name, pair in limits.items():
        if (not isinstance(name, str) or not re.fullmatch(r"right_[A-Za-z0-9_]+", name)
                or not isinstance(pair, list) or len(pair) != 2
                or not all(_number(v) for v in pair)
                or not -2 * math.pi <= pair[0] <= 0 <= pair[1] <= 2 * math.pi):
            raise ValueError("Invalid native finger name or motor limits")
    return copy.deepcopy(value)


def validated_hand_commands(commands, hand_joint_limits_rad):
    """Return explicit partial finger targets; never clamp or fill commands."""
    if not isinstance(commands, list) or not 1 <= len(commands) <= len(hand_joint_limits_rad):
        raise ValueError("Supply a bounded nonempty list of actual finger targets")
    targets = {}
    for command in commands:
        if not isinstance(command, dict) or set(command) != {"joint", "position_rad"}:
            raise ValueError("Finger commands contain only joint and position_rad")
        name, target = command["joint"], command["position_rad"]
        if (not isinstance(name, str) or name not in hand_joint_limits_rad
                or name in targets or not _number(target)):
            raise ValueError("Unknown, duplicate or nonfinite native finger target")
        lower, upper = hand_joint_limits_rad[name]
        if not lower <= target <= upper:
            raise ValueError("Finger target exceeds the original native joint limits")
        targets[name] = target
    return targets


def add_wrist_stage(stage, last_body, center, body_factory):
    """Author three driven robot joints at reset, without touching any object.

    The caller's existing factory creates gravity-disabled carriage bodies.
    Zero joint angles preserve the original fixed palm orientation. Policy
    commands, not this authoring function, choose subsequent wrist rotations.
    """
    from pxr import Sdf, UsdPhysics
    for name, axis in zip(WRIST_JOINT_NAMES, "XYZ"):
        current = body_factory("/World/Fixture/" + name + "_body", center)
        joint = UsdPhysics.RevoluteJoint.Define(stage, "/World/Fixture/" + name)
        joint.CreateBody0Rel().SetTargets([last_body.GetPath()])
        joint.CreateBody1Rel().SetTargets([current.GetPath()])
        joint.CreateAxisAttr(axis)
        joint.CreateLowerLimitAttr(-180.)
        joint.CreateUpperLimitAttr(180.)
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(30.)
        drive.CreateDampingAttr(4.)
        drive.CreateMaxForceAttr(6.)
        drive.CreateTargetPositionAttr(0.)
        joint.GetPrim().AddAppliedSchema("PhysicsJointStateAPI:angular")
        joint.GetPrim().CreateAttribute("state:angular:physics:position", Sdf.ValueTypeNames.Float).Set(0.)
        last_body = current
    return last_body

