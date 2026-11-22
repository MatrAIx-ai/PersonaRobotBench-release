"""Benchmark adapter for task 56 (laptop_lid): hand-driven lid opening and expert plan.

The laptop lid hinge is passive and neither ``operate`` (no fixtures) nor generic garment
``fold`` drives laptop lids, leaving persona B's open-lid preference unreachable. ``open_lid``
exposes a contact-bounded hand pull to external controllers and the reference expert.
"""
import copy
from contextlib import ExitStack, contextmanager
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

# Load under an isolated module name so multi-task processes never reuse a cached `task_logic`.
_spec = importlib.util.spec_from_file_location(
    "_laptop_lid_native", Path(__file__).resolve().parent / "task_logic.py"
)
_logic = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_logic)

ROOT = _logic.ROOT
CONFIG = _logic.CONFIG
PERSONAS = _logic.PERSONAS
CRITERIA = _logic.CRITERIA
read_config = _logic.read_config
initial_state = _logic.initial_state
reference_state = _logic.reference_state
make_observation = _logic.make_observation
evaluate = _logic.evaluate
rotation = _logic.rotation

_LIMITS_DEG = CONFIG["objects"]["laptop"]["fold_joints"]["lid"]["limits_deg"]
# Farthest the commanded hand angle may lead the measured passive lid while pulling.
LEAD_MAX_RAD = math.radians(13)
# Max per-tick lead increment so commands stay smooth and quasi-static under PD control.
LEAD_STEP_RAD = math.radians(0.75)
# Arc beyond the requested angle that the chosen stance must reach.
REACH_RESERVE_RAD = math.radians(15)

BRACE_LOCAL = (0.168, -0.025, 0.033)
LID_LOCAL = (0.14, -0.19, 0.032)

external_action_schemas = [
    {
        "type": "object",
        "properties": {
            "skill": {"type": "string", "enum": ["open_lid"]},
            "angle_deg": {
                "type": "number",
                "minimum": 0.0,
                "maximum": float(-_LIMITS_DEG[0]),
            },
        },
        "required": ["skill", "angle_deg"],
        "additionalProperties": False,
    }
]


def _lid_point(matrix, angle, local):
    """World point on the rotating lid, relative to its authored hinge frame."""
    import numpy as np

    c, s = math.cos(angle), math.sin(angle)
    rot = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    hinge = np.asarray(CONFIG["objects"]["laptop"]["fold_joints"]["lid"]["hinge"])
    return (matrix @ np.append(hinge + rot @ local, 1.0))[:3]


def _physical_grasp(env, side, link_path, link_matrix, base=False):
    """A contact-bounded, temporary PhysX grasp; no link or hinge pose writes."""
    import numpy as np
    from persona_robot_bench.control import g1
    from persona_robot_bench.control.skills import SkillFailed

    palm = env.backend.link_pose(g1.PALM[side])
    contact = np.append(env.tcp_pose(side)["position"], 1.0)
    local_palm = (np.linalg.inv(palm) @ contact)[:3]
    local_link = (np.linalg.inv(link_matrix) @ contact)[:3]
    # Recheck the measured panel after closing the fingers; contact may have moved it.
    center, half = ([0, 0, 0], [0.16, 0.11, 0.006]) if base else ([0, -0.105, 0.003], [0.16, 0.105, 0.003])
    gap = np.maximum(np.abs(local_link - center) - half, 0.0)
    if np.linalg.norm(gap) > env.grasp_distance:
        raise SkillFailed("open_lid: hand lost contact with the lid during closure")
    import omni.usd
    from pxr import Gf, UsdPhysics

    stage = omni.usd.get_context().get_stage()
    path = "/World/LaptopBaseHandGrasp" if base else "/World/LaptopLidHandGrasp"
    try:
        joint = (UsdPhysics.FixedJoint if base else UsdPhysics.SphericalJoint).Define(stage, path)
        joint.CreateBody0Rel().SetTargets([env.backend.link_paths[g1.PALM[side]]])
        joint.CreateBody1Rel().SetTargets([link_path])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*map(float, local_palm)))
        joint.CreateLocalPos1Attr(Gf.Vec3f(*map(float, local_link)))
        if base:
            from persona_robot_bench.kinematics import matrix_to_quat
            for body, frame in ((0, palm), (1, link_matrix)):
                q = matrix_to_quat(frame[:3, :3].T)
                getattr(joint, f"CreateLocalRot{body}Attr")(Gf.Quatf(float(q[0]), Gf.Vec3f(*map(float, q[1:]))))
        joint.CreateExcludeFromArticulationAttr(True)
        joint.CreateCollisionEnabledAttr(False)
    except Exception as exc:
        stage.RemovePrim(path)
        raise SkillFailed(f"open_lid: cannot create physical hand grasp: {exc}") from exc
    return stage, path


@contextmanager
def _grasp_collision_filter(env, side):
    """Exclude only hand/panel contacts while the temporary physical grasp holds.

    Fingers spanning a 6 mm lid can contact both laptop panels and clamp the hinge.
    Treat the hand and its grasped panel as one assisted grasp assembly, as for
    the joint's palm/panel exclusion. Furniture, robot wrists and panel/panel
    contacts stay enabled. Restore the exact prior USD relationship on every exit.
    """
    if not env.backend.physics:
        yield
        return
    import omni.usd
    from pxr import UsdPhysics

    stage = omni.usd.get_context().get_stage()
    targets = [CONFIG["objects"]["laptop"]["prim_path"],
               CONFIG["objects"]["laptop"]["fold_joints"]["lid"]["link_path"]]
    changed = []
    edit = stage.GetEditTarget()
    try:
        for name, path in env.backend.link_paths.items():
            if not name.startswith(side + "_hand_"):
                continue
            prim = stage.GetPrimAtPath(path)
            spec = edit.GetPrimSpecForScenePath(prim.GetPath())
            schemas = spec.GetInfo("apiSchemas") if spec and spec.HasInfo("apiSchemas") else None
            rel_path = str(prim.GetPath()) + ".physics:filteredPairs"
            rel_spec = edit.GetRelationshipSpecForScenePath(rel_path)
            targets_op = rel_spec.GetInfo("targetPaths") if rel_spec and rel_spec.HasInfo("targetPaths") else None
            relation = prim.GetRelationship("physics:filteredPairs")
            prior = list(relation.GetTargets()) if relation else []
            changed.append((prim, schemas, rel_path, bool(rel_spec), targets_op))
            relation = UsdPhysics.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel()
            relation.SetTargets(prior + [target for target in targets if target not in map(str, prior)])
        yield
    finally:
        for prim, schemas, rel_path, had_relation, targets_op in reversed(changed):
            if had_relation and targets_op is not None:
                proxy = edit.GetRelationshipSpecForScenePath(rel_path).targetPathList
                proxy.ClearEdits()
                if targets_op.isExplicit:
                    proxy.explicitItems = targets_op.explicitItems
                else:
                    for kind in ("addedItems", "prependedItems", "appendedItems", "deletedItems", "orderedItems"):
                        setattr(proxy, kind, getattr(targets_op, kind))
            elif had_relation:
                prim.GetRelationship("physics:filteredPairs").ClearTargets(True)
                prim.CreateRelationship("physics:filteredPairs", custom=False)
            else:
                prim.RemoveProperty("physics:filteredPairs")
            # RemoveAPI authors a delete list-op, so restore the original local metadata.
            if schemas is None:
                prim.ClearMetadata("apiSchemas")
            else:
                prim.SetMetadata("apiSchemas", schemas)


def _hinge_rotation(matrix, angle):
    """World rotation of the lid about its measured hinge axis."""
    import numpy as np

    c, s = math.cos(angle), math.sin(angle)
    return matrix[:3, :3] @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) @ matrix[:3, :3].T


def _two_hand_joints(env, left, right, base=None, seed=None, right_rotation=None, left_rotation=None, rotation_weight=0.3):
    """Solve both grasp centres together so torso motion cannot drag the bracing hand."""
    from persona_robot_bench.control import g1, motion, stations
    from persona_robot_bench.kinematics import solve_ik

    targets = {}
    for side, point, rot in (("left", left, left_rotation), ("right", right, right_rotation)):
        targets[g1.PALM[side]] = {
            "position": point, "offset": g1.TCP_OFFSET[side],
            "rotation": rot if rot is not None else stations.hand_rotation("palm_down", (base or env.base)["yaw"], side),
            "rotation_weight": rotation_weight,
        }
    q, info = solve_ik(g1.model(), targets, {**(seed or env.targets), **g1.THUMB_TUCK},
                       g1.WAIST + g1.ARM["left"] + g1.ARM["right"],
                       base=motion.base_pose_matrix(base or env.base), posture=g1.HOME,
                       iterations=90, posture_weight=g1.POSTURE_WEIGHTS)
    return q, max(row["position_error_m"] for row in info.values())


def _bimanual_cruise(env, pre_left, pre_right, q_pre=None, speed=0.22):
    """Lift both hands clear of the desk in Cartesian space, then align onto vetted ``q_pre``.

    Phase 1 rises vertically out of the crouched post-walk fold with ramped ``rotation_weight``
    so elbows clear the desk side panel. Phase 2 transitions at ``cruise_z >= 0.96 m`` onto the
    elbow-up ``q_pre`` branch vetted by ``reachable``, keeping upper arms clear of the desk top.
    """
    import numpy as np
    from persona_robot_bench.control import g1, motion
    from persona_robot_bench.control.skills import SkillFailed, _tick

    tl0 = np.asarray(env.tcp_pose("left")["position"])
    tr0 = np.asarray(env.tcp_pose("right")["position"])
    heading = np.array([math.cos(env.base["yaw"]), math.sin(env.base["yaw"]), 0.0])
    left_dir = np.array([-heading[1], heading[0], 0.0])
    cruise_z = max(float(pre_left[2]), float(pre_right[2]), 0.96)
    chest = np.array([env.base["x"], env.base["y"], 0.0]) + 0.28 * heading + np.array([0.0, 0.0, cruise_z])
    lift_l = chest + 0.16 * left_dir
    lift_r = chest - 0.16 * left_dir

    l_pts = [
        tl0,
        np.array([tl0[0], tl0[1], max(tl0[2] + 0.26, 0.88)]) + 0.05 * heading,
        lift_l,
    ]
    r_pts = [
        tr0,
        np.array([tr0[0], tr0[1], max(tr0[2] + 0.26, 0.88)]) + 0.05 * heading,
        lift_r,
    ]

    for seg in range(len(l_pts) - 1):
        dist = max(float(np.linalg.norm(l_pts[seg + 1] - l_pts[seg])),
                   float(np.linalg.norm(r_pts[seg + 1] - r_pts[seg])))
        steps = max(8, int(30 * dist / speed))
        for k in range(1, steps + 1):
            s = motion.smoothstep(k / steps)
            lp = l_pts[seg] + (l_pts[seg + 1] - l_pts[seg]) * s
            rp = r_pts[seg] + (r_pts[seg + 1] - r_pts[seg]) * s
            rw = 0.0 if seg == 0 else 0.3 * s
            joints, error = _two_hand_joints(env, lp, rp, rotation_weight=rw)
            if error > 0.025:
                raise SkillFailed("open_lid: both hands cannot follow the grasp path")
            _tick(env, joints)
            env.arm.q.update(joints)

    if q_pre is None:
        q_pre, err_pre = _two_hand_joints(env, pre_left, pre_right, seed=g1.HOME)
        if err_pre > 0.025:
            raise SkillFailed("open_lid: both hands cannot follow the grasp path")
    above_l = np.array([pre_left[0], pre_left[1], cruise_z])
    above_r = np.array([pre_right[0], pre_right[1], cruise_z])
    q_above, err_above = _two_hand_joints(env, above_l, above_r, seed=q_pre)
    if err_above > 0.025:
        q_above = q_pre
    keys = g1.WAIST + g1.ARM["left"] + g1.ARM["right"]
    for q_goal in (q_above, q_pre):
        q0 = {k: float(env.targets.get(k, g1.HOME.get(k, 0.0))) for k in keys}
        max_delta = max(abs(q_goal[k] - q0[k]) for k in keys)
        steps = max(10, int(30 * max_delta / 1.8))
        for k in range(1, steps + 1):
            s = motion.smoothstep(k / steps)
            joints = {j: q0[j] + (q_goal[j] - q0[j]) * s for j in keys}
            _tick(env, joints)
            env.arm.q.update(joints)
    for _ in range(8):
        _tick(env)


def _paired_move(env, fixed, points, speed, side="right", right_rotation=None, left_rotation=None, retreat=False):
    from persona_robot_bench.control import motion
    from persona_robot_bench.control.skills import SkillFailed, _tick

    durations = motion.segment_durations(points, speed)
    t = 0.0
    while True:
        t += 1 / 30
        point, finished = motion.interpolate(points, durations, t)
        left, right = (fixed, point) if side == "right" else (point, fixed)
        joints, error = _two_hand_joints(env, left, right, right_rotation=right_rotation,
                                         left_rotation=left_rotation)
        if error > 0.025:
            if retreat:
                # An open-handed retreat ends where the coupled arms stop reaching; nothing is held.
                return
            raise SkillFailed("open_lid: both hands cannot follow the grasp path")
        _tick(env, joints)
        env.arm.q.update(joints)
        if finished:
            for _ in range(10):
                _tick(env, joints)
            return


@contextmanager
def _brace_base(env, matrix, pre_right=None, q_pre=None):
    """The left hand physically holds the base while the right hand opens the lid."""
    import numpy as np
    from persona_robot_bench.control import g1, stations
    from persona_robot_bench.control.skills import _hand, _move_tcp

    point = (matrix @ np.append(BRACE_LOCAL, 1.0))[:3]
    pre_left = point + matrix[:3, :3] @ [0.06, 0.0, 0.08]
    _hand(env, "left", 0.0, tuck_thumb=True)
    _hand(env, "right", 0.0, tuck_thumb=True)
    if pre_right is not None:
        _bimanual_cruise(env, pre_left, pre_right, q_pre=q_pre)
    else:
        rotation = stations.hand_rotation("palm_down", env.base["yaw"], "left")
        tcp = np.asarray(env.tcp_pose("left")["position"])
        cruise = max(tcp[2], pre_left[2]) + 0.04
        _move_tcp(env, "left", [tcp, [tcp[0], tcp[1], cruise], [pre_left[0], pre_left[1], cruise], pre_left],
                  0.20, rotation, settle=False)
    right = np.asarray(env.tcp_pose("right")["position"])
    tcp = np.asarray(env.tcp_pose("left")["position"])
    _paired_move(env, right, [tcp, point], 0.06, side="left")
    _hand(env, "left", 0.6, tuck_thumb=True)
    constraint = None
    with ExitStack() as clearance:
        try:
            if env.backend.physics:
                path = CONFIG["objects"]["laptop"]["prim_path"]
                constraint = _physical_grasp(env, "left", path, env.backend.object_matrix("laptop"), base=True)
                clearance.enter_context(_grasp_collision_filter(env, "left"))
            yield np.asarray(env.tcp_pose("left")["position"])
        finally:
            if constraint is not None:
                stage, path = constraint
                stage.RemovePrim(path)
            _hand(env, "left", 0.0, tuck_thumb=True)
        # Clear the thin panels before restoring ordinary hand contact.
        tcp = np.asarray(env.tcp_pose("left")["position"])
        right = np.asarray(env.tcp_pose("right")["position"])
        _paired_move(env, right, [tcp, tcp + matrix[:3, :3] @ [0.08, 0.0, 0.06]], 0.12,
                     side="left", left_rotation=env.backend.link_pose(g1.PALM["left"])[:3, :3],
                     right_rotation=env.backend.link_pose(g1.PALM["right"])[:3, :3], retreat=True)


def _advance_lead_target(env, matrix, current, angle, measured, lead, local, left, left_rotation, right_rotation, last_joints):
    """Step the arc lead smoothly toward ``angle`` and hold the furthest valid IK solution."""
    import numpy as np

    err_rad = angle - measured
    step = float(np.clip(0.08 * err_rad, -LEAD_STEP_RAD, LEAD_STEP_RAD))
    cand_lead = float(np.clip(lead + step, -LEAD_MAX_RAD, LEAD_MAX_RAD))
    cand_target = float(np.clip(angle + cand_lead, math.radians(_LIMITS_DEG[0]), math.radians(_LIMITS_DEG[1])))
    cand_joints, cand_err = _two_hand_joints(
        env, left, _lid_point(matrix, cand_target, local),
        left_rotation=left_rotation,
        right_rotation=_hinge_rotation(matrix, cand_target - current) @ right_rotation,
    )
    if cand_err <= 0.022:
        return cand_lead, cand_joints
    return lead, last_joints


def _pull_lid(env, angle):
    import numpy as np
    from persona_robot_bench.control import g1, motion, stations
    from persona_robot_bench.control.skills import (
        SkillFailed, _hand, _tick, move_base,
    )
    from persona_robot_bench.kinematics import pose_matrix

    state = env.backend.object_state()["laptop"]
    current = float(state["fold_angles_rad"]["lid"])
    if abs(current - angle) < math.radians(2):
        return
    matrix = env.backend.object_matrix("laptop")
    local = np.asarray(LID_LOCAL, dtype=float)
    start = _lid_point(matrix, current, local)
    pre_right = start + np.array([0.04, 0.0, 0.09])
    brace = (matrix @ np.append(BRACE_LOCAL, 1.0))[:3]
    pre_left = brace + matrix[:3, :3] @ [0.06, 0.0, 0.08]
    # The stance must reach both pre-grasp points and the full arc including lead reserve.
    reach_angles = np.linspace(current, max(angle - REACH_RESERVE_RAD, math.radians(_LIMITS_DEG[0])), 21)
    arc = [_lid_point(matrix, a, local) for a in reach_angles]
    side = "right"

    def reachable(station):
        base_mat = motion.base_pose_matrix(station)
        q_pre, err_pre = _two_hand_joints(env, pre_left, pre_right, base=station, seed={**g1.HOME, **station["q"]})
        if err_pre > 0.012:
            return False
        if any(not stations.arm_clear(env.task.key, q_pre, base_mat, hand) for hand in ("left", "right")):
            return False
        q_brace, err_brace = _two_hand_joints(env, brace, pre_right, base=station, seed=q_pre)
        if err_brace > 0.012:
            return False
        if any(not stations.arm_clear(env.task.key, q_brace, base_mat, hand) for hand in ("left", "right")):
            return False
        rot = stations.hand_rotation("palm_down", station["yaw"], side)
        q = q_brace
        for a, point in zip(reach_angles, arc):
            q, error = _two_hand_joints(env, brace, point, base=station, seed=q,
                                        right_rotation=_hinge_rotation(matrix, a - current) @ rot)
            if error > 0.012:
                return False
            if any(not stations.arm_clear(env.task.key, q, base_mat, hand)
                   for hand in ("left", "right")):
                return False
        station["q_pre"] = q_pre
        return True

    stance_anchor = start + np.array([0.0, 0.08, 0.0])
    station = stations.plan_station(
        env.task.key, stance_anchor, sides=(side,), kinds=(None,), pitches_deg=(15, 25),
        prefer_xy=(float(matrix[0, 3]) + 0.72, 0.0), accept=reachable, accept_limit=16,
        max_attempts=1000,
    )
    if station is None:
        raise SkillFailed("open_lid: no collision-free stance covers the lid arc")
    move_base(env, station["x"], station["y"], station["yaw"], station["pelvis_z"], station["pitch"])

    with _brace_base(env, matrix, pre_right=pre_right, q_pre=station.get("q_pre")) as left, ExitStack() as clearance:
        tcp = np.asarray(env.tcp_pose(side)["position"])
        if float(np.linalg.norm(tcp - pre_right)) > 0.02:
            _paired_move(env, left, [tcp, pre_right], 0.12)
            tcp = np.asarray(env.tcp_pose(side)["position"])
        _paired_move(env, left, [tcp, start], 0.06)
        grip = np.asarray(env.tcp_pose(side)["position"])
        # A grasp must be within the same 35 mm bound as the benchmark's pick assist.
        gap = float(np.linalg.norm(grip - start))
        if gap > env.grasp_distance:
            raise SkillFailed(f"open_lid: hand is {gap:.3f} m from the lid edge")
        _hand(env, side, 0.6, tuck_thumb=True)
        constraint = None
        try:
            if env.backend.physics:
                path = CONFIG["objects"]["laptop"]["fold_joints"]["lid"]["link_path"]
                pos, quat = env.backend.adapter.links[path].get_world_poses()
                pos = pos.numpy() if hasattr(pos, "numpy") else pos
                quat = quat.numpy() if hasattr(quat, "numpy") else quat
                lid = pose_matrix(np.asarray(pos)[0], np.asarray(quat)[0])
                constraint = _physical_grasp(env, side, path, lid)
                clearance.enter_context(_grasp_collision_filter(env, side))
            env.recorder.event(env.elapsed, "physical_lid_grasp", hand=side, distance_m=gap,
                               mechanism="physics_constraint" if env.backend.physics else "kinematic_stand_in",
                               collision_assistance="hand_to_laptop_panels_only" if env.backend.physics else None)
            # Preserve the measured grasp offset rather than snapping the hand to the ideal point.
            matrix = env.backend.object_matrix("laptop")
            current = float(env.backend.object_state()["laptop"]["fold_angles_rad"]["lid"])
            left = np.asarray(env.tcp_pose("left")["position"])
            hinge = np.asarray(CONFIG["objects"]["laptop"]["fold_joints"]["lid"]["hinge"])
            actual = (np.linalg.inv(matrix) @ np.append(env.tcp_pose(side)["position"], 1.0))[:3] - hinge
            c, s = math.cos(-current), math.sin(-current)
            local = np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) @ actual
            right_rotation = env.backend.link_pose(g1.PALM[side])[:3, :3]
            left_rotation = env.backend.link_pose(g1.PALM["left"])[:3, :3]
            steps = max(45, int(abs(angle - current) / 0.30 * 30))
            last_joints = dict(env.targets)
            for k in range(1, steps + 1):
                target = current + (angle - current) * motion.smoothstep(k / steps)
                point = _lid_point(matrix, target, local)
                joints, error = _two_hand_joints(
                    env, left, point, left_rotation=left_rotation,
                    right_rotation=_hinge_rotation(matrix, target - current) @ right_rotation)
                if error > 0.025:
                    raise SkillFailed("open_lid: hand cannot follow the lid arc")
                _tick(env, joints)
                env.arm.q.update(joints)
                last_joints = joints
                if not env.backend.physics:
                    env.backend.state["laptop"]["fold_angles_rad"]["lid"] = target
            # Rate-limited closed-loop lead compensation: smoothly advance along the fixed hinge arc
            # and hold the furthest reachable configuration while passive hinge + wrist compliance settle.
            lead = 0.0
            direction = 1.0 if angle >= current else -1.0
            for _ in range(180):
                if not env.backend.physics:
                    break
                measured = float(env.backend.object_state()["laptop"]["fold_angles_rad"]["lid"])
                # Stop pulling ~1.8 deg before target so ~1.9 deg post-release base relaxation lands on target.
                if (measured - angle) * direction >= -math.radians(1.8):
                    if hasattr(env.backend, "joint_positions"):
                        q_now = env.backend.joint_positions()
                        last_joints = {k: q_now[k] for k in last_joints if k in q_now}
                    break
                lead, last_joints = _advance_lead_target(
                    env, matrix, current, angle, measured, lead, local,
                    left, left_rotation, right_rotation, last_joints,
                )
                _tick(env, last_joints)
                env.arm.q.update(last_joints)
            for _ in range(10):
                _tick(env, last_joints)
        finally:
            if constraint is not None:
                stage, path = constraint
                stage.RemovePrim(path)
            env.recorder.event(env.elapsed, "physical_lid_release", hand=side)
            _hand(env, side, 0.0, tuck_thumb=True)
        tcp = np.asarray(env.tcp_pose(side)["position"])
        measured = float(env.backend.object_state()["laptop"]["fold_angles_rad"]["lid"])
        outward = _hinge_rotation(matrix, measured) @ matrix[:3, 2]
        _paired_move(env, left, [tcp, tcp + 0.10 * outward], 0.12,
                     right_rotation=env.backend.link_pose(g1.PALM[side])[:3, :3],
                     left_rotation=left_rotation, retreat=True)

    for _ in range(24):
        _tick(env)
    measured = float(env.backend.object_state()["laptop"]["fold_angles_rad"]["lid"])
    env.recorder.event(env.elapsed, "physical_lid_endpoint", requested_rad=angle, measured_rad=measured)
    if abs(measured - angle) > math.radians(8):
        raise SkillFailed(f"open_lid: measured lid {math.degrees(measured):.1f} deg misses requested {math.degrees(angle):.1f}")


def open_lid(env, angle_deg=None):
    """Pull the passive lid using the robot hand; angle is explicit, persona-independent."""
    from persona_robot_bench.control.skills import SkillFailed

    if (isinstance(angle_deg, bool) or not isinstance(angle_deg, (int, float))
            or not math.isfinite(angle_deg) or not 0 <= angle_deg <= -_LIMITS_DEG[0]):
        raise SkillFailed("open_lid: angle_deg must be a finite number in [0, 130]")
    if "laptop" in (name for name, _ in env.held.values()):
        raise SkillFailed("open_lid: place the laptop before opening its lid")
    _pull_lid(env, -math.radians(angle_deg))


skill_handlers = {"open_lid": open_lid}


class _SharedPlanView:
    """View of task 56 without custom ``expert_plan`` or garment ``fold_joints``."""

    def __init__(self, task):
        self._task = task
        self.config = copy.deepcopy(task.config)
        self.config["objects"]["laptop"].pop("fold_joints", None)
        self.fold_joints = {}
        self.native = SimpleNamespace()

    def __getattr__(self, name):
        return getattr(self._task, name)


CARRY_HEIGHT_M = 1.05


def expert_plan(persona):
    """Build the pick/place plan and append ``open_lid`` when the reference goal opens the lid.

    A right-hand pick carried at ``CARRY_HEIGHT_M`` avoids the left-hand waist-turn pre-grasp
    contact and the +0.25 m desk-clearance raise that made the held laptop drift.

    When the goal has the lid open, ``orientation_wxyz`` is levelled via ``yaw_only`` so the
    closed laptop is placed flat before ``open_lid`` pulls its passive hinge, while
    preserving the reference release height (0.7992 m) so the untucked hand clears the desk
    collider (<15 mm limit) at the primary 0 deg heading across seeds.
    """
    from persona_robot_bench.control.motion import yaw_only
    from persona_robot_bench.experts import SkillExpert
    from persona_robot_bench.task_api import Task

    plan = SkillExpert(_SharedPlanView(Task("laptop")), persona).plan({"objects": initial_state()})
    for action in plan:
        if action["skill"] == "pick":
            action.update(side="right", carry_height_m=CARRY_HEIGHT_M)
    goals = read_config("reference_goals.json")
    lid_deg = -math.degrees(goals[persona]["laptop"]["fold_angles_rad"]["lid"])
    if lid_deg > 1.0:
        for action in plan:
            pose = action.get("place_hint", action)
            if "orientation_wxyz" in pose:
                pose["orientation_wxyz"] = [float(v) for v in yaw_only(pose["orientation_wxyz"])]
            if "position" in pose:
                # The right edge remains in the centre zone and is reachable from the desk end.
                pose["position"][0] = CONFIG["regions"]["desk_centre_zone"]["max_xyz"][0] - 0.05
        plan.append({"skill": "open_lid", "angle_deg": round(lid_deg, 2)})
    return plan
