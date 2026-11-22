"""Task definitions and geometry-only or measured-runtime scoring."""
import math
from pathlib import Path
import sys
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.setup_task_logic import SetupTaskLogic, plan as _plan

_logic = SetupTaskLogic(Path(__file__).resolve().parent)
ROOT, CONFIG, PERSONAS, CRITERIA = _logic.root, _logic.config, _logic.personas, _logic.criteria
read_config = _logic.read_config
initial_state = _logic.initial_state
reference_state = _logic.reference_state
make_observation = _logic.make_observation
evaluate = _logic.evaluate
rotation = _logic.rotation


def plan(persona):
    return _plan(_logic, persona)


def expert_plan(persona):
    """Keep the standard goals and yaw choices; allow time for gentle upright control."""
    from persona_robot_bench.experts import _interior
    from persona_robot_bench.task_api import load_task

    task = load_task("bed_arrangement")
    goal = task.reference_state(persona)
    movers = task.goal_movers(persona)
    order = task.spec["expert"]["loading_order"].get(persona, [])
    order = [n for n in order if n in movers] + [n for n in movers if n not in order]
    speed = 0.4 if persona == "B" else 0.3
    actions = []
    for name in order:
        target = task.placement_target(goal, name, {})
        target = {k: target[k] for k in ("position", "orientation_wxyz")}
        allowed = task.yaw_options(persona, name)
        yaws = _interior(allowed)
        hint = {**target, "yaw_free": len(yaws) >= 24, "yaw_options_deg": yaws}
        actions.append({"skill": "pick", "object": name, "speed_mps": speed, "place_hint": hint})
        actions.append({"skill": "place", "object": name, **target, "speed_mps": speed,
                        "approach": "from_above", "keep_level": True, "yaw_options_deg": yaws,
                        "yaw_fallback_deg": [d for d in allowed if d not in yaws], "clears_objects": True})
    return actions


def _is_upright_goal(quat):
    if not quat or len(quat) != 4:
        return False
    w, x, y, z = quat
    return abs(1.0 - 2.0 * (x * x + y * y)) < 0.5


def _stand_tall(env):
    from persona_robot_bench.control import g1, skills

    while env.base["pelvis_z"] < g1.STANDING_PELVIS_Z - 1e-3 or env.base.get("pitch", 0.0) > 1e-3:
        nxt = {
            **env.base,
            "pelvis_z": min(g1.STANDING_PELVIS_Z, env.base["pelvis_z"] + 0.008),
            "pitch": max(0.0, env.base.get("pitch", 0.0) - 0.015),
        }
        skills._tick(env, env.set_base(nxt))


def _tuck_free_arms_high(env):
    """Close empty hands and place empty arms in G1's compact side fold (`FOLDS[side][2]`,
    closed-fist min_z = 0.590 m, max_x = 0.150 m, max_abs_y = 0.270 m) so walking past the
    0.58 m mattress and 0.585 m bench keeps fingers completely clear of furniture."""
    from persona_robot_bench.control import g1, skills

    if not env.held:
        _stand_tall(env)
    for s in ("left", "right"):
        if s in env.held:
            continue
        if env.grip[s] < 0.95:
            skills._hand(env, s, skills._safe_closure(env, s, 1.0), duration_s=0.15)
        compact_fold = g1.FOLDS[s][2]
        if max(abs(compact_fold[j] - env.arm.q.get(j, 0.0)) for j in compact_fold) < 0.05:
            continue
        if skills._joint_path_clear(env, s, [compact_fold]):
            skills._joint_path(env, [compact_fold], 1.2)


def stop_grasp_approach(env, name):
    """Stop above the pillow while still inside the existing 35 mm grasp reach.

    Continuing the palm-down descent can push a light pillow away before attach.
    """
    side = env.__dict__.get("_pillow_pick_side")
    if side is None:
        return False
    tcp = np.asarray(env.tcp_pose(side)["position"])
    return env._distance_to_object(name, tcp) <= 0.03


def _default_pick_side(env, object, hint):
    if isinstance(hint, dict) and hint.get("position") is not None:
        preferred = "left" if hint["position"][0] < 0.0 else "right"
    else:
        regions = env.task.config.get("progress_regions", {}).get(object, ())
        if regions:
            preferred = "left" if "head_left" in regions else "right"
        else:
            pos = env.task.config.get("objects", {}).get(object, {}).get("initial_position", [0.0])
            preferred = "left" if pos[0] < 0.0 else "right"
    held = getattr(env, "held", None) or {}
    for candidate in (preferred, "left", "right"):
        if candidate not in held:
            return candidate
    return preferred


def _pick_pillow(env, object, **kw):
    from persona_robot_bench.control import motion, skills

    env.__dict__["_careful_folds"] = env.recorder
    _tuck_free_arms_high(env)
    kw.setdefault("grasp_kind", "palm_down")
    cfg = env.task.config["objects"][object]
    hint = kw.get("place_hint")
    hint_q = hint.get("orientation_wxyz") if isinstance(hint, dict) else None
    upright_safe = hint_q is None or _is_upright_goal(hint_q)
    # A pitched walking stance lowers the long pillow edge toward the basket rim;
    # preserve full 0.30 m clearance unless a flat placement orientation is explicit.
    kw.setdefault("lift_m", 0.30 if upright_safe else 0.22)
    side = kw.get("side")
    if side is None:
        side = _default_pick_side(env, object, hint)
        kw["side"] = side
    old_yaw = cfg.get("grasp_yaw_local_deg")
    base_yaw = 0.0 if side == "left" else 180.0
    if upright_safe:
        cfg["grasp_yaw_local_deg"] = base_yaw
    else:
        obj_q = motion.matrix_pose(env.backend.object_matrix(object))["orientation_wxyz"]
        obj_yaw_deg = math.degrees(skills._yaw(obj_q))
        cfg["grasp_yaw_local_deg"] = base_yaw - obj_yaw_deg
    env.__dict__["_pillow_pick_side"] = side
    started_shaper = upright_safe and side is not None and "_shaper" not in env.__dict__
    if started_shaper:
        env.__dict__["_shaper"] = _placing_shaper(env, side, approach_only=True)
    try:
        result = skills.pick(env, object, **kw)
        grip = getattr(env, "grip", None) or {}
        if started_shaper and (side in env.held or grip.get(side, 0.0) > 0.05):
            # Keep the loaded pillow at its lift target for four drive periods.
            for _ in range(4):
                skills._tick(env)
        return result
    finally:
        if started_shaper:
            env.__dict__.pop("_shaper", None)
        env.__dict__.pop("_pillow_pick_side", None)
        if old_yaw is None:
            cfg.pop("grasp_yaw_local_deg", None)
        else:
            cfg["grasp_yaw_local_deg"] = old_yaw


def _placing_shaper(env, side, upright=False, approach_only=False):
    """Spread abrupt IK branch changes; preserve the timing of continuous motion."""
    from persona_robot_bench.control import g1, skills

    low_pitch = g1.FOLDS[side][2][f"{side}_shoulder_pitch_joint"]

    class StepLimitedShaper(skills._Shaper):
        def __call__(self, env, joints):
            start = self.history[0]
            goal = {j: (joints or {}).get(j, env.targets.get(j, 0.0)) for j in self.joints}
            grip = getattr(env, "grip", None) or {}
            if approach_only and (side in env.held or grip.get(side, 0.0) > 0.05):
                # Walking/folding and the loaded carry already have their own pacing.
                self.history = [dict(goal) for _ in self.history]
                return goal
            jump = max(abs(goal[j] - start[j]) for j in self.joints)
            threshold = 0.08 if upright else 0.15
            step = 1.2 / 30 if approach_only else 0.02
            unfold_from_fold = (
                approach_only
                and jump > step
                and abs(start.get(f"{side}_shoulder_pitch_joint", 0.0) - low_pitch) < 0.15
            )
            if unfold_from_fold:
                arm_jump = max(abs(goal[j] - start[j]) for j in g1.ARM[side])
                waist_jump = max(abs(goal[j] - start[j]) for j in g1.WAIST)
                steps = max(1, math.ceil(max(arm_jump, 2.0 * waist_jump) / step))
            else:
                steps = max(1, math.ceil(jump / step)) if approach_only or jump > threshold else 1
            for k in range(1, steps):
                if env.done:
                    raise TimeoutError
                s = k / steps
                if unfold_from_fold:
                    # Lift the open hand out of the low side fold before leaning the waist.
                    fw = max(0.0, 2.0 * s - 1.0)
                    intermediate = {
                        j: start[j] + (goal[j] - start[j]) * (fw if j in g1.WAIST else s)
                        for j in self.joints
                    }
                else:
                    intermediate = {j: start[j] + (goal[j] - start[j]) * s for j in self.joints}
                shaped = intermediate if approach_only else super().__call__(env, intermediate)
                env._apply(joints={**(joints or {}), **shaped})
                if approach_only:
                    self.history = [dict(intermediate) for _ in self.history]
                env.targets.update(self.history[0])
            if approach_only:
                # Finish the approach before finger closure; no buffered arm lag.
                self.history = [dict(goal) for _ in self.history]
                return goal
            return super().__call__(env, joints)

    return StepLimitedShaper(env, g1.WAIST + g1.ARM[side], spacing=2, order=2)


def _settle_upright_pillow(env, name):
    """Hold joint targets until the measured pillow is quiet before releasing it."""
    from persona_robot_bench.control import skills

    poses = [env.backend.object_matrix(name).copy()]
    quiet = 0
    for _ in range(30):
        skills._tick(env)
        current = env.backend.object_matrix(name).copy()
        poses.append(current)
        if len(poses) < 10:
            continue
        poses = poses[-10:]
        # Average over 0.3 s rather than mistaking millimeter drive tremor for drift.
        speed = np.linalg.norm(current[:3, 3] - poses[0][:3, 3]) / 0.3
        delta = poses[0][:3, :3].T @ current[:3, :3]
        angular_speed = math.acos(float(np.clip((np.trace(delta) - 1.0) / 2.0, -1.0, 1.0))) / 0.3
        excursion = max(np.linalg.norm(current[:3, 3] - pose[:3, 3]) for pose in poses)
        angular_excursion = max(math.acos(float(np.clip(
            (np.trace(pose[:3, :3].T @ current[:3, :3]) - 1.0) / 2.0, -1.0, 1.0))) for pose in poses)
        quiet = quiet + 1 if (speed <= 0.015 and angular_speed <= 0.1
                               and excursion <= 0.0045 and angular_excursion <= 0.03) else 0
        if quiet >= 3:
            return
    raise skills.SkillFailed(f"{name} did not settle before release")


def _place_pillow(env, object, **kw):
    from persona_robot_bench.control import g1, skills

    env.__dict__["_careful_folds"] = env.recorder
    _tuck_free_arms_high(env)
    kw.setdefault("ik_seed", "commanded")
    kw.setdefault("careful_folds", True)
    kw.setdefault("clears_objects", True)
    do_release = kw.get("release", True)
    speed_mps = float(kw.get("speed_mps", skills.DEFAULT_SPEED_MPS))
    side = next((s for s, (n, _) in env.held.items() if n == object), None)
    started_shaper = False
    if side is not None and "_shaper" not in env.__dict__:
        env.__dict__["_shaper"] = _placing_shaper(
            env, side, upright=_is_upright_goal(kw.get("orientation_wxyz")))
        started_shaper = True
    try:
        skills.place(env, object, **{**kw, "release": False})
        if started_shaper:
            for _ in range(4):
                skills._tick(env)
    finally:
        if started_shaper:
            env.__dict__.pop("_shaper", None)

    if not do_release or side is None or side not in env.held:
        return

    if _is_upright_goal(kw.get("orientation_wxyz")):
        _settle_upright_pillow(env, object)
    palm_rot = env.backend.link_pose(g1.PALM[side])[:3, :3].copy()
    env.detach(side)
    skills._release(env, side, obj=object)
    tcp = np.asarray(env.tcp_pose(side)["position"], float)
    up = tcp + [0.0, 0.0, 0.10]
    skills._move_tcp(env, side, [tcp, up], speed_mps, rotation=palm_rot, settle=False, commanded_seed=True)
    toward = np.array([env.base["x"] - up[0], env.base["y"] - up[1], 0.0])
    norm = float(np.linalg.norm(toward))
    if norm > 1e-6:
        toward /= norm
    back = up + [0.0, 0.0, 0.04] + 0.14 * toward
    skills._move_tcp(env, side, [up, back], speed_mps, rotation=None, settle=False, commanded_seed=True)
    _stand_tall(env)
    env.__dict__["_careful_folds"] = env.recorder
    _tuck_free_arms_high(env)
    compact = g1.FOLDS[side][2]
    if max(abs(compact[j] - env.arm.q.get(j, 0.0)) for j in compact) >= 0.05:
        skills.ready(env, side)
        _tuck_free_arms_high(env)


skill_handlers = {"pick": _pick_pillow, "place": _place_pillow}
