"""Persona task definitions and geometric evaluation; no simulator imports."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit import TaskLogic, plan as _plan
_logic = TaskLogic(Path(__file__).resolve().parent)
ROOT = _logic.root
CONFIG = _logic.config
PERSONAS = _logic.personas
CRITERIA = _logic.criteria
read_config = _logic.read_config
initial_state = _logic.initial_state
reference_state = _logic.reference_state
make_observation = _logic.make_observation
evaluate = _logic.evaluate
rotation = _logic.rotation

def plan(persona):
    return _plan(_logic, persona)


def _pick_clearing(env, object, **kwargs):
    """Turn toward the side table in place while clear before walking into grasp distance."""
    import math
    import numpy as np
    from persona_robot_bench.control import g1, skills, stations

    side_arg = kwargs.get("side")
    kind_arg = kwargs.get("grasp_kind")
    if (
        not kwargs.get("fixed_base")
        and not env.held
        and object in env.task.config["objects"]
        and side_arg in (None, "left", "right")
        and kind_arg in (None, "palm_down", "forward", "top_down")
    ):
        center, _ = skills._object_box(env, object)
        yaw = math.atan2(center[1] - env.base["y"], center[0] - env.base["x"])
        if abs((yaw - env.base["yaw"] + math.pi) % (2 * math.pi) - math.pi) > 1.0:
            x, y, z = env.base["x"], env.base["y"], env.base["pelvis_z"]
            if stations.footprint_clear(env.task.key, x, y, z) and all(
                stations.arm_clear(env.task.key, g1.FOLDS[s][0], stations.base_matrix(x, y, a, z), s)
                for a in np.linspace(0.0, 2 * math.pi, 8, endpoint=False)
                for s in ("left", "right")
            ):
                skills.move_base(env, x, y, yaw, z, env.base.get("pitch", 0.0))
    return skills.pick(env, object, **kwargs)


def _place_clearing(env, object, position, orientation_wxyz=None, **kwargs):
    """Keep the release wrist orientation until lifted and backed clear of the speaker."""
    import math
    import numpy as np
    from persona_robot_bench.control import g1, skills

    release = kwargs.pop("release", True)
    if not release or kwargs.get("handover"):
        return skills.place(env, object, position, orientation_wxyz=orientation_wxyz, release=release, **kwargs)
    skills.place(env, object, position, orientation_wxyz=orientation_wxyz, release=False, **kwargs)
    side = next(s for s, (name, _) in env.held.items() if name == object)
    env.detach(side)
    skills._release(env, side, obj=object)
    tcp = np.asarray(env.tcp_pose(side)["position"])
    rotation = env.backend.link_pose(g1.PALM[side])[:3, :3].copy()
    speed = kwargs.get("speed_mps", skills.DEFAULT_SPEED_MPS)
    lift = float(env.task.config["objects"].get(object, {}).get("release_lift_m", 0.1))
    high = tcp + [0, 0, lift]
    toward = np.array([env.base["x"] - tcp[0], env.base["y"] - tcp[1], 0.0])
    toward /= np.linalg.norm(toward) or 1.0
    back = high + 0.20 * toward
    skills._move_tcp(env, side, [tcp, high, back], speed, rotation=rotation, settle=False)
    yaw = env.base["yaw"]
    heading = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    lateral = np.array([-heading[1], heading[0], 0.0]) * (1 if side == "left" else -1)
    chest = np.array([env.base["x"], env.base["y"], back[2] + 0.04]) + 0.20 * heading + 0.16 * lateral
    skills._move_tcp(env, side, [np.asarray(env.tcp_pose(side)["position"]), chest], speed, settle=False)
    if kwargs.get("careful_folds"):
        env.__dict__["_careful_folds"] = env.recorder


skill_handlers = {"pick": _pick_clearing, "place": _place_clearing}
