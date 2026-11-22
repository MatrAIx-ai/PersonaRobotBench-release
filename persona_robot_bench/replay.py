"""Scene state at a recorded row (the input for re-rendering an episode without physics), and an
episode's actions in the hybrid track's form (for learning from demonstrations and replaying them).

Each 30 Hz row stores everything a renderer has to place: the pelvis pose and
every joint (fingers included), every object pose, fixture joint values and the
fold angles of garments and lids. Setting a scene to these values and rendering
re-creates the episode with any camera, resolution or lighting. The lift-table
height needs no column of its own: the tabletop is an object, and its surface
height is the top face of its pose, as the native check measures it.
"""
import numpy as np

from .kinematics import quat_to_matrix

LIFT_TABLE_KIND = "lift_table_top"


def scene_state(episode, row, task=None):
    """Full scene at `row` (negative counts from the end).

    `objects` is in the native state format (position, orientation_wxyz,
    fold_angles_rad; `joint_position` for fixtures), which backends' `reset`
    and the native evaluators accept. `base_pose` (pelvis xyz + wxyz) and
    `joint_positions` are None for episodes without a robot (kinematic references).
    """
    from .task_api import load_task
    task = task or load_task(episode.meta["task"])
    k = range(len(episode.time))[row]
    names = episode.meta.get("joint_names")
    q = episode.get("robot/joint_positions")
    base = episode.get("robot/base_pose")
    objects = {}
    for name in episode.object_names:
        pose = episode.arrays[f"objects/{name}/pose"][k]
        objects[name] = {"position": pose[:3].tolist(), "orientation_wxyz": pose[3:7].tolist()}
    for name, joints in episode.fold_joint_names.items():
        angles = episode.arrays[f"objects/{name}/fold_angles"][k]
        objects.setdefault(name, {})["fold_angles_rad"] = dict(zip(joints, angles.tolist()))
    for name in episode.meta.get("fixture_names", []):
        if f"fixtures/{name}/position" in episode.arrays:
            objects.setdefault(name, {})["joint_position"] = float(episode.arrays[f"fixtures/{name}/position"][k])
    state = {"row": k, "time": float(episode.time[k]),
             "base_pose": None if base is None else base[k].astype(float).tolist(),
             "joint_positions": None if q is None or not names else dict(zip(names, q[k].astype(float).tolist())),
             "objects": objects, "table_surface_height_m": table_height(task, objects)}
    if hasattr(task.native, "replay_visual_state"):
        state["visual_state"] = task.native.replay_visual_state(episode, k)
    return state


def table_height(task, objects):
    """Surface height of the task's lift table (top face of the tabletop), or None."""
    for name, cfg in task.config["objects"].items():
        if cfg.get("kind") == LIFT_TABLE_KIND and name in objects:
            r = quat_to_matrix(objects[name]["orientation_wxyz"])
            return float(objects[name]["position"][2] + np.abs(r[2]) @ (np.asarray(cfg["size"], float) / 2))
    return None


def assist_commands(task):
    """Names of the assisted commands a hybrid policy gives besides joints, base and grip:
    `table_height_m` for the lift table, `fold:<object>` per garment."""
    names = ["table_height_m"] if any(c.get("kind") == LIFT_TABLE_KIND for c in task.config["objects"].values()) else []
    return names + [f"fold:{name}" for name in task.fold_joints]


def assist_targets(task, episode):
    """[rows, len(assist_commands)]: what each assisted command was set to at every row (the
    starting table height and fold states until a command changes them)."""
    names = assist_commands(task)
    times = np.asarray(episode.time)
    out = np.zeros((len(times), len(names)))
    start = scene_state(episode, 0, task)["objects"]
    for i, name in enumerate(names):
        if name == "table_height_m":
            out[:, i] = table_height(task, start) or 0.0
        else:
            angles = start.get(name.split(":", 1)[1], {}).get("fold_angles_rad", {}).values()
            out[:, i] = float(any(abs(a) > 1.0 for a in angles))
    for e in sorted(episode.events, key=lambda e: e["time"]):
        if e["kind"] == "table_height_command" and "table_height_m" in names:
            column, value = names.index("table_height_m"), e["height_m"]
        elif e["kind"] == "fold_command" and f"fold:{e['object']}" in names:
            column, value = names.index(f"fold:{e['object']}"), float(e["folded"])
        else:
            continue
        out[times > e["time"] + 1e-9, column] = value
    return out


def base_from_pose(pose7):
    """Assisted-base command {x, y, yaw, pelvis_z, pitch} from a recorded pelvis pose (xyz + wxyz);
    the pelvis turns by yaw, then leans forward by pitch."""
    r = quat_to_matrix(np.asarray(pose7[3:7], float))
    return {"x": float(pose7[0]), "y": float(pose7[1]), "yaw": float(np.arctan2(r[1, 0], r[0, 0])),
            "pelvis_z": float(pose7[2]), "pitch": float(np.arcsin(np.clip(-r[2, 0], -1.0, 1.0)))}


def hybrid_actions(episode):
    """The episode's commands as hybrid-track actions, one per control step: row k records the
    joint targets, base and hand holds that the step before it set, so action k is row k + 1.
    Leg joints are left out (the track poses the legs under the commanded base); lift-motor and
    fold commands go on the step they were issued in."""
    from .control import g1
    from .env import CONTROL_HZ
    if abs(float(episode.meta.get("record_hz", CONTROL_HZ)) - CONTROL_HZ) > 1e-6:
        raise ValueError("hybrid actions need an episode recorded at the control rate")
    names = episode.meta["joint_names"]
    legs = set(g1.LEG["left"] + g1.LEG["right"])
    keep = [i for i, n in enumerate(names) if n not in legs]
    targets, base, hold = (episode.get("robot/joint_targets"), episode.get("robot/base_pose"),
                           episode.get("robot/hold"))
    actions = []
    for k in range(1, len(episode.time)):
        action = {"joint_targets_rad": {names[i]: float(targets[k, i]) for i in keep if not np.isnan(targets[k, i])},
                  "base": base_from_pose(base[k])}
        if hold is not None:
            action.update(left_grip=float(hold[k, 0]), right_grip=float(hold[k, 1]))
        actions.append(action)
    times = np.asarray(episode.time)
    for e in episode.events:
        if e["kind"] not in ("table_height_command", "fold_command"):
            continue
        # The command came after the row recorded at its time: it belongs to the next step.
        k = min(int(np.searchsorted(times[1:], e["time"] + 1e-9)), len(actions) - 1)
        if e["kind"] == "table_height_command":
            actions[k]["table_height_m"] = e["height_m"]
        else:
            actions[k].setdefault("fold", {})[e["object"]] = e["folded"]
    return actions


class ActionReplay:
    """Policy that plays back a list of actions (open loop), then ends the episode."""
    privileged = False

    def __init__(self, actions):
        self.actions = list(actions)
        self.k = 0

    def reset(self):
        self.k = 0

    def __call__(self, observation):
        if self.k >= len(self.actions):
            return {"done": True}
        self.k += 1
        return self.actions[self.k - 1]
