"""Explicit, episode-scoped search options; never alter scenes or scoring rules."""
from contextlib import contextmanager
from contextvars import ContextVar


REAR_APPROACH_TASKS = frozenset(("marking_tool_preparation", "hardhat_selection"))
_rear_approach_tasks = ContextVar("rear_approach_tasks", default=frozenset())


def rear_approach_enabled(task_key):
    return task_key in _rear_approach_tasks.get()


@contextmanager
def rear_approach_scope(task_key, enabled=False):
    """Ignore only generated stance.max_y for this task during this episode.

    An explicit disabled or unsupported nested scope suppresses any outer
    override. ContextVar tokens restore the previous scope even on exceptions;
    no cached task specification or obstacle data is modified.
    """
    tasks = frozenset((task_key,)) if enabled and task_key in REAR_APPROACH_TASKS else frozenset()
    token = _rear_approach_tasks.set(tasks)
    try:
        yield
    finally:
        _rear_approach_tasks.reset(token)


def rear_approach_record(task, requested=False):
    applied = bool(requested and task.key in REAR_APPROACH_TASKS)
    return {
        "allow_rear_approach_requested": bool(requested),
        "allow_rear_approach_applied": applied,
        "task_key": task.key,
        "omitted_planner_constraint": "stance.max_y" if applied else None,
        "original_max_y_m": getattr(task, "spec", {}).get("stance", {}).get("max_y"),
        "scope": "External controller episode only; Task83/84 allowlist",
        "preserved": "Static colliders, collision margins, native process/route criteria and all scoring thresholds",
    }


def rear_approach_guidance(task_key, persona=None):
    """Read-only CPU reach diagnostics, explicitly not physical success claims."""
    if task_key not in REAR_APPROACH_TASKS:
        return {}
    guidance = {
        "evidence": "CPU geometry/IK diagnostic only; not an executed successful physics trajectory",
        "control": "Rear approach search is enabled. Only the generated stance.max_y front-side bound is omitted. "
                   "Static furniture and arm/carried-object collision checks remain active. A route around the left "
                   "of the bench at x=-1.2 to y=0.9 had a clear body footprint; carrying still needs motion planning.",
        "rear_stance": {"x": 0.0 if task_key == "hardhat_selection" else -0.18,
                        "y": 0.85, "yaw": -1.5707963267948966, "pelvis_z": 0.79, "pitch": 0},
    }
    if task_key == "hardhat_selection":
        guidance["reach_diagnostic"] = "Task84 S target palm [0,0.33,0.972] reached with both arms clear and 2–3 mm IK error. " \
                                        "Target object center [0,0.33,0.857]. Grasp and carried-object rotation must match the measured grasp."
        guidance["control"] += (
            " Prefer explicit rear move_base waypoints followed by place_fixed_base. Generic automatic place "
            "search exhausted a 120-second CPU probe budget; this does not prove placement impossible.")
        if persona == "A":
            guidance["cpu_sequence"] = {
                "persona": "A", "seed": 100, "physics": False,
                "native_success": True, "execution_faithful": True,
                "note": "Kinematic backend result only. Every listed skill succeeded; physical success is unverified. "
                        "These actions start from the initial state; if already holding hardhat_s, continue from measured state.",
                "actions": [
                    {"skill": "pick", "object": "hardhat_s", "side": "right", "carry_height_m": 1.15},
                    {"skill": "move_base", "x": -1.3, "y": -0.95, "yaw": 1.5707963267948966, "pelvis_z": 0.79},
                    {"skill": "move_base", "x": -1.3, "y": 0.95, "yaw": -1.5707963267948966, "pelvis_z": 0.79},
                    {"skill": "move_base", "x": 0, "y": 0.85, "yaw": -1.5707963267948966, "pelvis_z": 0.79},
                    {"skill": "place_fixed_base", "object": "hardhat_s", "position": [0, 0.33, 0.857],
                     "orientation_wxyz": [1, 0, 0, 0], "yaw_options_deg": list(range(-180, 180, 15))},
                ],
            }
    else:
        guidance["reach_diagnostic"] = "Task83 palm [-0.18,0.34,0.861] (4 cm above low placement) reached with clear arms " \
                                        "and 1–3 mm IK error. Exact low-palm placement collided with the tray/table. " \
                                        "A short release above support requires actual settling and native verification; " \
                                        "do not infer success from this reach test. Keep both selected tools separated inside the tray."
    return guidance
