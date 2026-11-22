"""Draft a task's `config/benchmark.json` from its native configuration.

Check tags are derived from data: a native check is a **preference** check if
it fails when another persona's reference goal is scored for this persona (or
exists for one persona only); every other check is **validity**. Layout
jitter covers the objects some persona moves, and the time limit grows with
the number of objects and fixtures to change. Process (trajectory)
preferences are left empty: they are authored, not derived.

    python -m persona_robot_bench draft-spec --task wine          # print
    python -m persona_robot_bench draft-spec --task wine --write  # create the file
"""
import copy
import inspect
import json
import math
import re

from . import evidence
from .registry import resolve
from .task_api import _load_module, spec_path

SCHEMA = "persona_robot_bench.task_spec/1"
VIRTUAL_WALL_M = 0.30


def _native(entry):
    return _load_module(entry)


def _evaluate(native, state, persona):
    """Score as `Task.native_evaluate` does by default: geometry only, no runtime contacts."""
    if "require_contacts" in inspect.signature(native.evaluate).parameters:
        return native.evaluate(state, persona, require_contacts=False)
    return native.evaluate(state, persona)


def preference_checks(native):
    personas = sorted(native.PERSONAS)
    preference = set()
    for persona in personas:
        own = _evaluate(native, evidence.reference_state(native, persona), persona)["checks"]
        failed = [k for k, ok in own.items() if not ok]
        if failed:
            raise ValueError(f"Reference goal {persona} fails its own checks: {failed}")
        for other in personas:
            if other != persona:
                theirs = _evaluate(native, evidence.reference_state(native, other), other)["checks"]
                cross = _evaluate(native, evidence.reference_state(native, other), persona)["checks"]
                preference |= {k for k in own if k not in theirs or not cross.get(k, False)}
    return sorted(preference)


def _moved(initial, goal, tolerance=0.01):
    if "joint_position" in initial:
        return abs(goal["joint_position"] - initial["joint_position"]) > 1e-3
    if math.dist(initial["position"], goal["position"]) > tolerance:
        return True
    dot = abs(sum(a * b for a, b in zip(initial["orientation_wxyz"], goal["orientation_wxyz"])))
    return 2 * math.acos(min(1.0, dot)) > 0.05


def max_stance_y(task_key, mount_y):
    """A virtual back wall: the robot may not stand behind the rearmost furniture."""
    from .control.stations import obstacles
    tall = [box for box in obstacles(task_key) if box["max"][2] > 0.3]
    if not tall:
        return None
    rear = max(box["max"][1] for box in tall)
    return round(max(rear - VIRTUAL_WALL_M, mount_y + 0.3), 2)


def draft_spec(name):
    entry = resolve(name)
    native = _native(entry)
    config = native.CONFIG
    initial = evidence.initial_state(native)
    personas = sorted(native.PERSONAS)
    changed = {}
    for persona in personas:
        goal = evidence.reference_state(native, persona)
        for key in goal:
            if key in initial and not key.startswith("_") and _moved(initial[key], goal[key]):
                changed.setdefault(key, set()).add(persona)
    objects = [n for n in config["objects"] if n in changed]
    per_persona = max(sum(persona in p for p in changed.values()) for persona in personas)
    time_limit = int(math.ceil((30 + 30 * per_persona) / 10.0) * 10)
    spec = {
        "schema": SCHEMA,
        "note": "Benchmark layer for this task, drafted by persona_robot_bench.spec_draft. Native task_logic.py "
                "checks are unchanged; this file tags them and adds process (trajectory) preferences.",
        "check_tags": {
            "preference": [f"^{re.escape(k)}$" for k in preference_checks(native)],
            "rule": "Checks matching a preference pattern encode the current user's preference; all other checks "
                    "are persona-independent validity. Derived by scoring each persona's reference goal for the "
                    "other persona.",
        },
        "episode": {"time_limit_s": max(60, time_limit), "record_hz": 30},
        "layout_randomization": {
            "seed_zero_is_canonical": True,
            # Trajectory checks compare the first sample with the package's shared initial state.
            "objects": {} if evidence.kinds(native)["trajectory"] else
                       {n: {"xy_jitter_m": 0.03, "yaw_jitter_deg": 15} for n in objects
                        if config["objects"][n].get("movable", True)},
        },
        "process": {
            "validity": {"no_drops": True, "side_effect_tolerance_m": 0.03, "max_carry_tilt_deg": {}},
            "personas": {p: {"text": "", "preferences": {}} for p in personas},
            "note": "No process preferences drafted yet; outcome preferences come from the native checks.",
        },
    }
    mount_y = config.get("robot_mount", {}).get("position", [0, -0.9])[1]
    max_y = max_stance_y(entry.key, mount_y)
    if max_y is not None:
        spec["stance"] = {"max_y": max_y,
                          "note": f"No room walls in this scene: the robot base stays at least {VIRTUAL_WALL_M:.2f} m "
                                  "in front of the rear face of the rearmost furniture."}
    return spec


def check_layouts(name, seeds=range(1, 13)):
    """Sample the drafted layout jitter; shrink it until every seed has a valid layout."""
    from .layouts import sample_initial_state
    from .task_api import load_task
    task = load_task(name)
    for _ in range(4):
        try:
            for seed in seeds:
                sample_initial_state(task, seed)
            return task.spec["layout_randomization"]
        except RuntimeError:
            for spec in task.spec["layout_randomization"]["objects"].values():
                spec["xy_jitter_m"] = round(spec["xy_jitter_m"] / 2, 3)
                spec["yaw_jitter_deg"] = round(spec["yaw_jitter_deg"] / 2, 1)
    raise RuntimeError(f"{name}: no valid jittered layouts")


def write_spec(name, overwrite=False):
    entry = resolve(name)
    path = spec_path(entry)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; pass overwrite=True to replace it")
    spec = draft_spec(name)
    path.write_text(json.dumps(spec, indent=2) + "\n")
    layout = check_layouts(name)
    if layout != spec["layout_randomization"]:
        spec["layout_randomization"] = copy.deepcopy(layout)
        path.write_text(json.dumps(spec, indent=2) + "\n")
    return path
