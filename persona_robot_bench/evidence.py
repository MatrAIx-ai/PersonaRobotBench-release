"""Measured evidence that some task checks read beyond the final poses.

Setup tasks (`setup_task_logic`, `expansion_task_logic`) check, in the runtime scope, each
object's and fixture's final velocity, `linear_velocity_m_s` and `angular_velocity_rad_s`. Process tasks (88-92) read
`state["_trajectory"]`: per sample every object pose, fixture value, the base (pelvis) pose and
both palm poses. Transfer tasks (66-69) read the moved object's own timestamped poses there.

For an episode all of it comes from the recorded rows (`with_evidence`), never from the policy;
the velocities are finite differences over the last `VELOCITY_WINDOW_S` of the recording. A
reference goal is an evaluator-only example, so `reference_state` gives it zero velocities (a
goal is a settled state) and the package's synthetic trajectory fixture, flagged as synthetic.

Transfer samples carry contacts only in a transfer task's reference episode: the package fixture's
synthetic contacts, persisted in `TRANSFER_CONTACTS` and read only when that fixture is scored
geometry-only. No runtime or physics episode records transfer contacts, so its samples have none.
"""
import copy
import inspect
import json
import math

import numpy as np

VELOCITY_WINDOW_S = 0.1
TRANSFER_CONTACTS = "native/transfer/contacts_json"


def evaluation_fixture(meta):
    """Any persisted synthetic marker excludes an episode from demonstrations."""
    return bool(meta.get("evaluation_fixture") or meta.get("synthetic_fixture")
                or meta.get("native_evidence", {}).get("synthetic_fixture"))


def kinds(native):
    """Which evidence the native logic reads: {"velocities": bool, "trajectory": None|"process"|"transfer"}."""
    if not hasattr(native, "_prb_evidence"):
        logic = getattr(native, "_logic", None)
        sources = ""
        for cls in type(logic).__mro__ if logic is not None else ():
            module = inspect.getmodule(cls)
            if module is not None and module.__name__ != "builtins":
                try:
                    sources += inspect.getsource(module)
                except (OSError, TypeError):
                    pass
        trajectory = None
        if hasattr(native, "reference_trajectory"):
            fixture = native.reference_trajectory(sorted(native.PERSONAS)[0])
            trajectory = "process" if isinstance(fixture, dict) and "trajectory" in fixture else "transfer"
        native._prb_evidence = {"velocities": "linear_velocity_m_s" in sources, "trajectory": trajectory}
    return native._prb_evidence


def _at_rest(native, state):
    for name in [*native.CONFIG.get("objects", {}), *native.CONFIG.get("fixtures", {})]:
        if isinstance(state.get(name), dict):
            state[name]["linear_velocity_m_s"] = [0.0, 0.0, 0.0]
            state[name]["angular_velocity_rad_s"] = [0.0, 0.0, 0.0]
    return state


def initial_state(native):
    state = copy.deepcopy(native.initial_state())
    return _at_rest(native, state) if kinds(native)["velocities"] else state


def reference_state(native, persona):
    state = copy.deepcopy(native.reference_state(persona))
    kind = kinds(native)
    if kind["velocities"]:
        _at_rest(native, state)
    if kind["trajectory"]:
        fixture = native.reference_trajectory(persona)
        state["_trajectory"] = fixture["trajectory"] if kind["trajectory"] == "process" else fixture
        state["_synthetic_fixture"] = True
    return state


def with_evidence(native, state, episode):
    """The final state plus what the recording measured: final velocities and the trajectory."""
    state = copy.deepcopy(state)
    if hasattr(native, "with_evidence"):
        state = native.with_evidence(state, episode)
    kind = kinds(native)
    t = np.asarray(episode.time, dtype=float)
    if len(t) < 2:
        return state
    if kind["velocities"]:
        for name in native.CONFIG.get("objects", {}):
            if isinstance(state.get(name), dict) and f"objects/{name}/pose" in episode.arrays:
                state[name].update(_final_velocity(t, episode.arrays[f"objects/{name}/pose"]))
        for name, cfg in native.CONFIG.get("fixtures", {}).items():
            if isinstance(state.get(name), dict) and f"fixtures/{name}/position" in episode.arrays:
                state[name].update(_joint_velocity(t, episode.arrays[f"fixtures/{name}/position"], cfg))
    if kind["trajectory"] == "process":
        state["_trajectory"] = _process_samples(native, episode, t)
    elif kind["trajectory"] == "transfer":
        name = next(iter(native.CONFIG["objects"]))
        contacts = _fixture_contacts(episode, len(t))
        state["_trajectory"] = [{"time_s": float(time), **_pose(row), **({"contacts": contacts[i]} if contacts else {})}
                                for i, (time, row) in enumerate(zip(t, episode.arrays[f"objects/{name}/pose"]))
                                if _finite(row)]
        if contacts:
            state["_synthetic_fixture"] = True
    return state


def record_fixture_contacts(episode, contacts):
    """A transfer reference episode's synthetic contacts, one list per recorded row."""
    payload = json.dumps(contacts, separators=(",", ":"), allow_nan=False).encode("utf-8")
    episode.arrays[TRANSFER_CONTACTS] = np.frombuffer(payload, dtype=np.uint8).copy()
    episode.meta["native_evidence"] = {"array": TRANSFER_CONTACTS, "source": "synthetic_evaluator_fixture",
                                       "synthetic_fixture": True}


def _fixture_contacts(episode, rows):
    meta, data = episode.meta, episode.arrays.get(TRANSFER_CONTACTS)
    if not (evaluation_fixture(meta) and meta.get("physics") is False and meta.get("scope") == "geometry_only"
            and isinstance(data, np.ndarray) and data.ndim == 1 and data.dtype == np.uint8):
        return None
    try:
        contacts = json.loads(data.tobytes().decode("utf-8"))
    except (ValueError, UnicodeError):
        return None
    return contacts if isinstance(contacts, list) and len(contacts) == rows else None


def _final_velocity(t, poses):
    last = len(t) - 1
    first = int(np.searchsorted(t, t[last] - VELOCITY_WINDOW_S))
    first = min(first, last - 1)
    dt = t[last] - t[first]
    a, b = poses[first], poses[last]
    if not (_finite(a) and _finite(b)) or dt <= 0:
        return {}
    linear = (b[:3] - a[:3]) / dt
    qa, qb = _unit(a[3:7]), _unit(b[3:7])
    delta = _qmul(qb, qa * [1, -1, -1, -1])
    if delta[0] < 0:
        delta = -delta
    angle = 2 * math.atan2(float(np.linalg.norm(delta[1:])), float(delta[0]))
    axis = delta[1:] / (np.linalg.norm(delta[1:]) or 1.0)
    return {"linear_velocity_m_s": [float(v) for v in linear],
            "angular_velocity_rad_s": [float(v) for v in axis * angle / dt]}


def _joint_velocity(t, values, cfg):
    """A fixture link's velocity from its joint rate: about the joint axis (revolute) or along it."""
    last = len(t) - 1
    first = min(int(np.searchsorted(t, t[last] - VELOCITY_WINDOW_S)), last - 1)
    dt = t[last] - t[first]
    if not (math.isfinite(values[first]) and math.isfinite(values[last])) or dt <= 0:
        return {}
    axis = cfg.get("axis", "Z")  # the joint's local axis; only the speed is checked, so the frame does not matter
    axis = np.eye(3)["XYZ".index(axis.upper())] if isinstance(axis, str) else np.asarray(axis, dtype=float)
    rate = (values[last] - values[first]) / dt * axis / (np.linalg.norm(axis) or 1.0)
    zero = [0.0, 0.0, 0.0]
    if cfg.get("type") == "prismatic":
        return {"linear_velocity_m_s": [float(v) for v in rate], "angular_velocity_rad_s": zero}
    return {"linear_velocity_m_s": zero, "angular_velocity_rad_s": [float(v) for v in rate]}


def _process_samples(native, episode, t):
    objects = list(native.CONFIG["objects"])
    fixtures = list(native.CONFIG.get("fixtures", {}))
    arrays = episode.arrays
    columns = {"base": arrays.get("robot/base_pose"), "left": arrays.get("robot/left_palm_pose"),
               "right": arrays.get("robot/right_palm_pose")}
    if any(c is None for c in columns.values()):
        return []  # the evaluator reports the missing samples as an invalid trajectory
    samples = []
    for i, time in enumerate(t):
        rows = [arrays[f"objects/{n}/pose"][i] for n in objects] + [c[i] for c in columns.values()]
        values = {n: arrays[f"fixtures/{n}/position"][i] for n in fixtures if f"fixtures/{n}/position" in arrays}
        if not all(_finite(r) for r in rows) or len(values) < len(fixtures) or not all(map(math.isfinite, values.values())):
            continue
        samples.append({"time_s": float(time),
                        "objects": {n: _pose(arrays[f"objects/{n}/pose"][i]) for n in objects},
                        "fixtures": {n: float(v) for n, v in values.items()},
                        "base": _pose(columns["base"][i]),
                        "palms": {side: _pose(columns[side][i]) for side in ("left", "right")}})
    return samples


def _pose(row):
    return {"position": [float(v) for v in row[:3]], "orientation_wxyz": [float(v) for v in row[3:7]]}


def _finite(row):
    return bool(np.all(np.isfinite(np.asarray(row, dtype=float))))


def _unit(q):
    q = np.asarray(q, dtype=float)
    return q / (np.linalg.norm(q) or 1.0)


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])
