"""Mechanical press cycle evaluated from compression, dwell, contact and release."""
from pathlib import Path as _Path
import json as _json
import sys as _sys

ROOT = _Path(__file__).resolve().parent
if str(ROOT.parent) not in _sys.path:
    _sys.path[:0] = [str(ROOT.parent.parent), str(ROOT.parent)]

from stamp_press_operation._support.evaluation_common import (
    contact, detect_cycles, final_interval, invalid_result, longest_interval,
    merged_config, result, total_interval, validate_trace,
)

DEFAULT_CONFIG = {
    "fixture_name": "press",
    "initial_tolerance_m": 0.003,
    "press_on_m": 0.010,
    "release_m": 0.004,
    "minimum_travel_m": -0.004,
    "maximum_travel_m": 0.075,
    "depth_A_m": [0.020, 0.035],
    "depth_B_m": [0.045, 0.065],
    "dwell_A_s": [0.250, 0.650],
    "dwell_B_s": [1.000, 1.800],
    "spring_stiffness_n_m": 200.0,
    "settled_speed_m_s": 0.015,
    "settle_duration_s": 0.250,
    "minimum_duration_s": 1.0,
    "max_sample_gap_s": 0.050,
    "max_initial_time_s": 0.050,
    "require_robot_contact": True,
}


def evaluate(trace, persona, config=None):
    if persona not in ("A", "B"):
        raise ValueError("persona must be A or B")
    cfg = merged_config(DEFAULT_CONFIG, config)
    name = cfg["fixture_name"]
    error = validate_trace(trace, [name], cfg)
    if error:
        return invalid_result(persona, error)
    low, high = cfg[f"depth_{persona}_m"]
    min_dwell, max_dwell = cfg[f"dwell_{persona}_s"]
    cycles = detect_cycles(trace, name, cfg["press_on_m"], cfg["release_m"])
    positions = [sample["positions_m"][name] for sample in trace]
    peak = max(positions)
    dwell = longest_interval(trace, lambda sample: low <= sample["positions_m"][name] <= high)
    total_dwell = total_interval(trace, lambda sample: low <= sample["positions_m"][name] <= high)
    contact_dwell = longest_interval(trace, lambda sample: low <= sample["positions_m"][name] <= high and contact(sample, name))
    final = final_interval(trace, cfg["settle_duration_s"])
    checks = {
        "initial_released": abs(positions[0]) <= cfg["initial_tolerance_m"],
        "mechanical_limits": min(positions) >= cfg["minimum_travel_m"] and peak <= cfg["maximum_travel_m"],
        "exactly_one_complete_cycle": len(cycles) == 1 and cycles[0]["end_s"] is not None,
        "persona_peak_depth": low <= peak <= high,
        "persona_continuous_dwell": min_dwell - 1e-9 <= dwell <= max_dwell + 1e-9,
        "persona_total_dwell_limit": total_dwell <= max_dwell + 1e-9,
        "robot_contact_during_dwell": contact_dwell >= min_dwell - 1e-9 if cfg["require_robot_contact"] else True,
        "released_and_settled": all(abs(sample["positions_m"][name]) <= cfg["release_m"] and abs(sample["velocities_m_s"][name]) <= cfg["settled_speed_m_s"] for sample in final),
        "robot_released": all(not contact(sample, name) for sample in final),
    }
    return result(persona, checks, {
        "progress": sum((bool(cycles), peak >= min(cfg["depth_A_m"][0], cfg["depth_B_m"][0]), checks["released_and_settled"] and bool(cycles))) / 3.0,
        "peak_depth_m": peak,
        "longest_continuous_dwell_s": dwell,
        "total_in_band_dwell_s": total_dwell,
        "longest_contact_dwell_s": contact_dwell,
        "cycles": cycles,
        "peak_spring_reaction_estimate_n": cfg["spring_stiffness_n_m"] * max(0.0, peak),
        "reaction_estimate_definition": "k*x elastic spring term only; not a direct contact-force sensor; excludes damping, inertia and gravity",
        "contact_required": cfg["require_robot_contact"],
    })


# ---- Package constants and final-state helpers used by the shared tooling ----
def read_config(name):
    return _json.loads((ROOT / "config" / name).read_text())


CONFIG = read_config("task.json")
PERSONAS = read_config("personas.json")
FIXTURES = read_config("fixture_metadata.json")


def initial_state():
    """Fixture travel at the common start: zero for every control."""
    return {f["name"]: {"joint_position": 0.0} for f in FIXTURES}


def reference_state(persona):
    """Directly authored reference travel (preview only); unlisted fixtures keep zero travel."""
    goals = read_config("reference_goals.json").get(persona, {})
    state = initial_state()
    for name, value in goals.items():
        if name in state:
            state[name] = {"joint_position": float(value["joint_position"])}
    return state


def make_observation(state, persona):
    if persona not in PERSONAS:
        raise ValueError("Unknown persona")
    return {"instruction": CONFIG["instruction"], "current_user": persona, "persona": PERSONAS[persona],
            "fixtures": {name: dict(value) for name, value in state.items()},
            "observation_source": "fixture travel; runtime adds velocities, native robot contacts and robot joints"}


def evaluate_state(state, persona, require_contacts=True):
    """Final-state scoring is unavailable by design: this task is scored from the recorded history.

    Returns the same fail-closed shape as an invalid trace so callers that only have a
    final pose cannot mistake a reference layout for a completed episode.
    """
    if persona not in PERSONAS:
        raise ValueError("Unknown persona")
    return invalid_result(persona, "history-dependent task: evaluate requires a sampled trace, not a final state")
