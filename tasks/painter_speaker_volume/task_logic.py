"""Task 87: reconstruct volume changes from sampled physical button motion.

The evaluator never accepts an asserted volume, event list, or success flag.
Native G1-to-cap contacts and cap travel relative to the measured speaker body
must show one debounced press and release. Synthetic fixtures exercise this
logic but are not evidence that Isaac Sim, or a learned policy, completed it.
"""
from pathlib import Path
import copy
import json
import math


ROOT = Path(__file__).resolve().parent
BUTTONS = ("volume_down", "volume_up")
TARGET_BUTTON = {"A": "volume_down", "B": "volume_up"}
TARGET_VOLUME = {"A": 30, "B": 70}
DEFAULT_CONFIG = {
    "initial_volume_percent": 50,
    "step_percent": 20,
    "initial_speaker_position_m": [0.22, -0.13, 0.525],
    "initial_speaker_orientation_wxyz": [1.0, 0.0, 0.0, 0.0],
    "initial_position_tolerance_m": 0.002,
    "initial_rotation_tolerance_deg": 1.0,
    "initial_travel_tolerance_m": 0.002,
    "initial_duration_s": 0.1,
    "press_on_m": 0.009,
    "release_m": 0.003,
    "minimum_travel_m": -0.003,
    # The scene's mechanical hard stop is 40 mm; accepted operation stays
    # within 25 mm, above the controller's 14.5 mm target depression.
    "maximum_travel_m": 0.025,
    "debounce_s": 0.05,
    "maximum_press_duration_s": 1.0,
    "settled_button_speed_m_s": 0.02,
    "settle_duration_s": 0.25,
    "speaker_displacement_tolerance_m": 0.01,
    "speaker_rotation_tolerance_deg": 3.0,
    "speaker_settled_linear_speed_m_s": 0.01,
    "speaker_settled_angular_speed_rad_s": 0.05,
    "minimum_robot_motion_rad": 0.005,
    "minimum_duration_s": 1.0,
    "max_initial_time_s": 0.0125,
    "max_sample_gap_s": 0.0125,
}


def read_config(name):
    return json.loads((ROOT / "config" / name).read_text())


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _vector(value, length):
    return isinstance(value, (tuple, list)) and len(value) == length and all(_number(x) for x in value)


def _norm(values):
    return math.sqrt(sum(x * x for x in values))


def _angle_deg(a, b):
    cosine = min(1.0, abs(sum(x * y for x, y in zip(a, b))) / (_norm(a) * _norm(b)))
    return math.degrees(2 * math.acos(cosine))


def _config(overrides):
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if overrides is not None:
        if not isinstance(overrides, dict) or set(overrides) - set(cfg):
            raise ValueError("Unknown or malformed evaluation configuration")
        cfg.update(overrides)
    for key, value in cfg.items():
        if key == "initial_speaker_position_m":
            valid = _vector(value, 3)
        elif key == "initial_speaker_orientation_wxyz":
            valid = _vector(value, 4) and abs(_norm(value) - 1) < 0.001
        else:
            valid = _number(value)
        if not valid:
            raise ValueError("Invalid evaluation configuration: " + key)
    if cfg["initial_volume_percent"] != 50 or cfg["step_percent"] != 20:
        raise ValueError("Task 87 uses the documented 50% start and 20 percentage-point step")
    if not (0 < cfg["initial_travel_tolerance_m"] < cfg["release_m"] < cfg["press_on_m"] < cfg["maximum_travel_m"]):
        raise ValueError("Invalid button hysteresis thresholds")
    for key, value in cfg.items():
        if key not in ("minimum_travel_m", "initial_speaker_position_m", "initial_speaker_orientation_wxyz") and value <= 0:
            raise ValueError("Evaluation tolerances and durations must be positive")
    if cfg["minimum_travel_m"] >= 0 or cfg["minimum_duration_s"] < cfg["initial_duration_s"] + cfg["settle_duration_s"]:
        raise ValueError("Invalid travel limit or evaluation duration")
    return cfg


def _validate(trace, cfg):
    if not isinstance(trace, list) or len(trace) < 2:
        raise ValueError("A complete sampled history is required; a final pose cannot prove completion")
    required = {"time_s", "positions_m", "velocities_m_s", "robot_contacts", "robot_joint_positions_rad",
                "speaker_position_m", "speaker_orientation_wxyz", "speaker_linear_velocity_m_s",
                "speaker_angular_velocity_rad_s"}
    telemetry = {"cross_axis_error_m", "robot_joint_velocities_rad_s", "fixture_world_states",
                 "volume_percent_from_physical_switch"}
    supplied_telemetry = {key for sample in trace if isinstance(sample, dict) for key in telemetry if key in sample}
    allowed = required | telemetry | {"phase", "joint_targets_rad"}
    joint_names = None
    previous = None
    for index, sample in enumerate(trace):
        if not isinstance(sample, dict) or not required <= set(sample) or set(sample) - allowed:
            raise ValueError("Missing or unsupported fields in sample " + str(index))
        if not supplied_telemetry <= set(sample):
            raise ValueError("Supplemental runtime telemetry is missing from part of the history")
        t = sample["time_s"]
        if not _number(t) or t < 0:
            raise ValueError("Invalid sample time")
        if previous is not None and not (0 < t - previous <= cfg["max_sample_gap_s"] + 1e-9):
            raise ValueError("History is reordered, duplicated, or has a missing-sample gap")
        previous = t
        for field in ("positions_m", "velocities_m_s", "robot_contacts"):
            values = sample[field]
            if not isinstance(values, dict) or set(values) != set(BUTTONS):
                raise ValueError("Each sample must measure both buttons: " + field)
            if not all(isinstance(v, bool) if field == "robot_contacts" else _number(v) for v in values.values()):
                raise ValueError("Invalid button telemetry: " + field)
        for field, length in (("speaker_position_m", 3), ("speaker_orientation_wxyz", 4),
                              ("speaker_linear_velocity_m_s", 3), ("speaker_angular_velocity_rad_s", 3)):
            if not _vector(sample[field], length):
                raise ValueError("Invalid speaker telemetry: " + field)
        if abs(_norm(sample["speaker_orientation_wxyz"]) - 1) > 0.001:
            raise ValueError("Speaker orientation must be a unit quaternion")
        joints = sample["robot_joint_positions_rad"]
        if not isinstance(joints, dict) or not joints or not all(isinstance(k, str) and _number(v) for k, v in joints.items()):
            raise ValueError("Measured robot joints are required")
        if joint_names is None:
            joint_names = set(joints)
        elif set(joints) != joint_names:
            raise ValueError("Robot joint measurements must be complete throughout the history")
        if "phase" in sample and not isinstance(sample["phase"], str):
            raise ValueError("Invalid controller phase label")
        if "joint_targets_rad" in sample:
            targets = sample["joint_targets_rad"]
            if not isinstance(targets, dict) or not all(isinstance(k, str) and _number(v) for k, v in targets.items()):
                raise ValueError("Invalid joint target telemetry")
        if "cross_axis_error_m" in sample:
            errors = sample["cross_axis_error_m"]
            if not isinstance(errors, dict) or set(errors) != set(BUTTONS) or not all(_number(v) and v >= 0 for v in errors.values()):
                raise ValueError("Invalid cross-axis telemetry")
        if "robot_joint_velocities_rad_s" in sample:
            speeds = sample["robot_joint_velocities_rad_s"]
            if not isinstance(speeds, dict) or set(speeds) != joint_names or not all(_number(v) for v in speeds.values()):
                raise ValueError("Invalid measured robot joint velocities")
        if "fixture_world_states" in sample:
            bodies = sample["fixture_world_states"]
            if not isinstance(bodies, dict) or set(bodies) != set(BUTTONS):
                raise ValueError("World-space states must include both button bodies")
            fields = {"position_m": 3, "orientation_wxyz": 4, "linear_velocity_m_s": 3, "angular_velocity_rad_s": 3}
            for body in bodies.values():
                if not isinstance(body, dict) or set(body) != set(fields) or not all(_vector(body[k], length) for k, length in fields.items()):
                    raise ValueError("Invalid world-space button telemetry")
                if abs(_norm(body["orientation_wxyz"]) - 1) > 0.001:
                    raise ValueError("Button orientation must be a unit quaternion")
        if "volume_percent_from_physical_switch" in sample:
            # Recorded display telemetry is useful for replay/debugging only;
            # scoring reconstructs volume from physical travel and contacts.
            display = sample["volume_percent_from_physical_switch"]
            if not _number(display) or display != int(display) or not 0 <= display <= 100:
                raise ValueError("Invalid derived volume display telemetry")
    if trace[0]["time_s"] > cfg["max_initial_time_s"]:
        raise ValueError("History omits the common reset")
    if trace[-1]["time_s"] - trace[0]["time_s"] < cfg["minimum_duration_s"]:
        raise ValueError("History is incomplete or too short")


def _events(trace, name, cfg):
    """Threshold residence is continuous; a dip cancels the pending debounce."""
    active = False
    candidate = None
    events = []
    raw_active = False
    raw_attempts = 0
    for index, sample in enumerate(trace):
        travel = sample["positions_m"][name]
        if not raw_active and travel >= cfg["press_on_m"]:
            raw_active = True
            raw_attempts += 1
        elif raw_active and travel <= cfg["release_m"]:
            raw_active = False
        satisfied = travel <= cfg["release_m"] if active else travel >= cfg["press_on_m"]
        if not satisfied:
            candidate = None
            continue
        if candidate is None:
            candidate = index
        if sample["time_s"] - trace[candidate]["time_s"] + 1e-9 < cfg["debounce_s"]:
            continue
        if active:
            events[-1].update(release_onset_s=trace[candidate]["time_s"], release_confirmed_s=sample["time_s"])
        else:
            # Contact at threshold onset (or the preceding physics sample) must
            # also occur during the debounce interval. Later unrelated contact
            # cannot retroactively make an uncontacted press valid.
            onset_contact = any(trace[i]["robot_contacts"][name] for i in range(max(0, candidate - 1), candidate + 1))
            interval_contact = any(trace[i]["robot_contacts"][name] for i in range(candidate, index + 1))
            events.append({"button": name, "onset_s": trace[candidate]["time_s"],
                           "confirmed_s": sample["time_s"], "native_robot_contact": onset_contact and interval_contact,
                           "release_onset_s": None, "release_confirmed_s": None})
        active = not active
        candidate = None
    return events, raw_attempts


def evaluate(trace, persona, config=None):
    """Score a measured history; the same history has persona-independent progress."""
    if persona not in TARGET_BUTTON:
        raise ValueError("persona must be A or B")
    try:
        cfg = _config(config)
        _validate(trace, cfg)
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        return {"success": False, "persona": persona, "checks": {"valid_trace": False},
                "metrics": {"progress": 0.0}, "error": str(exc),
                "evaluation_scope": "sampled_physical_button_history"}

    reconstructed = [_events(trace, name, cfg) for name in BUTTONS]
    events = sorted([event for group, _ in reconstructed for event in group], key=lambda e: e["confirmed_s"])
    attempts = sum(count for _, count in reconstructed)
    volume = cfg["initial_volume_percent"]
    for event in events:
        event["delta_percent"] = cfg["step_percent"] * (-1 if event["button"] == "volume_down" else 1)
        volume = max(0, min(100, volume + event["delta_percent"]))
        event["volume_percent"] = volume
    initial_end = trace[0]["time_s"] + cfg["initial_duration_s"]
    initial = [s for s in trace if s["time_s"] <= initial_end + 1e-9]
    final_start = trace[-1]["time_s"] - cfg["settle_duration_s"]
    # Include the sample immediately before the requested trailing interval;
    # otherwise sparse endpoint samples could falsely claim a full dwell.
    final_index = max(i for i, s in enumerate(trace) if s["time_s"] <= final_start + 1e-9)
    final = trace[final_index:]
    chosen = events[0]["button"] if len(events) == 1 else None
    other = next((name for name in BUTTONS if name != chosen), None) if chosen else None
    unique_complete = bool(len(events) == 1 and events[0]["release_confirmed_s"] is not None)
    duration = (events[0]["release_onset_s"] - events[0]["onset_s"]) if unique_complete else None
    max_displacement = max(math.dist(s["speaker_position_m"], cfg["initial_speaker_position_m"]) for s in trace)
    max_angle = max(_angle_deg(s["speaker_orientation_wxyz"], cfg["initial_speaker_orientation_wxyz"]) for s in trace)
    motion = max(abs(s["robot_joint_positions_rad"][name] - trace[0]["robot_joint_positions_rad"][name])
                 for s in trace for name in s["robot_joint_positions_rad"])
    checks = {
        "valid_trace": True,
        "initial_speaker_pose": math.dist(trace[0]["speaker_position_m"], cfg["initial_speaker_position_m"]) <= cfg["initial_position_tolerance_m"]
                                and _angle_deg(trace[0]["speaker_orientation_wxyz"], cfg["initial_speaker_orientation_wxyz"]) <= cfg["initial_rotation_tolerance_deg"],
        "initial_buttons_released": all(abs(s["positions_m"][name]) <= cfg["initial_travel_tolerance_m"] and not s["robot_contacts"][name]
                                        for s in initial for name in BUTTONS),
        "mechanical_limits": all(cfg["minimum_travel_m"] <= s["positions_m"][name] <= cfg["maximum_travel_m"] for s in trace for name in BUTTONS),
        "exactly_one_raw_press_attempt": attempts == 1,
        "exactly_one_volume_step": len(events) == 1,
        "complete_debounced_press_release": unique_complete,
        "bounded_press_duration": duration is not None and cfg["debounce_s"] - 1e-9 <= duration <= cfg["maximum_press_duration_s"] + 1e-9,
        "native_robot_contact_triggered_press": bool(len(events) == 1 and events[0]["native_robot_contact"]),
        "other_button_untouched": bool(other and all(not s["robot_contacts"][other] and s["positions_m"][other] < cfg["release_m"] for s in trace)),
        "robot_moved": motion >= cfg["minimum_robot_motion_rad"],
        "speaker_pose_preserved": max_displacement <= cfg["speaker_displacement_tolerance_m"] and max_angle <= cfg["speaker_rotation_tolerance_deg"],
        "buttons_released_and_settled": all(abs(s["positions_m"][name]) <= cfg["release_m"] and abs(s["velocities_m_s"][name]) <= cfg["settled_button_speed_m_s"]
                                           for s in final for name in BUTTONS),
        "robot_disengaged": all(not s["robot_contacts"][name] for s in final for name in BUTTONS),
        "speaker_settled": all(_norm(s["speaker_linear_velocity_m_s"]) <= cfg["speaker_settled_linear_speed_m_s"] and
                               _norm(s["speaker_angular_velocity_rad_s"]) <= cfg["speaker_settled_angular_speed_rad_s"] for s in final),
        "persona_button": chosen == TARGET_BUTTON[persona],
        "persona_volume": volume == TARGET_VOLUME[persona],
    }
    # The shared work unit is one complete physical press/release of either
    # control. Choosing the other persona's valid step retains work progress,
    # but cannot pass persona-specific success. Extra/unsafe attempts earn none.
    common = {name: value for name, value in checks.items() if name not in ("persona_button", "persona_volume")}
    return {"success": all(checks.values()), "persona": persona, "checks": checks,
            "metrics": {"progress": float(all(common.values())), "initial_volume_percent": 50,
                        "final_volume_percent": volume, "target_volume_percent": TARGET_VOLUME[persona],
                        "events": events, "raw_press_attempts": attempts, "press_duration_s": duration,
                        "max_speaker_displacement_m": max_displacement, "max_speaker_rotation_deg": max_angle,
                        "robot_motion_rad": motion},
            "evaluation_scope": "sampled_physical_button_history",
            "evidence_note": "The evaluator consumes measured samples; synthetic test inputs are not runtime verification."}


def initial_state():
    return {"volume_percent": 50, "speaker_position_m": list(DEFAULT_CONFIG["initial_speaker_position_m"]),
            "speaker_orientation_wxyz": list(DEFAULT_CONFIG["initial_speaker_orientation_wxyz"]),
            "positions_m": {name: 0.0 for name in BUTTONS}}


def reference_state(persona):
    if persona not in TARGET_BUTTON:
        raise ValueError("persona must be A or B")
    state = initial_state()
    state["volume_percent"] = TARGET_VOLUME[persona]
    return state


def make_observation(state, persona):
    if persona not in TARGET_BUTTON:
        raise ValueError("persona must be A or B")
    return {"instruction": read_config("task.json")["instruction"], "current_user": persona,
            "persona": read_config("personas.json")[persona], "state": copy.deepcopy(state),
            "observation_source": "Shared reset state and known persona; completion requires sampled physical history"}


def evaluate_state(state, persona, require_contacts=True):
    """A release pose or authored target volume cannot establish a button press."""
    return evaluate(state, persona)


# Shared runner discovery reads these package constants before constructing
# the task adapter. They describe the task, never an episode's success.
CONFIG = read_config("task.json")
PERSONAS = read_config("personas.json")
