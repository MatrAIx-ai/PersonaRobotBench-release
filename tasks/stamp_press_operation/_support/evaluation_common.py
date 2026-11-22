"""Pure Python evaluation of observed simulation traces, never policy commands."""

from __future__ import annotations

import math
from collections.abc import Mapping


def merged_config(defaults, supplied):
    config = dict(defaults)
    if supplied is not None:
        values = supplied.get("evaluation", supplied)
        config.update(values)
    return config


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def contact(sample, object_name=None):
    """Per-object contact, when available, takes priority over aggregate contact."""
    contacts = sample.get("robot_contacts")
    if isinstance(contacts, Mapping) and object_name in contacts:
        return contacts[object_name] is True
    return sample.get("robot_contact") is True


def validate_trace(trace, names, config, readiness=False):
    if not isinstance(trace, (list, tuple)) or len(trace) < 2:
        return "trace must contain at least two observed samples"
    previous = None
    for i, sample in enumerate(trace):
        if not isinstance(sample, Mapping):
            return f"sample {i} is not a mapping"
        now = sample.get("time_s")
        if not number(now) or now < 0:
            return f"sample {i} has invalid time_s"
        if previous is not None:
            if now <= previous:
                return f"sample {i} does not have a strictly increasing timestamp"
            if now - previous > config["max_sample_gap_s"] + 1e-9:
                return f"sample {i} leaves a gap larger than max_sample_gap_s"
        previous = now
        for field in ("positions_m", "velocities_m_s"):
            values = sample.get(field)
            if not isinstance(values, Mapping):
                return f"sample {i} is missing {field}"
            if any(not number(values.get(name)) for name in names):
                return f"sample {i} has missing or nonfinite {field}"
        if "robot_contact" in sample and not isinstance(sample["robot_contact"], bool):
            return f"sample {i} has nonboolean robot_contact"
        if "robot_contacts" in sample:
            if not isinstance(sample["robot_contacts"], Mapping) or any(
                not isinstance(value, bool) for value in sample["robot_contacts"].values()
            ):
                return f"sample {i} has invalid robot_contacts"
        if config.get("require_robot_contact", True):
            has_aggregate = isinstance(sample.get("robot_contact"), bool)
            has_individual = isinstance(sample.get("robot_contacts"), Mapping) and all(
                isinstance(sample["robot_contacts"].get(name), bool) for name in names
            )
            if not has_aggregate and not has_individual:
                return f"sample {i} lacks observed robot contact evidence"
        if readiness and not isinstance(sample.get("readiness"), bool):
            return f"sample {i} is missing boolean readiness"
    if trace[0]["time_s"] > config.get("max_initial_time_s", 0.05):
        return "trace omits the beginning of the episode"
    if trace[-1]["time_s"] - trace[0]["time_s"] + 1e-9 < config["minimum_duration_s"]:
        return "trace is shorter than minimum_duration_s"
    return None


def longest_interval(trace, predicate):
    """Duration between consecutive samples satisfying predicate, without bridging gaps."""
    start = None
    longest = 0.0
    for sample in trace:
        if predicate(sample):
            if start is None:
                start = sample["time_s"]
            longest = max(longest, sample["time_s"] - start)
        else:
            start = None
    return longest


def total_interval(trace, predicate):
    """Conservative total observed duration; does not count crossing sample intervals."""
    return sum(
        current["time_s"] - previous["time_s"]
        for previous, current in zip(trace, trace[1:])
        if predicate(previous) and predicate(current)
    )


def final_interval(trace, duration_s):
    cutoff = trace[-1]["time_s"] - duration_s
    # Include the last sample at/before cutoff, allowing timestamp arithmetic roundoff.
    # Without this allowance, a 120 Hz boundary can incorrectly include an extra step.
    start = 0
    for i, sample in enumerate(trace):
        if sample["time_s"] <= cutoff + 1e-9:
            start = i
        else:
            break
    return trace[start:]


def detect_cycles(trace, name, on_m, off_m):
    """Hysteresis edges from actual fixture position. Partial final cycles are retained."""
    cycles = []
    active = None
    for i, sample in enumerate(trace):
        position = sample["positions_m"][name]
        if active is None and position >= on_m:
            active = {"start_index": i, "start_s": sample["time_s"], "end_index": None, "end_s": None}
            cycles.append(active)
        elif active is not None and position <= off_m:
            active["end_index"] = i
            active["end_s"] = sample["time_s"]
            active = None
    return cycles


def invalid_result(persona, reason):
    return {
        "success": False,
        "completed": False,
        "persona": persona,
        "valid_trace": False,
        "checks": {"valid_trace": False},
        "metrics": {"progress": 0.0},
        "invalid_reason": reason,
    }


def result(persona, checks, metrics):
    success = all(checks.values())
    return {
        "success": success,
        "completed": success,
        "persona": persona,
        "valid_trace": True,
        "checks": checks,
        "metrics": metrics,
    }
