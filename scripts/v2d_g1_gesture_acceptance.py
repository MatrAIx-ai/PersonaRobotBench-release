"""Versioned instruction alignment for fresh, measured static G1 gesture episodes.

The archived semantic checker and its controls remain unchanged. This additional
contract checks the existing instruction's right hand, one-second held pose and
return to the initial side position. It does not score persona or physical quality,
and it does not convert an authored robot episode into source-motion evidence.

Only static gestures are admitted in v1. Dynamic flick/snap need their own temporal
contract; they return NOT_SUPPORTED rather than borrowing a static-pose rule.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

try:
    from . import v2d_g1_gesture_score as semantic
except ImportError:
    import v2d_g1_gesture_score as semantic


VERSION = "v2d.g1_static_gesture_instruction_alignment.v1"
SUPPORTED = frozenset(("thumb_up", "thumb_down", "ok", "victory", "hush"))
HOLD_SECONDS = 1.0  # Explicit existing instruction, not the historical 0.5s checker.
POSITION_TOLERANCE_M = semantic.THRESHOLDS["hold_motion_max_m"]
MAX_FRAME_GAP_SECONDS = 2.0 / 30.0  # Measured controller records at 30Hz.
REST_LINKS = ("right_wrist_yaw_link", "right_hand_C_MC")


def _point(row, name):
    return np.asarray(row["links"][name], dtype=float)


def _relative(row, name):
    return _point(row, name) - _point(row, "torso_link")


def _validate_trace(trace):
    if not isinstance(trace, list) or len(trace) < 2:
        raise ValueError("At least two measured frames are required")
    times = np.asarray([row["t"] for row in trace], dtype=float)
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Measured timestamps must be finite and strictly increasing")
    if np.any(np.diff(times) > MAX_FRAME_GAP_SECONDS + 1e-9):
        raise ValueError("Trace has an unobserved gap exceeding two 30Hz frame periods")
    for row in trace:
        if not row["links"]:
            raise ValueError("Missing measured link positions")
        for point in row["links"].values():
            p = np.asarray(point, dtype=float)
            if p.shape != (3,) or not np.isfinite(p).all():
                raise ValueError("Measured link positions must be finite 3D vectors")
    return times


def evaluate(trace, gesture, events):
    """Return separate native and instruction-aligned outcomes; never alter inputs.

    A held pose uses exactly the native right-hand geometry and its 2cm combined
    fingertip-displacement tolerance, but must last the instructed one second.
    Returning to the side means the FINAL measured wrist and palm each return
    within 2cm of their measured, torso-relative initial_settle positions, AFTER
    the successful hold. Initial rest must itself be below the native raised-hand
    boundary and on the robot's right. No finger reset is required by the wording.
    """
    result = dict(schema=VERSION, gesture=gesture, side="right",
                  native_semantic=None, aligned_task_success=None,
                  instruction_alignment=dict(status="NOT_EVALUATED", checks={}, metrics={}),
                  thresholds=dict(hold_seconds=HOLD_SECONDS,
                                  hold_motion_max_m=POSITION_TOLERANCE_M,
                                  return_position_max_m=POSITION_TOLERANCE_M,
                                  max_frame_gap_seconds=MAX_FRAME_GAP_SECONDS),
                  scope="Additional static-gesture instruction check; persona and physical scores unchanged")
    if gesture not in SUPPORTED:
        result["instruction_alignment"].update(status="NOT_SUPPORTED",
            reason="v1 only defines static gesture hold-and-return acceptance")
        return result
    try:
        times = _validate_trace(trace)
        result["native_semantic"] = semantic.score(trace, gesture, events)
        reference = None
        for row in trace:
            if row.get("phase") != "initial_settle":
                break
            reference = row
        if reference is None:
            result["instruction_alignment"]["reason"] = "Missing measured initial_settle reference"
            return result
        start = None
        anchor = None
        longest = 0.0
        first_hold_end = None
        right_geometry_seen = False
        for row in trace:
            metrics = semantic.hand_metrics(row, "right")
            correct = all(semantic.terms(gesture, metrics).values())
            right_geometry_seen |= correct
            if not correct:
                start = anchor = None
                continue
            if anchor is None or float(np.linalg.norm(metrics["tip_vector"] - anchor)) > POSITION_TOLERANCE_M:
                start, anchor = row["t"], metrics["tip_vector"]
            duration = float(row["t"] - start)
            longest = max(longest, duration)
            if first_hold_end is None and duration + 1e-9 >= HOLD_SECONDS:
                first_hold_end = float(row["t"])
        rest = _relative(reference, "right_hand_C_MC")
        reset_is_side = bool(rest[1] < 0 and rest[2] < semantic.THRESHOLDS["palm_above_torso_min_m"])
        distances = {name: float(np.linalg.norm(_relative(trace[-1], name) - _relative(reference, name)))
                     for name in REST_LINKS}
        returned = bool(reset_is_side and first_hold_end is not None and times[-1] > first_hold_end
                        and all(value <= POSITION_TOLERANCE_M for value in distances.values()))
        checks = dict(native_semantic_pass=result["native_semantic"]["outcome"] == "PASS",
                      measured_initial_rest_at_right_side=reset_is_side,
                      right_hand_semantics=bool(right_geometry_seen),
                      right_pose_held_one_second=first_hold_end is not None,
                      final_return_to_side_after_hold=returned)
        passed = all(checks.values())
        result["aligned_task_success"] = passed
        result["instruction_alignment"] = dict(status="PASS" if passed else "FAIL", checks=checks,
            failed=[name for name, value in checks.items() if not value],
            metrics=dict(longest_right_hold_seconds=longest, first_right_hold_end_s=first_hold_end,
                         initial_rest_time_s=float(reference["t"]), final_time_s=float(times[-1]),
                         final_distance_to_initial_rest_m=distances))
    except (ValueError, KeyError, TypeError, IndexError, FloatingPointError) as exc:
        result["instruction_alignment"].update(status="INVALID_EVIDENCE", reason=str(exc))
        result["aligned_task_success"] = None
    return result


def evaluate_directory(directory):
    """Read actual evidence, including bundled compressed traces, with input hashes."""
    directory = Path(directory)
    records, provenance = {}, {}
    for name in ("trace.json", "events.json", "verification.json"):
        path = directory / name
        if not path.is_file():
            path = directory / (name + ".gz")
        data = path.read_bytes()
        records[name] = json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)
        provenance[name] = dict(path=str(path.resolve()), sha256=hashlib.sha256(data).hexdigest())
    verification = records["verification.json"]
    if verification.get("status") != "EXECUTED":
        raise ValueError("Instruction acceptance requires an EXECUTED measured episode")
    result = evaluate(records["trace.json"], verification["gesture"], records["events.json"])
    result.update(clip_id=verification.get("clip"), evidence=provenance,
                  acceptance_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  native_checker_sha256=hashlib.sha256(Path(semantic.__file__).read_bytes()).hexdigest())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="New result file; existing evidence is never overwritten")
    args = parser.parse_args()
    result = evaluate_directory(args.run)
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.out:
        with args.out.open("x") as output:
            output.write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
