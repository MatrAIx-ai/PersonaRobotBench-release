"""Validate measured native evidence before task-specific recording and scoring.

Only supported recorded envelopes are accepted. The original sample sequence is
returned by identity; no evidence is converted or synthesized.
"""
import math
from collections.abc import Mapping


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _object_measurements(objects):
    if not isinstance(objects, Mapping) or not objects:
        raise ValueError("Native samples require measured object states")
    for state in objects.values():
        if not isinstance(state, Mapping):
            raise ValueError("Malformed native measured object state")
        position, orientation = state.get("position"), state.get("orientation_wxyz")
        pose = (isinstance(position, (list, tuple)) and len(position) == 3
                and all(_number(v) for v in position)
                and isinstance(orientation, (list, tuple)) and len(orientation) == 4
                and all(_number(v) for v in orientation)
                and sum(v * v for v in orientation) > 0)
        if not pose and not _number(state.get("joint_position")):
            raise ValueError("Native object state requires a finite measured pose or fixture coordinate")


def _measured_row_time(row, kind):
    if not isinstance(row, Mapping):
        raise ValueError("Native measured evidence rows must be mappings")
    if row.get("synthetic_fixture") or "synthetic" in str(row.get("phase", "")).lower():
        raise ValueError("Synthetic rows are not native measured evidence")
    if kind == "frames":
        clock = row.get("time_s")
        sample = row.get("sample")
        step = row.get("step")
        if (not isinstance(step, int) or isinstance(step, bool) or step < 0
                or not isinstance(sample, Mapping)
                or not isinstance(row.get("contacts"), (list, tuple))):
            raise ValueError("Malformed native contact frame")
        sample_time = sample.get("time")
        if not _number(sample_time) or not _number(clock) or abs(sample_time - clock) > 1e-9:
            raise ValueError("Native contact frame/sample clocks differ")
        _object_measurements(sample.get("objects"))
    elif kind in ("samples", "rows"):
        clock = row.get("time", row.get("time_s"))
        _object_measurements(row.get("objects"))
    else:
        clock = row.get("time_s", row.get("time"))
        # Existing native traces have three distinct measured forms: scalar
        # fixture travel (push/speaker), named whole-object states (manipulation
        # and whiteboard), or one directly measured pose (transfer tasks).
        if "positions_m" in row:
            positions = row["positions_m"]
            if (not isinstance(positions, Mapping) or not positions
                    or any(not _number(v) for v in positions.values())):
                raise ValueError("Native trace rows require measured scalar positions")
        elif "objects" in row:
            _object_measurements(row["objects"])
        elif "position" in row:
            _object_measurements({"measured_body": row})
        else:
            raise ValueError("Native trace row has no recognized measured state")
    if not _number(clock) or clock < 0:
        raise ValueError("Native measured evidence requires a finite nonnegative clock")
    return float(clock)


def native_evidence_samples(evidence, *, physical_runtime):
    """Recognize actual backend envelopes without inventing or converting data.

    This is a shape/emptiness gate, not a replacement native validator.  The
    unchanged ``record_episode_evidence`` and scorer subsequently validate and
    consume the complete original envelope, including contacts and provenance.
    """
    if physical_runtime is not True:
        raise ValueError("Native measured evidence requires physical runtime")
    if isinstance(evidence, Mapping):
        if any(evidence.get(k) for k in ("synthetic_fixture", "_synthetic_fixture", "evaluation_fixture")):
            raise ValueError("Synthetic evidence cannot validate runtime success")
        present = [k for k in ("trace", "samples", "frames", "rows") if k in evidence]
        if len(present) != 1:
            raise ValueError("Native measured evidence requires one recognized envelope")
        kind = present[0]
        samples = evidence[kind]
    else:
        samples = evidence
        if isinstance(samples, (list, tuple)) and samples and isinstance(samples[0], Mapping):
            kind = "trace"
        else:
            kind = "trace"
    if not isinstance(samples, (list, tuple)) or not samples:
        raise ValueError("Required native measured evidence is empty or malformed")
    previous = None
    previous_step = None
    for row in samples:
        clock = _measured_row_time(row, kind)
        if previous is not None and clock <= previous:
            raise ValueError("Native measured evidence clock must advance")
        if kind == "frames":
            if previous_step is not None and row["step"] != previous_step + 1:
                raise ValueError("Native contact frame steps must be consecutive")
            previous_step = row["step"]
        previous = clock
    return samples
