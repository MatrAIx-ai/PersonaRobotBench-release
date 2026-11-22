"""Lossless streaming trace storage and bounded bookkeeping, without rescoring.

All measured rows remain in the on-disk JSONL stream. The in-memory tail is
only a storage bound; it does not choose a passing interval or change a metric.
"""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
import gzip
import io
import json
import math
from pathlib import Path


@contextmanager
def open_trace(path, mode="rt"):
    """Read plain/gzip traces, or create a new trace without overwriting evidence.

    Both ``xt`` and ``wt`` create exclusively. Gzip output is selected by the
    explicit .gz suffix, uses a fixed header and preserves the UTF-8 row bytes.
    Reads also recognize gzip magic for historical files with another suffix.
    """
    path = Path(path)
    if mode not in {"rt", "xt", "wt"}:
        raise ValueError("Trace mode must be rt, xt or wt")
    writing = mode != "rt"
    with path.open("xb" if writing else "rb") as raw:
        if writing:
            compressed = path.suffix == ".gz"
        else:
            compressed = raw.read(2) == b"\x1f\x8b"
            raw.seek(0)
            if path.suffix == ".gz" and not compressed:
                raise ValueError("A .gz trace lacks its gzip header")
        if compressed:
            with gzip.GzipFile(filename="", fileobj=raw,
                               mode="wb" if writing else "rb",
                               compresslevel=3, mtime=0 if writing else None) as binary:
                with io.TextIOWrapper(binary, encoding="utf-8", newline="\n") as text:
                    yield text
        else:
            with io.TextIOWrapper(raw, encoding="utf-8", newline="\n") as text:
                yield text


def _finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Trace contains a nonfinite number")
    return number


def _reject_constant(value):
    raise ValueError("Trace contains a nonfinite constant: " + value)


def _unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("Trace contains a duplicate object key")
        value[key] = item
    return value


def iter_trace(path):
    """Yield every recorded row, rejecting corrupt or ambiguous JSONL data."""
    with open_trace(path) as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                row = json.loads(line, parse_float=_finite_float,
                                 parse_constant=_reject_constant,
                                 object_pairs_hook=_unique_object)
                if not isinstance(row, dict):
                    raise ValueError("Trace rows must be objects")
            except ValueError as error:
                raise ValueError(f"Invalid trace row {line_number} in {path}") from error
            yield row


class TraceTail:
    """Retain a bounded tail plus whole-episode safety counters.

    Counters cover evicted rows too. Initial penetration uses exactly the
    original selected-contact separations during the initial-settle phase.
    """
    def __init__(self, capacity=512):
        if type(capacity) is not int or capacity < 32:
            raise ValueError("Trace tail must retain at least the fixed 32-row window")
        self.capacity = capacity
        self._tail = deque(maxlen=capacity)
        self._last_time = None
        self.count = 0
        self.sleeping_count = 0
        self.invalid_count = 0
        self.initial_penetration_max = 0.0

    @property
    def tail(self):
        return list(self._tail)

    def append(self, frame):
        if not isinstance(frame, dict):
            raise ValueError("Measured trace frame must be an object")
        t = frame.get("t")
        if (type(t) not in (int, float) or not math.isfinite(t) or t < 0
                or (self._last_time is not None and t <= self._last_time)):
            raise ValueError("Measured trace times must be finite and strictly increasing")
        sleep = frame.get("object_sleep_states")
        valid = frame.get("contact_measurements_valid")
        separation = frame.get("contact_separations_m")
        if (not isinstance(sleep, dict) or not sleep
                or any(type(value) is not bool for value in sleep.values())
                or type(valid) is not bool or not isinstance(separation, list)
                or any(type(value) not in (int, float) or not math.isfinite(value)
                       for value in separation)):
            raise ValueError("Trace safety counters require actual valid measured fields")
        if not isinstance(frame.get("phase"), str):
            raise ValueError("Trace frame lacks its explicit phase")
        self._tail.append(frame)
        self._last_time = t
        self.count += 1
        self.sleeping_count += int(any(sleep.values()))
        self.invalid_count += int(not valid)
        if frame["phase"] == "initial_settle":
            self.initial_penetration_max = max(
                self.initial_penetration_max, max([-value for value in separation] + [0.0]))

