"""Seeded initial layouts: same scene and instruction, perturbed object poses.

Seed 0 is the canonical authored layout. Other seeds jitter object positions in
XY and their yaw (heights are untouched, so objects stay on their supports).
A sample is accepted only if every native check that holds in the canonical
layout still holds (no new overlaps or invalid placements) and no persona's
goal is already satisfied.
"""
import copy
import math

import numpy as np


def _yaw_quat(yaw):
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


def _holding_checks(task, state):
    held = set()
    for persona in task.persona_ids():
        result = task.native_evaluate(state, persona)
        held |= {(persona, name) for name, ok in result.get("checks", {}).items() if ok}
    return held


def sample_initial_state(task, seed, max_attempts=500):
    """Deterministic initial state for (task, seed)."""
    if hasattr(task.native, "seeded_initial_state"):
        return task.native.seeded_initial_state(seed)
    canonical = task.initial_state()
    jitter = task.spec.get("layout_randomization", {}).get("objects", {})
    if seed == 0 or not jitter:
        return canonical
    required = _holding_checks(task, canonical)
    rng = np.random.default_rng([task.entry.layout_seed, int(seed)])
    for _ in range(max_attempts):
        state = copy.deepcopy(canonical)
        for name, spec in jitter.items():
            pose = state[name]
            dx, dy = rng.uniform(-1, 1, 2) * spec.get("xy_jitter_m", 0.0)
            pose["position"][0] += float(dx)
            pose["position"][1] += float(dy)
            yaw = math.radians(spec.get("yaw_jitter_deg", 0.0)) * float(rng.uniform(-1, 1))
            pose["orientation_wxyz"] = [float(v) for v in _qmul(_yaw_quat(yaw), pose["orientation_wxyz"])]
        held = _holding_checks(task, state)
        solved = any(task.native_evaluate(state, p).get("success") for p in task.persona_ids())
        if required <= held and not solved:
            return state
    raise RuntimeError(f"No valid layout for {task.key} seed {seed} after {max_attempts} attempts")
