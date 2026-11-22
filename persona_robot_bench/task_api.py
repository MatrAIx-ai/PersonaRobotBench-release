"""Simulator-free access to a task package: native logic plus its benchmark spec.

Each task folder keeps its own `task_logic.py`; this module loads it under a
unique module name, so several tasks can be evaluated in one Python process.
"""
import copy
import importlib.util
import inspect
import json
import math
import os
import re
from functools import cached_property
from pathlib import Path

from . import evidence
from .registry import REPO_ROOT, resolve

SPEC_FILE = "benchmark.json"


def spec_path(entry):
    """The task's config/benchmark.json. A screening job sets PRB_SPEC_DIR to keep the specs it
    drafts for unregistered packages out of their folders."""
    path = entry.root / "config" / SPEC_FILE
    if os.environ.get("PRB_SPEC_DIR") and not path.exists():
        return Path(os.environ["PRB_SPEC_DIR"]) / f"{entry.folder}.json"
    return path


def scene_path(entry, config, home=False):
    """The task's robot scene (or its furnished home view, same physics)."""
    if home:
        return REPO_ROOT / "home_backgrounds" / f"{entry.folder}_home_initial.usda"
    return entry.root / "scenes" / f"{config.get('scene_name', entry.folder)}_g1.usda"


def _load_module(task):
    path = task.root / "benchmark_adapter.py"
    if not path.exists():
        path = task.root / "task_logic.py"
    spec = importlib.util.spec_from_file_location(f"_prb_native_{task.folder}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Task:
    """One registered task: personas, states, native and tagged evaluation."""

    def __init__(self, name):
        self.entry = resolve(name)
        self.root = self.entry.root
        self.native = _load_module(self.entry)
        self.config = self.native.CONFIG
        self.personas = self.native.PERSONAS
        self.spec = json.loads(spec_path(self.entry).read_text())
        self._preference_patterns = [re.compile(p) for p in self.spec["check_tags"]["preference"]]
        self._takes_contacts = "require_contacts" in inspect.signature(self.native.evaluate).parameters

    @property
    def key(self):
        return self.entry.key

    @property
    def instruction(self):
        return self.config["instruction"]

    def persona_ids(self):
        return sorted(self.personas)

    @cached_property
    def object_names(self):
        return list(self.config["objects"])

    def movable_objects(self):
        return [n for n, cfg in self.config["objects"].items() if cfg.get("movable", True)]

    @cached_property
    def fixture_names(self):
        """Articulated fixtures (doors, drawers, knobs, lids); their state is a joint value."""
        return list(self.config.get("fixtures", {}))

    @cached_property
    def fold_joints(self):
        """Hinged panels of garments and lids, per object; their state is `fold_angles_rad`."""
        return {n: list(cfg["fold_joints"]) for n, cfg in self.config["objects"].items() if cfg.get("fold_joints")}

    @cached_property
    def fixtures(self):
        from .fixtures import fixtures
        models = fixtures(self.key)
        for name, handle in self.spec.get("fixture_handles", {}).items():  # surfaces the spec names as handles
            models[name].declared_handle = handle
        return models

    def goal_fixtures(self, persona, tolerance=1e-3):
        """Fixtures whose reference goal joint value differs from the initial one."""
        initial, goal = self.initial_state(), self.reference_state(persona)
        return [n for n in self.fixture_names
                if abs(goal[n]["joint_position"] - initial[n]["joint_position"]) > tolerance]

    def initial_state(self):
        return evidence.initial_state(self.native)

    def reference_state(self, persona):
        """Evaluator-only example goal; never part of a policy observation."""
        if hasattr(self.native, "reference_state"):
            return evidence.reference_state(self.native, persona)
        state = self.initial_state()
        for name, target in self.native.read_config("reference_goals.json")[persona].items():
            if isinstance(target, dict):
                state[name].update(copy.deepcopy(target))
            else:
                state[name]["position"] = list(target)
        return state

    def goal_movers(self, persona, tolerance=0.01):
        """Objects whose reference goal differs from the initial pose."""
        initial, goal = self.initial_state(), self.reference_state(persona)
        return [n for n in self.object_names
                if math.dist(initial[n]["position"], goal[n]["position"]) > tolerance
                or _angle(initial[n]["orientation_wxyz"], goal[n]["orientation_wxyz"]) > 0.05]

    def yaw_options(self, persona, name, step_deg=15):
        """Yaw offsets (deg, about world Z) of `name`'s goal pose that still satisfy every check.

        Many goals constrain where and how upright an object ends up, not its
        heading; a controller can then set it down at whichever heading is easiest.
        """
        key = (persona, name, step_deg)
        cache = self.__dict__.setdefault("_yaw_options", {})
        if key not in cache:
            goal = self.reference_state(persona)
            q = goal[name]["orientation_wxyz"]
            allowed = []
            for offset in range(-180, 180, step_deg):
                half = math.radians(offset) / 2
                turn = [math.cos(half), 0.0, 0.0, math.sin(half)]
                state = copy.deepcopy(goal)
                state[name]["orientation_wxyz"] = _qmul(turn, q)
                if self.native_evaluate(state, persona).get("success"):
                    allowed.append(offset)
            cache[key] = allowed or [0]
        return list(cache[key])

    def placement_target(self, goal, name, fixture_values):
        """Where to set `name` down now: its goal, shifted with any drawer that still has to close."""
        target = copy.deepcopy(goal[name])
        for fixture_name, fixture in self.fixtures.items():
            if fixture.type != "prismatic" or fixture_name not in goal:
                continue
            final, now = goal[fixture_name]["joint_position"], fixture_values[fixture_name]
            if abs(final - now) > 1e-3 and fixture.contains(target["position"], final):
                target["position"] = [float(p + a * (now - final)) for p, a in zip(target["position"], fixture.axis)]
        return target

    def native_evaluate(self, state, persona, scope="geometry_only"):
        if self._takes_contacts:
            return self.native.evaluate(state, persona, require_contacts=scope == "runtime")
        return self.native.evaluate(state, persona)

    def tag(self, check_name):
        if check_name == "valid_state":
            return "validity"
        return "preference" if any(p.search(check_name) for p in self._preference_patterns) else "validity"

    def process_preferences(self, persona):
        return copy.deepcopy(self.spec.get("process", {}).get("personas", {}).get(persona, {}))


def _angle(q1, q2):
    n1 = math.sqrt(sum(v * v for v in q1)) or 1.0
    n2 = math.sqrt(sum(v * v for v in q2)) or 1.0
    dot = abs(sum(a * b for a, b in zip(q1, q2))) / (n1 * n2)
    return 2 * math.acos(min(1.0, dot))


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


def load_task(name):
    return Task(name)
