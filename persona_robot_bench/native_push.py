"""Benchmark interface for the contributed fixed-base push tasks (109-111).

`guided_tile_assistance`, `stamp_press_operation` and `portrait_shutter_timing` share one
package runtime (`<package>/_support`): passive slider or spring caps, native PhysX robot
contacts, a 120 Hz state trace and `task_logic.evaluate(trace, persona)`. As for the speaker
task (87), the standard object rows support observations and replay, but they cannot prove a
press: scoring reads the complete native trace preserved in a separate episode array. The
native evaluators, their tolerances and the packages' push controller are unchanged.

Each package's `benchmark_adapter.py` is `globals().update(adapter_namespace(<folder>))`.
"""
import copy
import importlib
import json
import math

import numpy as np

TILES, STAMP, SHUTTER = "guided_tile_assistance", "stamp_press_operation", "portrait_shutter_timing"
# The package controller calibrates one stroke profile per user; the skill names them by style.
STAMP_STYLES = {"light_brief": "A", "firm_sustained": "B"}
HISTORY = "_native_history"


def adapter_namespace(folder):
    if folder not in (TILES, STAMP, SHUTTER):
        raise ValueError(f"{folder} is not a contributed push task")
    native = importlib.import_module(f"tasks.{folder}.task_logic")
    criteria = native.read_config("success_criteria.json")
    fixtures = {f["name"]: f for f in native.FIXTURES}
    dt = float(native.CONFIG["physics_dt"])
    trace_array, audit_array = f"native/{folder}/trace_json", f"native/{folder}/audit_json"

    def cap_size(f):
        return list(f["cap_size"]) if "cap_size" in f else [f["cap_width"], f["cap_depth"], f["cap_width"]]

    config = {**native.CONFIG, "objects": {
        name: {"prim_path": f["body_path"], "initial_position": list(f["position"]),
               "initial_orientation_wxyz": [1.0, 0.0, 0.0, 0.0], "size": cap_size(f), "mass": f["mass"],
               "movable": False, "kind": f"passive_{f['kind']}",
               "note": "Passive cap on its authored joint, moved only by native robot contact; never an "
                       "assisted fixture."}
        for name, f in fixtures.items()}}

    def travel_position(name, travel):
        """Cap position for a travel along its guide (positive is the scored direction)."""
        f = fixtures[name]
        position = list(f["position"])
        position["XYZ".index(f["axis"])] += f.get("direction", 1) * travel
        return position

    def readiness_cue(seed):
        """The subject's readiness time for a seed, drawn as the package runtime draws it."""
        return float(np.random.default_rng(int(seed)).uniform(*native.CONFIG["readiness_delay_range_s"]))

    def initial_robot_state(joint_names):
        """Keep the source task's fixed pelvis and vendor-zero reset posture."""
        mount = config["robot_mount"]
        x, y, z = mount["position"]
        w, _, _, qz = mount["orientation_wxyz"]
        return {"joint_positions": dict.fromkeys(joint_names, 0.),
                "base": {"x": x, "y": y, "pelvis_z": z, "yaw": 2 * math.atan2(qz, w), "pitch": 0.}}

    def seeded_initial_state(seed):
        """One fixed layout; the shutter task's seed only sets when the subject signals readiness."""
        state = {name: {"position": list(cfg["initial_position"]),
                        "orientation_wxyz": list(cfg["initial_orientation_wxyz"])}
                 for name, cfg in config["objects"].items()}
        if folder == SHUTTER:
            state["_readiness_cue_s"] = readiness_cue(seed)
        return state

    def initial_state():
        return seeded_initial_state(0)

    def _history(duration, sample):
        """Evaluator-only 120 Hz fixture: sample(t) -> (positions, contacts, readiness)."""
        rows, previous = [], None
        for index in range(int(round(duration / dt)) + 1):
            t = index * dt
            positions, contacts, ready = sample(t)
            rows.append({"time_s": t, "positions_m": positions,
                         "velocities_m_s": {n: 0. if previous is None else (v - previous[n]) / dt
                                            for n, v in positions.items()},
                         "robot_contacts": contacts, "readiness": ready, "phase": "synthetic_evaluator_fixture"})
            previous = positions
        return rows

    def _stroke(t, start, rise, hold, fall, depth):
        """Press-and-release travel, and whether the hand touches the cap."""
        s = t - start
        if s < 0 or s >= rise + hold + fall:
            return 0., False
        if s < rise:
            return depth * s / rise, True
        if s < rise + hold:
            return depth, True
        return depth * (rise + hold + fall - s) / fall, True

    def _reference_history(persona):
        prefs = native.PERSONAS[persona]["preferences"]
        if folder == TILES:
            target = criteria["evaluation"]["target_m"]
            starts = {name: 0.2 + 1.0 * i for i, name in enumerate(prefs["move_tiles"])}

            def sample(t):
                positions = {n: target * min(1., max(0., (t - starts[n]) / .5)) if n in starts else 0.
                             for n in fixtures}
                contacts = {n: n in starts and starts[n] <= t < starts[n] + .6 for n in fixtures}
                return positions, contacts, False
            return _history(max(starts.values()) + 1.6, sample)
        if folder == STAMP:
            light = prefs["press_style"] == "light_brief"
            depth, rise, hold, fall = (.0275, .15, .40, .15) if light else (.055, .25, 1.30, .25)

            def sample(t):
                travel, touching = _stroke(t, .2, rise, hold, fall, depth)
                return {"press": travel}, {"press": touching}, False
            return _history(.2 + rise + hold + fall + 1.0, sample)
        ready_at, press_at = (7.0, .5) if not prefs["requires_readiness"] else (1.0, 1.5)

        def sample(t):
            travel, touching = _stroke(t, press_at, .08, .15, .08, .015)
            return {"shutter": travel}, {"shutter": touching}, t >= ready_at
        return _history(max(ready_at, press_at + .31) + 1.0, sample)

    def reference_state(persona):
        """The user's final cap poses plus a synthetic history; never an execution plan."""
        if persona not in native.PERSONAS:
            raise ValueError("Unknown persona")
        state = initial_state()
        history = _reference_history(persona)
        for name, travel in history[-1]["positions_m"].items():
            state[name]["position"] = travel_position(name, travel)
        state.update({HISTORY: history, "_synthetic_fixture": True})
        return state

    def evaluate(state, persona, require_contacts=False):
        """Always use native contact semantics, including in geometry-only checks."""
        history = state.get(HISTORY, []) if isinstance(state, dict) else []
        if require_contacts and isinstance(state, dict) and state.get("_synthetic_fixture"):
            history = []
        return native.evaluate(history, persona, criteria)

    def make_observation(state, persona):
        observation = {"instruction": config["instruction"], "current_user": persona,
                       "persona": copy.deepcopy(native.PERSONAS[persona]),
                       "objects": {n: copy.deepcopy(state[n]) for n in config["objects"] if n in state},
                       "controls": copy.deepcopy(config["controls"]),
                       "fixture_travel_m": dict(state.get("_travel_m") or dict.fromkeys(fixtures, 0.)),
                       "observation_source": "Measured cap travel along its guide and native PhysX robot contacts"}
        if folder == SHUTTER:
            observation["readiness"] = bool(state.get("_readiness", False))
        return observation

    def expert_plan(persona):
        """The privileged scripted expert's one native push, chosen from the user's preferences."""
        prefs = native.PERSONAS[persona]["preferences"]
        if folder == TILES:
            return [{"skill": "push_tiles", "tiles": list(prefs["move_tiles"])}]
        if folder == STAMP:
            return [{"skill": "press_stamp", "style": prefs["press_style"]}]
        return [{"skill": "press_shutter", "wait_for_readiness": bool(prefs["requires_readiness"])}]

    def record_episode_evidence(episode, trace, *, synthetic=False):
        """Persist every physics-step sample without 30 Hz resampling or interpolation."""
        audit = None
        if isinstance(trace, dict):
            audit, trace = trace.get("audit"), trace.get("trace", [])
        payload = json.dumps(trace, separators=(",", ":"), allow_nan=False).encode("utf-8")
        episode.arrays[trace_array] = np.frombuffer(payload, dtype=np.uint8).copy()
        if audit is not None:
            payload = json.dumps(audit, separators=(",", ":"), allow_nan=False).encode("utf-8")
            episode.arrays[audit_array] = np.frombuffer(payload, dtype=np.uint8).copy()
        episode.meta["native_evidence"] = {"array": trace_array,
                                           "source": ("synthetic_evaluator_fixture" if synthetic else
                                                      "native_physx_contacts_and_measured_cap_travel"),
                                           "synthetic_fixture": bool(synthetic), "sample_hz": 1. / dt}
        if audit is not None:
            episode.meta["native_evidence"]["audit_array"] = audit_array

    def _decoded(episode, key):
        value = episode.arrays.get(key)
        if not isinstance(value, np.ndarray) or value.ndim != 1 or value.dtype != np.uint8:
            return None
        try:
            return json.loads(value.tobytes().decode("utf-8"))
        except (ValueError, UnicodeError):
            return None

    def with_evidence(state, episode):
        """Re-score only persisted measurements; final-state flags are not evidence."""
        state = copy.deepcopy(state)
        state.pop("_synthetic_fixture", None)
        state.pop(HISTORY, None)
        synthetic = bool(episode.meta.get("evaluation_fixture") or episode.meta.get("synthetic_fixture")
                         or episode.meta.get("native_evidence", {}).get("synthetic_fixture"))
        if synthetic:
            state["_synthetic_fixture"] = True
        allowed = not synthetic or (episode.meta.get("physics") is False
                                    and episode.meta.get("scope") == "geometry_only")
        history = _decoded(episode, trace_array) if allowed else None
        state[HISTORY] = history if isinstance(history, list) else []
        return state

    def execution_audit(episode):
        """Measured checks that supplement, without replacing, benchmark fidelity: the native trace is
        dense from the reset to the end, and nothing but the robot's drives changed the scene."""
        trace, audit = _decoded(episode, trace_array), _decoded(episode, audit_array)
        times = [s.get("time_s") for s in trace] if isinstance(trace, list) else []
        dense = (len(times) > 1 and all(isinstance(t, (int, float)) and math.isfinite(t) for t in times)
                 and times[0] == 0 and all(b - a > 0 for a, b in zip(times, times[1:])))
        gap = max((b - a for a, b in zip(times, times[1:])), default=math.inf) if dense else math.inf
        mutations = audit.get("mutations") if isinstance(audit, dict) else None
        end = float(episode.time[-1]) if len(episode.time) else math.inf
        checks = {"dense_native_trace": dense and gap <= 1.5 * dt,
                  "native_trace_covers_episode": dense and times[-1] >= end - 1.5 * dt,
                  "no_assisted_state_writes": mutations == []}
        return {"checks": checks, "metrics": {"samples": len(times), "max_gap_s": gap if dense else None,
                                              "mutations": mutations,
                                              "readiness_cue_s": audit.get("readiness_cue_s")
                                              if isinstance(audit, dict) else None}}

    def reference_episode(persona, seed=0, record_hz=30.):
        """Synthetic metric fixture, explicitly excluded from runtime and datasets."""
        from persona_robot_bench.episode import Episode

        if not math.isfinite(record_hz) or record_hz <= 0:
            raise ValueError("Reference recording rate must be finite and positive")
        trace = _reference_history(persona)
        times = np.linspace(0., trace[-1]["time_s"], max(2, round(trace[-1]["time_s"] * record_hz) + 1))
        indices = np.rint(times / dt).astype(int)
        initial = seeded_initial_state(seed)
        arrays = {"time": times}
        for name in config["objects"]:
            arrays[f"objects/{name}/pose"] = np.asarray(
                [travel_position(name, trace[i]["positions_m"][name]) + initial[name]["orientation_wxyz"]
                 for i in indices], dtype=float)
        final = copy.deepcopy(initial)
        for name in config["objects"]:
            final[name]["position"] = travel_position(name, trace[-1]["positions_m"][name])
        meta = {"episode_id": f"{folder}-{persona}-structured-kinematic-s{seed:04d}",
                "task": folder, "persona": persona, "seed": seed, "split": None,
                "conditioning": "structured", "track": "kinematic", "policy": "package_reference",
                "physics": False, "assisted_grasp": None, "scope": "geometry_only",
                "record_hz": float(record_hz), "object_names": list(config["objects"]), "fixture_names": [],
                "synthetic_fixture": True, "evaluation_fixture": True,
                "initial_state": initial, "final_state": final}
        episode = Episode(meta, arrays)
        record_episode_evidence(episode, trace, synthetic=True)
        return episode

    def isaac_adapter(persona="A"):
        """The package's own Isaac runtime adapter, with the benchmark backend's hooks added."""
        from pathlib import Path
        runner = importlib.import_module(f"tasks.{folder}._support.runner_adapter")
        motion = importlib.import_module(f"tasks.{folder}._support.motion")

        class BenchmarkPushTask(runner.TrajectoryTask):
            def __init__(self, persona):
                super().__init__(Path(native.ROOT), persona)
                self.objects = dict(self.bodies)  # recorded for replay; never written during an episode
                self.mutations, self._audit_active = [], False

            def configure_episode(self, state):
                if folder == SHUTTER:
                    self.cue_time = state.get("_readiness_cue_s")

            def record_step(self, dt, phase="policy", targets=None):
                super().record_step(dt)
                if dt and targets:
                    self.trace[-1]["joint_targets_rad"] = dict(targets)

            def object_state(self):
                self._ensure_tensors()
                state = {}
                for name, body in self.bodies.items():
                    p, q = body.get_world_poses()
                    state[name] = {"position": motion.as_numpy(p)[0].tolist(),
                                   "orientation_wxyz": motion.as_numpy(q)[0].tolist()}
                state["_travel_m"] = dict(self.trace[-1]["positions_m"]) if self.trace else dict.fromkeys(self.bodies, 0.)
                state["_readiness"] = bool(self.readiness)
                return state

            def begin_benchmark_reset(self):
                self.mutations, self._audit_active = [], False
                self.ledger.events.clear()
                self.ledger.summary.clear()

            def start_benchmark_audit(self):
                self._audit_active = True

            def benchmark_mutation(self, kind, **details):
                if self._audit_active:
                    self.mutations.append({"step": self.step_index, "kind": kind, **details})

            def benchmark_evidence(self):
                return {"trace": self.trace,
                        "audit": {"mutations": list(self.mutations), "readiness_cue_s": self.cue_time,
                                  "contacts": self.ledger.report()}}

        return BenchmarkPushTask(persona)

    return {"CONFIG": config, "PERSONAS": native.PERSONAS, "read_config": native.read_config,
            "TRACE_ARRAY": trace_array, "AUDIT_ARRAY": audit_array,
            "PRESERVE_AUTHORED_SELF_COLLISION": True, "BENCHMARK_SETTLE_STEPS": 60, "FIXED_BASE": True,
            "initial_robot_state": initial_robot_state, "initial_state": initial_state,
            "seeded_initial_state": seeded_initial_state, "reference_state": reference_state,
            "evaluate": evaluate, "make_observation": make_observation, "expert_plan": expert_plan,
            "record_episode_evidence": record_episode_evidence, "with_evidence": with_evidence,
            "execution_audit": execution_audit, "reference_episode": reference_episode,
            "isaac_adapter": isaac_adapter}
