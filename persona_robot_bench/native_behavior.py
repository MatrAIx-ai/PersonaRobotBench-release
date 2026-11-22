"""Benchmark interface for the contributed behaviour tasks (task 32 `greeting` first).

A behaviour package (`scripts/behavior_task_logic.py`) scores a measured history, not final poses:
`_evidence` holds the simulator's per-physics-step samples (object poses, named joint positions, the
pelvis position) and typed events. The package's own Isaac runtime (`scripts/behavior_task_isaac.py`)
records that history; this adapter runs it inside the benchmark (the same hooks as the push tasks of
`native_push.py`), persists the history in a separate episode array, re-attaches it for scoring and
offers the task's one native skill to the scripted expert and the external planner.

Each package's `benchmark_adapter.py` is `globals().update(adapter_namespace(<folder>))`.
"""
import copy
import importlib
import json
import math
import re

import numpy as np

SUPPORTED = ("greeting",)
EVIDENCE = "_evidence"
NATIVE_SKILL = {"greeting": "greet"}


def adapter_namespace(folder):
    if folder not in SUPPORTED:
        raise ValueError(f"{folder} is not a contributed behaviour task with a benchmark adapter")
    native = importlib.import_module(f"tasks.{folder}.task_logic")
    config = native.CONFIG
    synthetic = native.read_config("synthetic_evidence.json")["states"]
    dt = float(config["physics_dt"])
    evidence_array, audit_array = f"native/{folder}/evidence_json", f"native/{folder}/audit_json"

    def _home_joints(joint_names):
        """The package's reset posture (`robot.json` patterns), zero where none applies."""
        patterns = native.read_config("robot.json").get("home_joint_positions_rad", {})
        joints = {}
        for name in joint_names:
            value = 0.0
            for pattern, target in patterns.items():
                if re.fullmatch(pattern, name):
                    value = float(target)
            joints[name] = value
        return joints

    def initial_robot_state(joint_names):
        """Fixed pelvis at the package's mount; the package's reset posture."""
        mount = config["robot_mount"]
        x, y, z = mount["position"]
        w, _, _, qz = mount["orientation_wxyz"]
        return {"joint_positions": _home_joints(joint_names),
                "base": {"x": x, "y": y, "pelvis_z": z, "yaw": 2 * math.atan2(qz, w), "pitch": 0.}}

    def seeded_initial_state(seed):
        """One fixed layout: the participants stand where the package puts them."""
        return copy.deepcopy(native.initial_state())

    def initial_state():
        return seeded_initial_state(0)

    def reference_state(persona):
        """The package's goal poses plus its synthetic evidence fixture; an evaluator-only example."""
        if persona not in native.PERSONAS:
            raise ValueError("Unknown persona")
        state = copy.deepcopy(native.reference_state(persona))
        state[EVIDENCE] = copy.deepcopy(synthetic[persona][EVIDENCE])
        state["_synthetic_fixture"] = True
        return state

    def evaluate(state, persona, require_contacts=False):
        """The package's evaluator on the measured (or, for a reference goal, synthetic) history."""
        return native.evaluate(state, persona, require_contacts=require_contacts)

    def make_observation(state, persona):
        observation = native.make_observation(state, persona)
        observation["native_skill"] = NATIVE_SKILL[folder]
        return observation

    def expert_plan(persona):
        """The privileged scripted expert's one native gesture, chosen from the user's preference."""
        return [{"skill": NATIVE_SKILL[folder], "style": native.PERSONAS[persona]["preferences"]["style"]}]

    def _payload(samples, events, synthetic_fixture):
        return {"schema_version": 1, "origin": "synthetic_fixture" if synthetic_fixture else "simulator",
                "events": list(events), "samples": list(samples)}

    def record_episode_evidence(episode, trace, *, synthetic=False):
        """Persist every physics-step sample and event in the package's evidence envelope."""
        audit = None
        if isinstance(trace, dict):
            samples, events, audit = trace.get("samples", []), trace.get("events", []), trace.get("audit")
        else:
            samples, events = list(trace or []), []
        payload = json.dumps(_payload(samples, events, synthetic), separators=(",", ":"), allow_nan=False)
        episode.arrays[evidence_array] = np.frombuffer(payload.encode("utf-8"), dtype=np.uint8).copy()
        if audit is not None:
            payload = json.dumps(audit, separators=(",", ":"), allow_nan=False)
            episode.arrays[audit_array] = np.frombuffer(payload.encode("utf-8"), dtype=np.uint8).copy()
        episode.meta["native_evidence"] = {"array": evidence_array,
                                           "source": ("synthetic_evaluator_fixture" if synthetic else
                                                      "measured_joint_positions_and_object_poses"),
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
        """Re-score only the persisted history; the policy's own claims are not evidence."""
        state = copy.deepcopy(state)
        state.pop("_synthetic_fixture", None)
        state.pop(EVIDENCE, None)
        synthetic_fixture = bool(episode.meta.get("evaluation_fixture") or episode.meta.get("synthetic_fixture")
                                 or episode.meta.get("native_evidence", {}).get("synthetic_fixture"))
        if synthetic_fixture:
            state["_synthetic_fixture"] = True
        allowed = not synthetic_fixture or (episode.meta.get("physics") is False
                                            and episode.meta.get("scope") == "geometry_only")
        decoded = _decoded(episode, evidence_array) if allowed else None
        if isinstance(decoded, dict):
            state[EVIDENCE] = decoded
        return state

    def execution_audit(episode):
        """The history is dense from the reset to the end, and nothing but the robot's drives changed the scene."""
        decoded, audit = _decoded(episode, evidence_array), _decoded(episode, audit_array)
        samples = decoded.get("samples", []) if isinstance(decoded, dict) else []
        times = [s.get("time") for s in samples]
        dense = (len(times) > 1 and all(isinstance(t, (int, float)) and math.isfinite(t) for t in times)
                 and times[0] == 0 and all(b - a > 0 for a, b in zip(times, times[1:])))
        gap = max((b - a for a, b in zip(times, times[1:])), default=math.inf) if dense else math.inf
        mutations = audit.get("mutations") if isinstance(audit, dict) else None
        end = float(episode.time[-1]) if len(episode.time) else math.inf
        checks = {"dense_native_trace": dense and gap <= 1.5 * dt,
                  "native_trace_covers_episode": dense and times[-1] >= end - 1.5 * dt,
                  "no_assisted_state_writes": mutations == []}
        return {"checks": checks, "metrics": {"samples": len(times), "max_gap_s": gap if dense else None,
                                              "mutations": mutations}}

    def reference_episode(persona, seed=0, record_hz=30.):
        """Synthetic metric fixture from the package's evidence file; excluded from runtime and datasets."""
        from persona_robot_bench.episode import Episode

        if not math.isfinite(record_hz) or record_hz <= 0:
            raise ValueError("Reference recording rate must be finite and positive")
        fixture = synthetic[persona][EVIDENCE]
        samples = fixture["samples"]
        times = np.asarray([s["time"] for s in samples], dtype=float)
        initial = seeded_initial_state(seed)
        arrays = {"time": times}
        for name in config["objects"]:
            arrays[f"objects/{name}/pose"] = np.asarray(
                [list(s["objects"][name]["position"]) + list(s["objects"][name]["orientation_wxyz"]) for s in samples],
                dtype=float)
        final = copy.deepcopy(initial)
        for name in config["objects"]:
            final[name] = {"position": list(samples[-1]["objects"][name]["position"]),
                           "orientation_wxyz": list(samples[-1]["objects"][name]["orientation_wxyz"])}
        meta = {"episode_id": f"{folder}-{persona}-structured-kinematic-s{seed:04d}",
                "task": folder, "persona": persona, "seed": seed, "split": None,
                "conditioning": "structured", "track": "kinematic", "policy": "package_reference",
                "physics": False, "assisted_grasp": None, "scope": "geometry_only",
                "record_hz": float(record_hz), "object_names": list(config["objects"]), "fixture_names": [],
                "synthetic_fixture": True, "evaluation_fixture": True,
                "initial_state": initial, "final_state": final}
        episode = Episode(meta, arrays)
        record_episode_evidence(episode, {"samples": samples, "events": fixture["events"]}, synthetic=True)
        return episode

    def isaac_adapter(persona="A"):
        """The package's own Isaac runtime, with the benchmark backend's hooks added."""
        module = importlib.import_module(f"tasks.{folder}.isaac_task")
        from scripts.task_kit_isaac import PersonalizedTask as Base

        class BenchmarkBehaviorTask(module.PersonalizedTask):
            def __init__(self, persona):
                super().__init__(persona)
                self.mutations, self._audit_active = [], False

            def object_state(self):
                # The light state for observations and recording; the history goes through benchmark_evidence.
                return Base.object_state(self)

            def record_step(self, dt, phase="policy", targets=None):
                super().record_step(dt)

            def begin_benchmark_reset(self):
                self.mutations, self._audit_active = [], False

            def start_benchmark_audit(self):
                self._audit_active = True

            def benchmark_mutation(self, kind, **details):
                if self._audit_active:
                    self.mutations.append({"step": len(self.samples), "kind": kind, **details})

            def benchmark_evidence(self):
                return {"samples": self.samples, "events": self.events, "audit": {"mutations": list(self.mutations)}}

        return BenchmarkBehaviorTask(persona)

    return {"CONFIG": config, "PERSONAS": native.PERSONAS, "read_config": native.read_config,
            "EVIDENCE_ARRAY": evidence_array, "AUDIT_ARRAY": audit_array, "NATIVE_SKILL": NATIVE_SKILL[folder],
            "FIXED_BASE": True, "BENCHMARK_SETTLE_STEPS": 30,
            "initial_robot_state": initial_robot_state, "initial_state": initial_state,
            "seeded_initial_state": seeded_initial_state, "reference_state": reference_state,
            "evaluate": evaluate, "make_observation": make_observation, "expert_plan": expert_plan,
            "record_episode_evidence": record_episode_evidence, "with_evidence": with_evidence,
            "execution_audit": execution_audit, "reference_episode": reference_episode,
            "isaac_adapter": isaac_adapter}
