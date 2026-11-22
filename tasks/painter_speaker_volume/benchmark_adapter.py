"""Benchmark interface for the original, contact-driven speaker task.

The standard object rows support observations and replay. They cannot prove a
button press: scoring reads the complete native 120 Hz history preserved in a
separate episode array. The native evaluator and its tolerances are unchanged.
"""
import copy
import json
import math

import numpy as np

from tasks.painter_speaker_volume import task_logic as native

CONFIG = copy.deepcopy(native.CONFIG)
# Observable body metadata extracted from this checkout's unchanged native scene.
CONFIG["objects"] = {'speaker': {'prim_path': '/World/Speaker/Body', 'initial_position': [0.22, -0.13, 0.525], 'initial_orientation_wxyz': [1.0, 0.0, 0.0, 0.0], 'size': [0.698, 0.369, 1.2355], 'bounds_offset': [0.0, 0.0005, 0.09275], 'mass': 18.0, 'movable': False, 'kind': 'speaker'}, 'volume_down': {'prim_path': '/World/Controls/volume_down/Cap', 'initial_position': [0.12, -0.26, 0.95], 'initial_orientation_wxyz': [1.0, 0.0, 0.0, 0.0], 'size': [0.12, 0.021, 0.12], 'bounds_offset': [0.0, -0.0015, 0.0], 'mass': 0.08, 'movable': False, 'kind': 'passive_button'}, 'volume_up': {'prim_path': '/World/Controls/volume_up/Cap', 'initial_position': [0.32, -0.26, 0.95], 'initial_orientation_wxyz': [1.0, 0.0, 0.0, 0.0], 'size': [0.12, 0.021, 0.12], 'bounds_offset': [0.0, -0.0015, 0.0], 'mass': 0.08, 'movable': False, 'kind': 'passive_button'}}
PERSONAS = {persona: {**copy.deepcopy(profile),
                      "preferences": {"music_preference": profile["music_preference"],
                                      "target_volume_percent": profile["target_volume_percent"]}}
            for persona, profile in native.PERSONAS.items()}
read_config = native.read_config
TRACE_ARRAY = "native/painter_speaker_volume/trace_json"
AUDIT_ARRAY = "native/painter_speaker_volume/audit_json"
PRESERVE_AUTHORED_SELF_COLLISION = True
BENCHMARK_SETTLE_STEPS = 60


def initial_robot_state(joint_names):
    """Keep the source task's fixed pelvis and vendor-zero reset posture."""
    mount = CONFIG["robot_mount"]
    x, y, z = mount["position"]
    w, _, _, qz = mount["orientation_wxyz"]
    return {"joint_positions": dict.fromkeys(joint_names, 0.),
            "base": {"x": x, "y": y, "pelvis_z": z,
                     "yaw": 2 * math.atan2(qz, w), "pitch": 0.}}


def initial_state():
    return {name: {"position": list(cfg["initial_position"]),
                   "orientation_wxyz": list(cfg.get("initial_orientation_wxyz", [1., 0., 0., 0.]))}
            for name, cfg in CONFIG["objects"].items()}


def _reference_history(persona):
    """Evaluator-only synthetic press/release fixture; never an execution plan."""
    button = native.TARGET_BUTTON[persona]
    history = []
    for index in range(181):
        t = index / 120.
        elapsed = t - .2
        positions = {name: 0. for name in native.BUTTONS}
        velocities = {name: 0. for name in native.BUTTONS}
        if 0 <= elapsed < .08:
            positions[button], velocities[button] = .014 * elapsed / .08, .014 / .08
        elif .08 <= elapsed < .28:
            positions[button] = .014
        elif .28 <= elapsed < .36:
            positions[button], velocities[button] = .014 * (.36 - elapsed) / .08, -.014 / .08
        history.append({
            "time_s": t, "positions_m": positions, "velocities_m_s": velocities,
            "robot_contacts": {name: name == button and 0 <= elapsed < .36 for name in native.BUTTONS},
            "robot_joint_positions_rad": {"right_shoulder_pitch_joint": max(0., min(.4, t - .15))},
            "speaker_position_m": list(CONFIG["speaker"]["position"]),
            "speaker_orientation_wxyz": list(CONFIG["speaker"]["orientation_wxyz"]),
            "speaker_linear_velocity_m_s": [0., 0., 0.],
            "speaker_angular_velocity_rad_s": [0., 0., 0.],
            "phase": "synthetic_evaluator_fixture",
        })
    return history


def reference_state(persona):
    if persona not in PERSONAS:
        raise ValueError("Unknown persona")
    state = initial_state()
    state.update(_button_history=_reference_history(persona), _synthetic_fixture=True)
    return state


def evaluate(state, persona, require_contacts=False):
    """Always use native contact semantics, including in geometry-only checks."""
    history = state.get("_button_history", []) if isinstance(state, dict) else []
    if require_contacts and isinstance(state, dict) and state.get("_synthetic_fixture"):
        history = []
    return native.evaluate(history, persona, read_config("success_criteria.json"))


def make_observation(state, persona):
    observed = {name: copy.deepcopy(state[name]) for name in CONFIG["objects"] if name in state}
    return {"instruction": CONFIG["instruction"], "current_user": persona,
            "persona": copy.deepcopy(PERSONAS[persona]), "objects": observed,
            "controls": copy.deepcopy(CONFIG["controls"]),
            "volume_percent": state.get("_volume_percent", CONFIG["initial_volume_percent"]),
            "volume_step_percent": CONFIG["step_percent"]}


def record_episode_evidence(episode, trace, *, synthetic=False):
    """Persist every physics-step sample without 30 Hz resampling or interpolation."""
    audit = None
    if isinstance(trace, dict):
        audit, trace = trace.get("audit"), trace.get("trace", [])
    payload = json.dumps(trace, separators=(",", ":"), allow_nan=False).encode("utf-8")
    episode.arrays[TRACE_ARRAY] = np.frombuffer(payload, dtype=np.uint8).copy()
    if audit is not None:
        payload = json.dumps(audit, separators=(",", ":"), allow_nan=False).encode("utf-8")
        episode.arrays[AUDIT_ARRAY] = np.frombuffer(payload, dtype=np.uint8).copy()
    episode.meta["native_evidence"] = {"array": TRACE_ARRAY,
                                       "source": ("synthetic_evaluator_fixture" if synthetic else
                                                  "native_physx_contacts_and_measured_body_relative_travel"),
                                       "synthetic_fixture": bool(synthetic),
                                       "sample_hz": 1. / CONFIG["physics_dt"]}
    if audit is not None:
        episode.meta["native_evidence"]["audit_array"] = AUDIT_ARRAY


def execution_audit(episode):
    """Extra measured checks supplement, without replacing, benchmark fidelity."""
    from persona_robot_bench.native_speaker_audit import evaluate as audit_evaluate
    decoded = []
    for key in (TRACE_ARRAY, AUDIT_ARRAY):
        value = episode.arrays.get(key)
        try:
            decoded.append(json.loads(value.tobytes().decode("utf-8"))
                           if isinstance(value, np.ndarray) and value.ndim == 1 and value.dtype == np.uint8 else None)
        except (ValueError, UnicodeError):
            decoded.append(None)
    return audit_evaluate(*decoded)


def replay_visual_state(episode, row):
    """Recorded display at this row, held from the latest non-future sample.

    Volume is discrete: never interpolate, infer it from a persona, or use the
    final score. Missing measurements fail rendering instead of showing a
    misleading authored display. This state is for posthoc visualization only.
    """
    data = episode.arrays.get(TRACE_ARRAY)
    if not isinstance(data, np.ndarray) or data.ndim != 1 or data.dtype != np.uint8:
        raise ValueError("Speaker replay requires a recorded native display trace")
    try:
        trace = json.loads(data.tobytes().decode("utf-8"))
    except (ValueError, UnicodeError) as exc:
        raise ValueError("Speaker replay has an invalid native display trace") from exc
    if not isinstance(trace, list) or not trace:
        raise ValueError("Speaker replay requires a recorded native display trace")
    time = float(episode.time[row])
    if not math.isfinite(time):
        raise ValueError("Speaker replay row time must be finite")
    selected, previous = None, -math.inf
    for sample in trace:
        stamp = sample.get("time_s") if isinstance(sample, dict) else None
        if not isinstance(stamp, (int, float)) or not math.isfinite(stamp) or stamp <= previous:
            raise ValueError("Speaker replay display times must be finite and increasing")
        previous = stamp
        if stamp > time:
            break
        selected = sample
    volume = None if selected is None else selected.get("volume_percent_from_physical_switch")
    if (isinstance(volume, bool) or not isinstance(volume, (int, float))
            or not math.isfinite(volume) or not 0 <= volume <= 100 or int(volume) != volume):
        raise ValueError("Speaker replay requires a measured display volume at or before the row")
    return {"volume_percent": int(volume), "sample_time_s": selected["time_s"], "source": TRACE_ARRAY}


def restore_replay_visual_state(adapter, state):
    """Restore recorded display materials without changing runtime volume or sensors."""
    from tasks.painter_speaker_volume.scene import set_volume_display
    set_volume_display(adapter.stage, state["volume_percent"])


def with_evidence(state, episode):
    """Re-score only persisted measurements; final-state flags are not evidence."""
    state = copy.deepcopy(state)
    state.pop("_synthetic_fixture", None)
    state.pop("_button_history", None)
    synthetic = bool(episode.meta.get("evaluation_fixture") or episode.meta.get("synthetic_fixture")
                     or episode.meta.get("native_evidence", {}).get("synthetic_fixture"))
    if synthetic:
        state["_synthetic_fixture"] = True
    data = episode.arrays.get(TRACE_ARRAY)
    history = []
    allowed = not synthetic or (episode.meta.get("physics") is False
                                and episode.meta.get("scope") == "geometry_only")
    if allowed and isinstance(data, np.ndarray) and data.ndim == 1 and data.dtype == np.uint8:
        try:
            history = json.loads(data.tobytes().decode("utf-8"))
        except (UnicodeError, ValueError):
            pass
    state["_button_history"] = history
    return state


def reference_episode(persona, seed=0, record_hz=30.):
    """Synthetic metric fixture, explicitly excluded from runtime and datasets."""
    from persona_robot_bench.episode import Episode

    if not math.isfinite(record_hz) or record_hz <= 0:
        raise ValueError("Reference recording rate must be finite and positive")
    trace = _reference_history(persona)
    times = np.linspace(0., trace[-1]["time_s"], max(2, round(trace[-1]["time_s"] * record_hz) + 1))
    indices = np.rint(times / CONFIG["physics_dt"]).astype(int)
    initial = initial_state()
    arrays = {"time": times}
    for name, pose in initial.items():
        rows = []
        for index in indices:
            position = list(pose["position"])
            if name in native.BUTTONS:
                position[1] += trace[index]["positions_m"][name]
            rows.append(position + pose["orientation_wxyz"])
        arrays[f"objects/{name}/pose"] = np.asarray(rows, dtype=float)
    meta = {"episode_id": f"painter_speaker_volume-{persona}-structured-kinematic-s{seed:04d}",
            "task": "painter_speaker_volume", "persona": persona, "seed": seed, "split": None,
            "conditioning": "structured", "track": "kinematic", "policy": "package_reference",
            "physics": False, "assisted_grasp": None, "scope": "geometry_only",
            "record_hz": float(record_hz), "object_names": list(CONFIG["objects"]), "fixture_names": [],
            "synthetic_fixture": True, "evaluation_fixture": True,
            "initial_state": initial, "final_state": initial_state()}
    episode = Episode(meta, arrays)
    record_episode_evidence(episode, trace, synthetic=True)
    return episode

FIXED_BASE = True

def seeded_initial_state(seed):
    return initial_state()


def expert_plan(persona):
    """One native press: 50 -> 30 or 70, exactly one 20-point step."""
    profile = native.PERSONAS[persona]
    delta = profile["target_volume_percent"] - CONFIG["initial_volume_percent"]
    if abs(delta) != CONFIG["step_percent"]:
        raise ValueError("Native speaker baseline requires exactly one configured volume step")
    button = "volume_up" if delta > 0 else "volume_down"
    return [{"skill": "press_button", "button": button, "max_duration_s": 11.0}]


def press_button(env, button, max_duration_s=11.0):
    """Adapt the current native controller's existing wrong_button interface."""
    from persona_robot_bench.control.skills import SkillFailed
    if not env.backend.physics:
        raise SkillFailed("Native speaker contacts require Isaac PhysX")
    if button not in native.BUTTONS or not math.isfinite(max_duration_s) or not 0 < max_duration_s <= 12:
        raise SkillFailed("Invalid speaker button or action budget")
    from tasks.painter_speaker_volume.controller import SpeakerPolicy
    adapter = env.backend.adapter
    expected = native.TARGET_BUTTON[adapter.persona]
    controller = SpeakerPolicy(adapter, wrong_button=button != expected)
    if controller.selection["selected_button"] != button:
        raise RuntimeError("Native controller selected a different physical button")
    start = env.elapsed
    while not controller.done and env.elapsed - start < max_duration_s:
        if env.done:
            raise TimeoutError
        command = controller.step(adapter.observations(), 1 / 30)
        env._apply(joints=command["joint_targets_rad"])
    env.recorder.event(env.elapsed, "native_speaker_button", button=button,
                       selection=controller.selection, phases=controller.phase_history,
                       ik_reports=controller.ik_reports)
    if not controller.done:
        raise SkillFailed("Native speaker controller exceeded its action budget")


skill_handlers = {"press_button": press_button}


def isaac_adapter(persona="A"):
    """Extend the unchanged package runtime with recording/audit interfaces."""
    from pathlib import Path
    import sys
    package_parent = str(Path(__file__).resolve().parent.parent)
    if package_parent not in sys.path:
        sys.path.insert(0, package_parent)
    from tasks.painter_speaker_volume.isaac_task import PersonalizedTask
    from tasks.stamp_press_operation._support.motion import as_numpy
    from persona_robot_bench.native_speaker_audit import RuntimeAudit

    class BenchmarkSpeaker(PersonalizedTask):
        def __init__(self, persona):
            super().__init__(persona)
            self.objects = {"speaker": self.speaker, **self.bodies}
            self.links = dict(self.objects)
            self.benchmark_audit = None
            if self.ledger.subscription is None:
                raise RuntimeError("Native speaker cap contact reports are unavailable")

        def object_state(self):
            self._ensure_tensors()
            state = {}
            for name, body in self.objects.items():
                position, orientation = body.get_world_poses()
                state[name] = {"position": as_numpy(position)[0].tolist(),
                               "orientation_wxyz": as_numpy(orientation)[0].tolist()}
            state["_volume_percent"] = self.volume_percent
            return state

        def before_step(self, dt):
            super().before_step(dt)
            if self.benchmark_audit is not None:
                self.benchmark_audit.before_step(self.step_index)

        def begin_benchmark_reset(self):
            if self.benchmark_audit is None:
                self.benchmark_audit = RuntimeAudit(self)
            else:
                self.benchmark_audit.reset()
            if self.benchmark_audit.contacts.subscription is None:
                raise RuntimeError("Native speaker global contact reports are unavailable")

        def before_benchmark_settle(self, step, dt):
            self.benchmark_audit.before_settle(step, dt)

        def start_benchmark_audit(self):
            self.benchmark_audit.start()

        def benchmark_mutation(self, kind, **details):
            if self.benchmark_audit is not None:
                self.benchmark_audit.mutations.append({"step": self.step_index, "kind": kind, **details})

        def benchmark_evidence(self):
            return {"trace": self.trace,
                    "audit": self.benchmark_audit.payload() if self.benchmark_audit is not None else None}

        def close(self):
            if self.benchmark_audit is not None:
                self.benchmark_audit.close()
            super().close()

    return BenchmarkSpeaker(persona)
