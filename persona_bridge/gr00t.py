"""A small, explicit bridge to the nested GR00T policy API (batch size one).

No GR00T, torch, simulator, model download, FK, or whole-body controller is
loaded here. NumPy is the only nonstandard dependency. A caller supplies a
loaded policy (including a remote PolicyClient), checkpoint modality config,
sensor mappings, and the embodiment-specific action decoder.

For an observation already prepared for the checkpoint::

    model_obs = inject_personalized_instruction(prepared_obs, compiled, policy)
    action, info = policy.get_action(model_obs)
    # Hand action to YOUR embodiment's controller/decoder.

For a benchmark-style robot executor with a matching joint-space checkpoint::

    observations = Gr00tObservationAdapter(
        policy, camera_map={"front": "overview"},
        state_map={"arm": ["shoulder", "elbow"]}, sample_dt_s=1 / 30,
    )
    def decode(chunk, observed):
        # Valid only if this checkpoint's 'arm' output is absolute joint radians.
        return [dict(zip(["shoulder", "elbow"], row))
                for row in chunk["arm"][0]]
    executor = Gr00tPolicyAdapter(
        policy, observations, action_decoder=decode,
        control_dt_s=1 / 30, execute_steps=4,
    )
    executor.set_instruction(compiled)
    # Each tick: command = executor.step(filtered_obs, simulator_dt_s)
    # robot.apply_joint_targets(command["joint_targets_rad"])

The keys above are examples, not a REAL_G1 mapping. REAL_G1 wrist EEF states
require calibrated kinematics and its actions require an explicit decoder;
SONIC latent actions require its own controller. Neither is synthesized here.
"""

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np


__all__ = [
    "Gr00tAdapterError", "InsufficientHistoryError", "ClarificationRequiredError",
    "Gr00tObservationAdapter", "Gr00tPolicyAdapter", "inject_personalized_instruction",
]


class Gr00tAdapterError(ValueError):
    """The supplied checkpoint, data, or controller contract is incompatible."""


class InsufficientHistoryError(Gr00tAdapterError):
    """Real samples required by the checkpoint have not been recorded yet."""


class ClarificationRequiredError(Gr00tAdapterError):
    """The compiler has not produced an instruction ready for execution."""


@dataclass(frozen=True)
class _Modality:
    keys: tuple
    deltas: tuple


def _field(config, name):
    return config.get(name) if isinstance(config, Mapping) else getattr(config, name, None)


def _specs(policy_or_config):
    config = (policy_or_config.get_modality_config()
              if hasattr(policy_or_config, "get_modality_config") else policy_or_config)
    if not isinstance(config, Mapping):
        raise Gr00tAdapterError("Expected a policy.get_modality_config() result or a modality mapping")
    result = {}
    for group in ("video", "state", "language", "action"):
        if group not in config:
            if group == "action":
                continue
            raise Gr00tAdapterError(f"Checkpoint modality config is missing {group!r}")
        keys, deltas = _field(config[group], "modality_keys"), _field(config[group], "delta_indices")
        if not isinstance(keys, (list, tuple)) or any(not isinstance(k, str) or not k for k in keys):
            raise Gr00tAdapterError(f"{group}.modality_keys must contain nonempty strings")
        if len(set(keys)) != len(keys):
            raise Gr00tAdapterError(f"Duplicate {group} modality keys")
        if (not isinstance(deltas, (list, tuple)) or not deltas
                or any(isinstance(d, bool) or not isinstance(d, Integral) for d in deltas)
                or len(set(deltas)) != len(deltas)):
            raise Gr00tAdapterError(f"{group}.delta_indices must contain distinct integers")
        deltas = tuple(int(d) for d in deltas)
        if group in ("video", "state") and any(d > 0 for d in deltas):
            raise Gr00tAdapterError(f"Future {group} observations cannot be fabricated: {deltas}")
        result[group] = _Modality(tuple(keys), deltas)
    if len(result["language"].keys) != 1 or result["language"].deltas != (0,):
        raise Gr00tAdapterError("This bridge requires exactly one checkpoint language key with delta_indices=[0]")
    return result


def _positive_seconds(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
        raise Gr00tAdapterError(f"{name} must be a finite positive number of seconds")
    return float(value)


def _compiled_instruction(compiled):
    if not isinstance(compiled, Mapping) or compiled.get("schema_version") != "1.0":
        raise Gr00tAdapterError("Expected a compiled instruction with schema_version='1.0'")
    if compiled.get("status") == "needs_clarification":
        raise ClarificationRequiredError("Compiled instruction needs clarification; inference is disabled")
    if compiled.get("status") != "ready":
        raise Gr00tAdapterError("Compiled instruction status must be ready or needs_clarification")
    for key in ("raw_instruction", "personalized_instruction"):
        if not isinstance(compiled.get(key), str) or not compiled[key].strip():
            raise Gr00tAdapterError(f"Compiled {key} must be a nonempty string")
    return compiled["personalized_instruction"]


def _validate_arrays(observation, specs, state_dims=None):
    for group, ndim, dtype in (("video", 5, np.uint8), ("state", 3, np.float32)):
        values = observation.get(group)
        if not isinstance(values, Mapping):
            raise Gr00tAdapterError(f"Prepared observation is missing the {group} mapping")
        for key in specs[group].keys:
            value = values.get(key)
            if not isinstance(value, np.ndarray) or value.dtype != dtype:
                raise Gr00tAdapterError(f"{group}.{key} must be a numpy {np.dtype(dtype)} array")
            if value.ndim != ndim or value.shape[0] != 1:
                raise Gr00tAdapterError(f"{group}.{key} requires B=1 and {ndim} dimensions; got {value.shape}")
            if value.shape[1] != len(specs[group].deltas) or any(d <= 0 for d in value.shape):
                raise Gr00tAdapterError(f"{group}.{key} has invalid shape/horizon {value.shape}")
            if group == "video" and value.shape[-1] != 3:
                raise Gr00tAdapterError(f"video.{key} must have three RGB channels")
            if group == "state":
                if not np.isfinite(value).all():
                    raise Gr00tAdapterError(f"state.{key} contains nonfinite values")
                if state_dims and key in state_dims and value.shape[-1] != state_dims[key]:
                    raise Gr00tAdapterError(f"state.{key} expected D={state_dims[key]}, got {value.shape[-1]}")


def inject_personalized_instruction(prepared_observation, compiled, policy_or_config, *, state_dims=None):
    """Validate nested B=1 arrays and replace the checkpoint's language entry.

    Returns new dictionaries containing only checkpoint input modalities; image
    and state arrays are shared without mutation. This helper checks shape and
    dtype, but cannot establish the provenance or timestamps of prepared arrays.
    The caller must have assembled their historical frames correctly. No default
    language key or embodiment is assumed.
    """
    instruction = _compiled_instruction(compiled)
    specs = _specs(policy_or_config)
    if not isinstance(prepared_observation, Mapping):
        raise Gr00tAdapterError("Prepared observation must be a mapping")
    _validate_arrays(prepared_observation, specs, state_dims)
    return {
        "video": {k: prepared_observation["video"][k] for k in specs["video"].keys},
        "state": {k: prepared_observation["state"][k] for k in specs["state"].keys},
        "language": {specs["language"].keys[0]: [[instruction]]},
    }


class Gr00tObservationAdapter:
    """Collect real samples at an explicit checkpoint sampling period.

    ``camera_map`` maps checkpoint video keys to ``observation['cameras']``
    names. ``state_map`` maps checkpoint state keys to ordered robot joint names
    or callbacks ``callback(filtered_observation) -> numeric vector``. Callbacks
    provide already calibrated EEF/other states, never inferred by this adapter.
    ``state_dims`` optionally enforces checkpoint-specific dimensions (modality
    configs alone describe keys/horizons, not each state's numeric dimension).

    Call ``record`` at every simulator tick or at the policy sample ticks, with
    monotonically increasing timestamps. Early ticks are ignored; missing a
    required sample tick raises an error. A negative delta is measured in
    ``sample_dt_s`` units, NOT simulator steps. Warm-up never repeats or pads
    frames. Camera/state samples are assumed synchronous with ``timestamp_s``;
    supplied ``time_s`` and camera metadata timestamps are checked when present.
    """

    def __init__(self, policy_or_config, *, camera_map, state_map, sample_dt_s,
                 state_dims=None, timestamp_tolerance_s=1e-6):
        self.specs = _specs(policy_or_config)
        self.modality_config = {name: {"modality_keys": list(s.keys), "delta_indices": list(s.deltas)}
                                for name, s in self.specs.items()}
        self.sample_dt_s = _positive_seconds(sample_dt_s, "sample_dt_s")
        self.tolerance_s = _positive_seconds(timestamp_tolerance_s, "timestamp_tolerance_s")
        if self.tolerance_s >= self.sample_dt_s / 2:
            raise Gr00tAdapterError("Timestamp tolerance must be less than half the sampling period")
        self.camera_map, self.state_map = dict(camera_map), dict(state_map)
        for group, mapping in (("video", self.camera_map), ("state", self.state_map)):
            missing, extra = set(self.specs[group].keys) - set(mapping), set(mapping) - set(self.specs[group].keys)
            if missing or extra:
                detail = " REAL_G1 wrist EEF and other states require explicit calibrated callbacks; joint poses cannot substitute." if group == "state" else ""
                raise Gr00tAdapterError(f"{group} mappings mismatch: missing={sorted(missing)}, extra={sorted(extra)}.{detail}")
        if any(not isinstance(v, str) or not v for v in self.camera_map.values()):
            raise Gr00tAdapterError("camera_map values must be camera names")
        for key, mapping in self.state_map.items():
            if not callable(mapping) and (not isinstance(mapping, (list, tuple)) or not mapping
                                         or any(not isinstance(n, str) or not n for n in mapping)
                                         or len(set(mapping)) != len(mapping)):
                raise Gr00tAdapterError(f"state_map[{key!r}] requires ordered joint names or a callback")
        self.state_dims = dict(state_dims or {})
        if (set(self.state_dims) - set(self.specs["state"].keys)
                or any(isinstance(v, bool) or not isinstance(v, Integral) or v < 1 for v in self.state_dims.values())):
            raise Gr00tAdapterError("state_dims must map checkpoint state keys to positive dimensions")
        self._history_length = 1 - min((d for g in ("video", "state") for d in self.specs[g].deltas), default=0)
        self.reset()

    def reset(self):
        """Clear real sample history at an episode boundary."""
        self._samples = deque(maxlen=self._history_length)
        self._origin_s = None
        self._last_seen_s = None
        self._sample_count = 0
        self._shapes = {}

    def _check_timestamp(self, value, expected, name):
        if (isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
                or abs(float(value) - expected) > self.tolerance_s):
            raise Gr00tAdapterError(f"{name} timestamp is not synchronized with sample time {expected}")

    def _capture(self, observation, timestamp_s):
        if "time_s" in observation:
            self._check_timestamp(observation["time_s"], timestamp_s, "observation")
        sample = {"video": {}, "state": {}}
        cameras, metadata = observation.get("cameras", {}), observation.get("camera_metadata", {})
        if not isinstance(cameras, Mapping) or not isinstance(metadata, Mapping):
            raise Gr00tAdapterError("cameras and camera_metadata must be mappings")
        for key, source in self.camera_map.items():
            frame = cameras.get(source)
            if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3
                    or frame.shape[-1] != 3 or min(frame.shape) < 1):
                raise Gr00tAdapterError(f"Camera {source!r} for video.{key} requires a real uint8 HxWx3 RGB frame")
            camera_meta = metadata.get(source, {})
            if isinstance(camera_meta, Mapping) and "time_s" in camera_meta:
                self._check_timestamp(camera_meta["time_s"], timestamp_s, f"camera {source}")
            sample["video"][key] = frame.copy()
        for key, source in self.state_map.items():
            if callable(source):
                raw = source(observation)
            else:
                robot = observation.get("robot", {})
                if not isinstance(robot, Mapping):
                    raise Gr00tAdapterError("robot must be a mapping of joint names and positions")
                names = robot.get("joint_names", [])
                positions = robot.get("joint_positions_rad")
                if (not isinstance(names, (list, tuple)) or any(not isinstance(n, str) for n in names)
                        or len(names) != len(set(names))):
                    raise Gr00tAdapterError("robot.joint_names must contain unique strings")
                values = np.asarray(positions)
                if values.ndim != 1 or len(values) != len(names):
                    raise Gr00tAdapterError("robot.joint_positions_rad must match joint_names")
                missing = set(source) - set(names)
                if missing:
                    raise Gr00tAdapterError(f"Missing robot joints for state.{key}: {sorted(missing)}")
                raw = values[[names.index(n) for n in source]]
            values = np.asarray(raw)
            if values.ndim != 1 or not values.size or values.dtype.kind not in "fiu" or not np.isfinite(values).all():
                raise Gr00tAdapterError(f"state.{key} requires a finite one-dimensional numeric vector")
            with np.errstate(over="ignore", invalid="ignore"):
                vector = values.astype(np.float32, copy=True)
            if not np.isfinite(vector).all():
                raise Gr00tAdapterError(f"state.{key} is outside the float32 range")
            if key in self.state_dims and len(vector) != self.state_dims[key]:
                raise Gr00tAdapterError(f"state.{key} expected D={self.state_dims[key]}, got {len(vector)}")
            sample["state"][key] = vector
        for group, values in sample.items():
            for key, value in values.items():
                identity = (group, key)
                if identity in self._shapes and value.shape != self._shapes[identity]:
                    raise Gr00tAdapterError(f"{group}.{key} shape changed within the episode")
        return sample

    def record(self, observation, *, timestamp_s):
        """Copy a due real sample; return False for ticks before the next sample."""
        if (isinstance(timestamp_s, bool) or not isinstance(timestamp_s, Real)
                or not math.isfinite(timestamp_s) or timestamp_s < 0):
            raise Gr00tAdapterError("timestamp_s must be finite and nonnegative")
        timestamp_s = float(timestamp_s)
        if self._last_seen_s is not None and timestamp_s <= self._last_seen_s:
            raise Gr00tAdapterError("Observation timestamps must increase; call reset() for a new episode")
        origin = timestamp_s if self._origin_s is None else self._origin_s
        expected = origin + self._sample_count * self.sample_dt_s
        if timestamp_s < expected - self.tolerance_s:
            self._last_seen_s = timestamp_s
            return False
        if timestamp_s > expected + self.tolerance_s:
            raise Gr00tAdapterError(f"Missed policy sample at {expected:.9g}s; got {timestamp_s:.9g}s. No past frame will be fabricated")
        if not isinstance(observation, Mapping):
            raise Gr00tAdapterError("Filtered benchmark observation must be a mapping")
        sample = self._capture(observation, timestamp_s)
        self._samples.append((self._sample_count, sample))
        self._sample_count += 1
        self._origin_s, self._last_seen_s = origin, timestamp_s
        for group, values in sample.items():
            for key, value in values.items():
                self._shapes[(group, key)] = value.shape
        return True

    def build(self, compiled):
        """Build B=1 inputs in checkpoint delta order, without history padding."""
        _compiled_instruction(compiled)
        current = self._sample_count - 1
        samples = dict(self._samples)
        prepared = {"video": {}, "state": {}}
        for group in ("video", "state"):
            indices = [current + d for d in self.specs[group].deltas]
            if any(i not in samples for i in indices):
                raise InsufficientHistoryError(f"{group} requires real delta_indices={self.specs[group].deltas} at {self.sample_dt_s:g}s/sample; have {len(samples)} samples")
            for key in self.specs[group].keys:
                prepared[group][key] = np.stack([samples[i][group][key] for i in indices], axis=0)[None]
        return inject_personalized_instruction(prepared, compiled, self.modality_config, state_dims=self.state_dims)


class Gr00tPolicyAdapter:
    """Synchronous chunk-prefix executor for an explicitly mapped checkpoint.

    ``action_decoder(action_chunk, filtered_obs)`` must return one mapping of
    named absolute joint targets (radians) per action step. It owns FK/IK,
    relative-action interpretation, limits, and any embodiment conversion.
    This wrapper checks finite outputs and known joint names, not feasibility.
    It accepts either ``(action_dict, info)`` or a bare action dict from a policy.

    ``step(obs, dt)`` is called once per simulator tick, starting at episode time
    zero. Observation sampling and command playback use their separately supplied
    periods. All period boundaries must land on ticks; no interpolation is done.
    Between command ticks the previous target is held. While real history warms
    up, or clarification is required, no new targets are emitted.
    """

    def __init__(self, policy, observation_adapter, *, action_decoder, control_dt_s, execute_steps=1):
        if not callable(getattr(policy, "get_action", None)) or not callable(action_decoder):
            raise Gr00tAdapterError("A policy.get_action and explicit callable action_decoder are required")
        if not isinstance(observation_adapter, Gr00tObservationAdapter):
            raise Gr00tAdapterError("observation_adapter must be a Gr00tObservationAdapter")
        self.policy, self.observations, self.action_decoder = policy, observation_adapter, action_decoder
        self.specs = _specs(policy)
        if self.specs != observation_adapter.specs:
            raise Gr00tAdapterError("Observation adapter and policy checkpoint modality configs differ")
        action = self.specs.get("action")
        if action is None or not action.keys or action.deltas != tuple(range(len(action.deltas))):
            raise Gr00tAdapterError("Chunk playback requires checkpoint action delta_indices=[0,1,...] and action keys")
        if isinstance(execute_steps, bool) or not isinstance(execute_steps, Integral) or not 1 <= execute_steps <= len(action.deltas):
            raise Gr00tAdapterError("execute_steps must be within the checkpoint's predicted action horizon")
        self.control_dt_s = _positive_seconds(control_dt_s, "control_dt_s")
        self.execute_steps = int(execute_steps)
        self.compiled = None
        self.last_info = {}
        self._clear_episode()

    def _clear_episode(self):
        self._queue = deque()
        self._last_targets = {}
        self._time_s = 0.0
        self._next_action_s = 0.0
        self.observations.reset()

    def reset(self, compiled=None):
        """Clear history/queued targets and reset the supplied policy if supported."""
        self._clear_episode()
        self.last_info = {}
        self.compiled = None
        if callable(getattr(self.policy, "reset", None)):
            self.policy.reset()
        if compiled is not None:
            self.set_instruction(compiled)

    def replan(self, compiled=None):
        """Drop all queued/held targets; keep this episode's actual sensor history."""
        self._queue.clear()
        self._last_targets = {}
        self._next_action_s = self._time_s
        if compiled is not None:
            self.set_instruction(compiled)

    def set_instruction(self, compiled):
        """Replace the compiler result and invalidate actions from the old plan."""
        self.replan()
        self.compiled = None
        try:
            _compiled_instruction(compiled)
        except ClarificationRequiredError:
            pass
        self.compiled = dict(compiled)

    def _infer(self, observation):
        prepared = self.observations.build(self.compiled)
        response = self.policy.get_action(prepared)
        if isinstance(response, tuple):
            if len(response) != 2:
                raise Gr00tAdapterError("policy.get_action must return (action_dict, info) or action_dict")
            chunk, info = response
        else:
            chunk, info = response, {}
        if not isinstance(chunk, Mapping):
            raise Gr00tAdapterError("Policy action chunk must be a mapping")
        horizon = len(self.specs["action"].deltas)
        for key in self.specs["action"].keys:
            arr = chunk.get(key)
            if (not isinstance(arr, np.ndarray) or arr.dtype != np.float32 or arr.ndim != 3
                    or arr.shape[0] != 1 or arr.shape[1] != horizon or arr.shape[2] < 1
                    or not np.isfinite(arr).all()):
                raise Gr00tAdapterError(f"action.{key} requires finite float32 shape (1,{horizon},D)")
        decoded = self.action_decoder(chunk, observation)
        if not isinstance(decoded, Sequence) or isinstance(decoded, (str, bytes)) or len(decoded) != horizon:
            raise Gr00tAdapterError(f"action_decoder must return exactly {horizon} named-target mappings")
        robot = observation.get("robot", {})
        if not isinstance(robot, Mapping):
            raise Gr00tAdapterError("Decoding joint targets requires a robot mapping")
        names = robot.get("joint_names", [])
        if not isinstance(names, (list, tuple)) or not names or any(not isinstance(n, str) for n in names) or len(set(names)) != len(names):
            raise Gr00tAdapterError("Decoding joint targets requires robot.joint_names with unique names")
        commands = []
        for target in decoded:
            if not isinstance(target, Mapping) or not target or set(target) - set(names):
                raise Gr00tAdapterError("Decoded targets must be nonempty mappings of known robot joint names")
            if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Real) or not math.isfinite(v) for v in target.values()):
                raise Gr00tAdapterError("Decoded joint targets must be finite numeric radians")
            commands.append({k: float(v) for k, v in target.items()})
        self.last_info = info
        self._queue.extend(commands[:self.execute_steps])

    def step(self, observation, dt):
        """Return ``{joint_targets_rad, done: False}`` for a simulator tick."""
        dt = _positive_seconds(dt, "dt")
        if dt > min(self.control_dt_s, self.observations.sample_dt_s) + self.observations.tolerance_s:
            raise Gr00tAdapterError("Simulator dt cannot exceed the observation or control period")
        if self.compiled is None:
            raise Gr00tAdapterError("Call set_instruction(compiled) before stepping")
        now = self._time_s
        try:
            self.observations.record(observation, timestamp_s=now)
            if self.compiled.get("status") == "needs_clarification":
                self.replan()
                result = {"joint_targets_rad": {}, "done": False, "needs_clarification": True}
            elif now < self._next_action_s - self.observations.tolerance_s:
                result = {"joint_targets_rad": dict(self._last_targets), "done": False}
            else:
                if now > self._next_action_s + self.observations.tolerance_s:
                    raise Gr00tAdapterError("Missed control tick; reset or replan instead of playing stale actions")
                if not self._queue:
                    self._infer(observation)
                self._last_targets = self._queue.popleft()
                self._next_action_s = now + self.control_dt_s
                result = {"joint_targets_rad": dict(self._last_targets), "done": False}
        except InsufficientHistoryError:
            self._queue.clear()
            self._last_targets = {}
            self._next_action_s = now + dt
            result = {"joint_targets_rad": {}, "done": False, "waiting_for_history": True}
        except Exception:
            self._queue.clear()
            self._last_targets = {}
            raise
        self._time_s = now + dt
        return result
