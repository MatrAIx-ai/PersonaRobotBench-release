"""Public policy inputs for compiled instructions; no simulator dependencies.

The whitelist prevents accidental oracle access through the policy API. It is
not a sandbox: in-process Python code may still read files or import modules.
"""
from dataclasses import dataclass
import copy
import hashlib
import json
import math
from pathlib import Path


class InstructionContractError(ValueError):
    """A compiled instruction cannot be used for this scored episode."""


@dataclass(frozen=True)
class PublicPolicyContext:
    task_id: int
    folder: str
    instruction: str
    joint_names: tuple[str, ...]
    physics_dt: float

    def __post_init__(self):
        object.__setattr__(self, "joint_names", tuple(self.joint_names))
        if type(self.task_id) is not int or self.task_id < 1:
            raise InstructionContractError("Public task_id must be a positive integer")
        if not self.folder or not self.instruction or not self.joint_names:
            raise InstructionContractError("Public context requires task, instruction and measured joint names")
        if isinstance(self.physics_dt, bool) or not isinstance(self.physics_dt, (int, float)) or not math.isfinite(self.physics_dt) or self.physics_dt <= 0:
            raise InstructionContractError("physics_dt must be finite and positive")


@dataclass(frozen=True)
class CompiledInstruction:
    payload: dict
    source_path: str
    sha256: str
    config_instruction: str

    @property
    def instruction(self):
        return self.payload["personalized_instruction"]

    @property
    def raw_instruction(self):
        return self.payload["raw_instruction"]

    def report(self):
        return {
            "protocol": "persona_bridge_sensors_v1",
            "policy_context": "PublicPolicyContext",
            "instruction_file": self.source_path,
            "instruction_sha256": self.sha256,
            "compiled_result": copy.deepcopy(self.payload),
            "config_instruction": self.config_instruction,
            "raw_instruction_override": self.raw_instruction != self.config_instruction,
            "evaluation_note": "Original task and selected legacy persona scoring are unchanged.",
            "binding_validation": "Resolved preferences were matched again against the current task's persona configuration.",
            "instruction_edit_note": "Recompile after editing instruction text; natural-language consistency is not verified by the runtime.",
            "access_boundary": "Whitelisted policy API; same-process Python and filesystem access are not sandboxed.",
        }


def _reject_constant(value):
    raise InstructionContractError("Compiled JSON must not contain " + value)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise InstructionContractError("Duplicate compiled JSON field: " + key)
        result[key] = value
    return result


def load_compiled_instruction(path, *, task_id, folder, persona, config_instruction):
    """Validate task/case binding before Isaac starts; retain the exact file hash."""
    source = Path(path).expanduser().resolve()
    try:
        content = source.read_bytes()
        payload = json.loads(content, parse_constant=_reject_constant, object_pairs_hook=_unique_object)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise InstructionContractError(f"Cannot read compiled instruction {source}: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("schema_version") != "1.0":
        raise InstructionContractError("Compiled instruction must use schema_version '1.0'")
    if payload.get("status") != "ready":
        raise InstructionContractError("Compiled instruction is not ready; resolve needs_clarification and compile again")
    for field in ("raw_instruction", "personalized_instruction"):
        if not isinstance(payload.get(field), str) or not payload[field].strip():
            raise InstructionContractError(f"Compiled instruction requires nonempty {field}")
    task = payload.get("task")
    if task is not None and (
        not isinstance(task, dict)
        or type(task.get("id")) is not int
        or task["id"] != task_id
        or task.get("folder") != folder
    ):
        raise InstructionContractError(f"Compiled task must match task {task_id} ({folder})")
    binding = payload.get("evaluation_binding")
    if not isinstance(binding, dict) or binding.get("compatibility") != "matched_legacy_case":
        raise InstructionContractError("Scored execution requires evaluation_binding.compatibility='matched_legacy_case'; unbound instructions can only be generated, not scored")
    if type(binding.get("task_id")) is not int or binding["task_id"] != task_id:
        raise InstructionContractError(f"evaluation_binding.task_id must match task {task_id}")
    if binding.get("case_id") != persona:
        raise InstructionContractError(f"evaluation_binding.case_id must match --persona {persona}; recompile or choose the matching persona")
    # A hand-edited case_id must not make an incompatible preference scoreable.
    # Read authored preference records only; never reference goals or scorer code.
    from .catalog import bind_case, load_task

    resolved = payload.get("resolved_preferences")
    if not isinstance(resolved, dict) or not resolved:
        raise InstructionContractError("Scored execution requires nonempty resolved_preferences; recompile the instruction")
    spec = load_task(task_id)
    if spec.folder != folder:
        raise InstructionContractError("Runtime task folder does not match the task registry")
    if set(resolved) == {"statement"}:
        verified = bind_case(spec, None, preference_text=resolved["statement"])
    elif set(resolved) == {"history_choice"}:
        verified = bind_case(spec, None, history_choice=resolved["history_choice"])
    else:
        verified = bind_case(spec, resolved)
    if verified["compatibility"] != "matched_legacy_case" or verified["case_id"] != persona:
        raise InstructionContractError("resolved_preferences do not match the selected legacy persona; recompile instead of editing evaluation_binding")
    return CompiledInstruction(payload, str(source), hashlib.sha256(content).hexdigest(), config_instruction)


def validate_public_options(*, mode, policy, cameras, initial_layout):
    """Check the sensor-only protocol before opening a simulator or scene."""
    if mode != "simulate" or not policy:
        raise InstructionContractError("--instruction-file requires --mode simulate and --policy module:factory")
    if not isinstance(policy, str) or policy.count(":") != 1 or not all(policy.split(":")):
        raise InstructionContractError("--policy must use module:factory")
    if initial_layout != "initial":
        raise InstructionContractError("--instruction-file requires --initial-layout initial; reference layouts are not scored policy episodes")
    if not cameras or not any(part.strip() for part in cameras.split(",")):
        raise InstructionContractError("--instruction-file uses sensor-only observations; request RGB with --cameras /World/Cameras/Overview")
    paths = [part.strip() for part in cameras.split(",")]
    if any(not path.startswith("/World/") or path.endswith("/") for path in paths):
        raise InstructionContractError("--cameras must contain comma-separated /World/... camera prim paths")
    names = [path.rsplit("/", 1)[-1].lower() for path in paths]
    if len(names) != len(set(names)):
        raise InstructionContractError("--cameras must have distinct camera names")
    return tuple(paths)


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise InstructionContractError(label + " must be a finite number")
    return value


def _vector(value, label, length=None):
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, (list, tuple)) or (length is not None and len(value) != length):
        raise InstructionContractError(label + " has an invalid vector length")
    return [_number(item, label) for item in value]


def public_robot_state(raw):
    """Keep measured proprioception only, with no arbitrary nested metadata."""
    if not isinstance(raw, dict):
        raise InstructionContractError("Sensor observations require robot joint names and positions")
    names = raw.get("joint_names")
    if not isinstance(names, (list, tuple)) or not names or not all(isinstance(n, str) and n for n in names) or len(set(names)) != len(names):
        raise InstructionContractError("robot.joint_names must be nonempty, unique names")
    result = {
        "joint_names": list(names),
        "joint_positions_rad": _vector(raw.get("joint_positions_rad"), "robot.joint_positions_rad", len(names)),
    }
    lengths = {"joint_velocities_rad_s": len(names), "base_position_m": 3,
               "base_orientation_wxyz": 4, "base_linear_velocity_m_s": 3,
               "base_angular_velocity_rad_s": 3}
    for side in ('left','right'):
        if (side+'_palm_position_base_m' in raw)!=(side+'_palm_orientation_base_wxyz' in raw):
            raise InstructionContractError('Measured palm position and orientation must be supplied together')
        lengths[side+'_palm_position_base_m']=3
        lengths[side+'_palm_orientation_base_wxyz']=4
    for key, length in lengths.items():
        if key in raw:
            result[key] = _vector(raw[key], "robot." + key, length)
            if key.endswith('_palm_orientation_base_wxyz') and abs(sum(v*v for v in result[key])-1)>1e-3:
                raise InstructionContractError('Measured palm quaternion must be normalized')
    return result


def _rgb(frame, name):
    """Preserve uint8 arrays without requiring NumPy in CPU-only tooling."""
    shape = getattr(frame, "shape", None)
    if shape is not None:
        dtype = getattr(getattr(frame, "dtype", None), "name", None)
        if len(shape) != 3 or shape[2] != 3 or min(shape[:2]) <= 0 or dtype != "uint8":
            raise InstructionContractError(f"Camera {name} must provide a nonempty uint8 HxWx3 RGB frame")
        return frame.copy()
    if not isinstance(frame, (list, tuple)) or not frame or not isinstance(frame[0], (list, tuple)) or not frame[0]:
        raise InstructionContractError(f"Camera {name} has no RGB frame; check --cameras and rendering before policy startup")
    width = len(frame[0])
    for row in frame:
        if not isinstance(row, (list, tuple)) or len(row) != width:
            raise InstructionContractError(f"Camera {name} has an invalid RGB shape")
        for pixel in row:
            if not isinstance(pixel, (list, tuple)) or len(pixel) != 3 or any(type(v) is not int or not 0 <= v <= 255 for v in pixel):
                raise InstructionContractError(f"Camera {name} must provide uint8 RGB pixels")
    return copy.deepcopy(frame)


def build_public_observation(raw, compiled, *, time_s, camera_names):
    """Construct a fresh whitelist; never forward persona, scene state or goals."""
    if not isinstance(raw, dict):
        raise InstructionContractError("Task observations must be a mapping")
    time_s = _number(time_s, "time_s")
    if time_s < 0:
        raise InstructionContractError("time_s must be nonnegative")
    cameras = raw.get("cameras")
    if not camera_names or not isinstance(cameras, dict):
        raise InstructionContractError("No requested RGB streams are available; enable --cameras before running a public policy")
    frames = {name: _rgb(cameras.get(name), name) for name in camera_names}
    metadata = {}
    supplied = raw.get("camera_metadata", {})
    if isinstance(supplied, dict):
        for name in frames:
            entry = supplied.get(name)
            if not isinstance(entry, dict):
                continue
            safe = {}
            if "time_s" in entry:
                stamp = _number(entry["time_s"], "camera_metadata.time_s")
                if stamp < 0 or stamp > time_s + 1e-6:
                    raise InstructionContractError("Camera timestamp must not be negative or in the future")
                safe["time_s"] = stamp
            for key in ("physics_step", "frame_index"):
                if key in entry:
                    if type(entry[key]) is not int or entry[key] < 0:
                        raise InstructionContractError("camera_metadata." + key + " must be a nonnegative integer")
                    safe[key] = entry[key]
            if safe:
                metadata[name] = safe
    return {"instruction": compiled.instruction, "raw_instruction": compiled.raw_instruction,
            "robot": public_robot_state(raw.get("robot")), "cameras": frames,
            "time_s": time_s, "camera_metadata": metadata}


def create_public_policy(factory, context):
    if not isinstance(context, PublicPolicyContext):
        raise TypeError("Public policies require PublicPolicyContext, never a simulator task")
    policy = factory(context)
    if not callable(getattr(policy, "step", None)):
        raise TypeError("Policy factory must return an object with step(observation, dt)")
    return policy
