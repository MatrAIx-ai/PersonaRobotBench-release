"""File RPC for an external model selecting existing, physically executed skills.

The simulator never starts a model client and never receives model credentials. A
broker reads ``requests/*.json`` and atomically writes matching ``responses/*.json``.
This is a privileged demonstrator only when explicitly configured that way. Its
motion uses the environment control primitives; the terminal validation only
settles and scores measured recordings. It cannot set object poses or grade itself.
Model names in responses are broker attestations, not independent proof;
the broker should retain the actual inference command and output as evidence.
"""
import copy
import hashlib
import json
import math
import os
import time
import uuid
from pathlib import Path

from .native_evidence_formats import native_evidence_samples


PROTOCOL_VERSION = 1
MAX_PLAN_STEPS = 64


class ControllerError(RuntimeError):
    """An unavailable or invalid external decision (the episode is still scored)."""


def _object(properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def _nullable(schema):
    return {"anyOf": [schema, {"type": "null"}]}


NUMBER = {"type": "number"}
POSITIVE = {"type": "number", "exclusiveMinimum": 0}
STRING = {"type": "string", "minLength": 1}
VECTOR2 = {"type": "array", "items": NUMBER, "minItems": 2, "maxItems": 2}
VECTOR3 = {"type": "array", "items": NUMBER, "minItems": 3, "maxItems": 3}
QUATERNION = {"type": "array", "items": NUMBER, "minItems": 4, "maxItems": 4}
YAWS = {"type": "array", "items": NUMBER, "maxItems": 360}
HINT = _object({"position": VECTOR3, "orientation_wxyz": QUATERNION,
                "yaw_free": {"type": "boolean"}, "yaw_options_deg": YAWS})
HANDOVER = _object({
    "receive": _nullable({"type": "array", "minItems": 1, "maxItems": 16,
                          "items": _object({"heading_deg": NUMBER, "offset_m": _nullable(VECTOR2)})}),
    "receive_hover_m": _nullable(POSITIVE),
    "receive_closure": _nullable({"type": "number", "minimum": 0, "maximum": 1}),
    "retreat_back_m": _nullable(POSITIVE),
    "carry_max_step_rad": _nullable(POSITIVE),
})

# Task opt-in pick/place knobs (see FileSkillController.carry_knobs): skill, schema, contract text.
CARRY_KNOBS = {
    "carry_orientation_wxyz": ("pick", QUATERNION),
    "careful_folds": ("place", {"type": "boolean"}),
    "ik_seed": ("place", {"type": "string", "enum": ["commanded"]}),
}
CARRY_KNOB_CONTRACT = {
    "carry_orientation_wxyz": (" pick carry_orientation_wxyz turns the held object to that orientation right after "
                               "the grasp and carries it that way (a long object carried flat clears furniture it "
                               "would otherwise sweep)."),
    "careful_folds": " place careful_folds folds free arms collision-checked for the rest of the episode.",
    "ik_seed": (" place ik_seed=commanded streams the final carry onto the goal from the joint targets so a "
                "lagging arm cannot leave the held object behind."),
}


def carry_knobs(task):
    expert = task.spec.get("expert", {})
    knobs = set(expert.get("action_knobs", []))
    if knobs - set(CARRY_KNOBS):
        raise ValueError(f"{task.key}: unknown expert.action_knobs {sorted(knobs - set(CARRY_KNOBS))}")
    if expert.get("carry_goal_orientation"):
        knobs |= {"carry_orientation_wxyz", "careful_folds"}
    if expert.get("place_ik_seed"):
        knobs.add("ik_seed")
    return knobs


def _action(skill, required=None, optional=None):
    return _object({"skill": {"type": "string", "enum": [skill]}, **(required or {}),
                    **{k: _nullable(v) for k, v in (optional or {}).items()}})


ACTION_SCHEMAS = [
    _action("pick", {"object": STRING}, {"speed_mps": POSITIVE,
            "side": {"type": "string", "enum": ["left", "right"]}, "place_hint": HINT,
            "fixed_base": {"type": "boolean"},
            "carry_height_m": POSITIVE,
            "grasp_kind": {"type": "string", "enum": ["palm_down", "forward", "top_down"]}}),
    _action("place", {"object": STRING, "position": VECTOR3}, {
        "orientation_wxyz": QUATERNION, "approach": {"type": "string", "enum": ["from_above", "from_robot"]},
        "via": {"type": "array", "items": VECTOR3, "maxItems": 32}, "speed_mps": POSITIVE,
        "near_target": _object({"radius_m": POSITIVE, "max_speed_mps": POSITIVE}),
        "keep_level": {"type": "boolean"}, "yaw_options_deg": YAWS, "yaw_fallback_deg": YAWS}),
    _action("move_base", {"x": NUMBER, "y": NUMBER, "yaw": NUMBER},
            {"pelvis_z": POSITIVE, "pitch": NUMBER, "speed_mps": POSITIVE}),
    _action("operate", {"fixture": STRING, "value": NUMBER},
            {"speed": POSITIVE, "tolerance": POSITIVE, "strokes": {"type": "integer", "minimum": 1, "maximum": 20},
             "profile": {"type": "string", "enum": ["smoothstep", "linear"]}}),
    _action("operate_handle", {"fixture": STRING, "value": NUMBER, "handle_position": VECTOR3, "outward": VECTOR3},
            {"speed": POSITIVE, "strokes": {"type": "integer", "minimum": 1, "maximum": 20},
             "profile": {"type": "string", "enum": ["smoothstep", "linear"]}}),
    _action("set_table_height", {"height_m": POSITIVE}, {"timeout_s": POSITIVE}),
    _action("fold", {"object": STRING}, {"duration_s": POSITIVE}),
    _action("unfold", {"object": STRING}, {"duration_s": POSITIVE}),
    _action("press_button", {"button": {"type": "string", "enum": ["volume_down", "volume_up"]}},
            {"max_duration_s": {"type": "number", "exclusiveMinimum": 0, "maximum": 60}}),
    _action("push_tiles", {"tiles": {"type": "array", "items": {"type": "string", "enum": ["tile_1", "tile_2", "tile_3"]},
                                     "minItems": 1, "maxItems": 3}},
            {"max_duration_s": {"type": "number", "exclusiveMinimum": 0, "maximum": 60}}),
    _action("press_stamp", {"style": {"type": "string", "enum": ["light_brief", "firm_sustained"]}},
            {"max_duration_s": {"type": "number", "exclusiveMinimum": 0, "maximum": 60}}),
    _action("press_shutter", {"wait_for_readiness": {"type": "boolean"}},
            {"max_duration_s": {"type": "number", "exclusiveMinimum": 0, "maximum": 60}}),
    _action("wipe_region", {"region": {"type":"string","enum":["action_items","diagram","schedule","brainstorming"]}}),
    _action("greet", {"style": {"type": "string", "enum": ["wave", "salute", "heart"]}},
            {"hold_s": {"type": "number", "exclusiveMinimum": 0.25, "maximum": 5},
             "max_duration_s": {"type": "number", "exclusiveMinimum": 0, "maximum": 60}}),
    _action("done"),
    _action("finish_if_success"),
]
# Contact-driven tasks act only through their native skill (fixed base, measured contacts).
NATIVE_SKILLS = {"painter_speaker_volume": "press_button", "guided_tile_assistance": "push_tiles",
                 "stamp_press_operation": "press_stamp", "portrait_shutter_timing": "press_shutter",
                 "greeting": "greet"}
_fixed_base = copy.deepcopy(ACTION_SCHEMAS[1])
_fixed_base["properties"]["skill"]["enum"] = ["place_fixed_base"]
ACTION_SCHEMAS.append(_fixed_base)
WHEN_SCHEMA = _object({
    "last_status": {"type": "string", "enum": ["any", "ok", "failed"]},
    "object_held": _nullable(STRING), "object_not_held": _nullable(STRING),
})
RESPONSE_SCHEMA = _object({
    "request_id": STRING, "model": STRING, "reasoning_effort": STRING, "rationale": {"type": "string"},
    "steps": {"type": "array", "minItems": 1, "maxItems": MAX_PLAN_STEPS, "items": _object({
        "action": {"anyOf": ACTION_SCHEMAS}, "when": WHEN_SCHEMA,
        "on_failure": {"type": "string", "enum": ["replan", "continue", "stop"]},
    })},
})


def _validate(value, schema, path="response"):
    """Validate the small schema subset above without adding a runtime dependency."""
    if "anyOf" in schema:
        for candidate in schema["anyOf"]:
            try:
                _validate(value, candidate, path)
                return
            except ControllerError:
                pass
        raise ControllerError(f"{path}: does not match a supported schema")
    kind = schema.get("type")
    valid = {"object": lambda: isinstance(value, dict), "array": lambda: isinstance(value, list),
             "number": lambda: type(value) in (int, float) and math.isfinite(value),
             "integer": lambda: type(value) is int, "string": lambda: isinstance(value, str),
             "boolean": lambda: type(value) is bool, "null": lambda: value is None}
    if kind in valid and not valid[kind]():
        raise ControllerError(f"{path}: expected {kind}")
    if "enum" in schema and value not in schema["enum"]:
        raise ControllerError(f"{path}: unsupported value {value!r}")
    if kind == "object":
        missing = set(schema.get("required", [])) - set(value)
        extra = set(value) - set(schema["properties"])
        if missing or extra:
            raise ControllerError(f"{path}: missing {sorted(missing)}, unknown {sorted(extra)}")
        for key, item in value.items():
            _validate(item, schema["properties"][key], f"{path}.{key}")
    elif kind == "array":
        if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", float("inf")):
            raise ControllerError(f"{path}: invalid array length")
        for index, item in enumerate(value):
            _validate(item, schema["items"], f"{path}[{index}]")
    elif kind == "string" and len(value) < schema.get("minLength", 0):
        raise ControllerError(f"{path}: empty string")
    elif kind in ("number", "integer"):
        if value < schema.get("minimum", -float("inf")) or value > schema.get("maximum", float("inf")):
            raise ControllerError(f"{path}: outside allowed range")
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            raise ControllerError(f"{path}: must be positive")


def _json_default(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def _dumps(value):
    return json.dumps(value, default=_json_default, allow_nan=False, sort_keys=True)


def atomic_json(path, value):
    """Publish a complete JSON file; brokers must use the same atomic-write rule."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    with temporary.open("w") as handle:
        handle.write(_dumps(value) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def measured_state(env):
    """Read the backend, distinguishing measured base pose from commanded base."""
    return {"objects": env.backend.object_state(), "joint_positions_rad": env.backend.joint_positions(),
            "base_matrix": env.backend.base_pose(), "commanded_base": dict(env.base),
            "held": {side: name for side, (name, _) in env.held.items()},
            "handles": {side: name for side, (name, _) in env.handle_hold.items()},
            "tcp": {side: env.tcp_pose(side) for side in ("left", "right")}, "time_s": env.elapsed}


def recorded_process_prefix(env, task, persona):
    """Evaluate recorded process evidence without ending the live recorder.

    The last recorded object state is evaluated against exactly the same prefix,
    rather than a newer backend state that might not have been recorded yet.
    No settling, new samples, native reference trajectory or physics step is used.
    """
    from .evidence import kinds, with_evidence

    if kinds(task.native)["trajectory"] != "process":
        return None
    recorder = env.recorder
    snapshot = copy.copy(recorder)
    snapshot.meta = copy.deepcopy(recorder.meta)
    snapshot.rows = list(recorder.rows)
    snapshot.events = copy.deepcopy(recorder.events)
    # EpisodeRecorder.finish closes every writer. The snapshot must own none,
    # and progress scoring does not need encoded or in-memory camera frames.
    snapshot.writers = {}
    snapshot.frames = {}
    if not snapshot.rows:
        return {"evaluation": {"unavailable": "No recorded samples yet"},
                "basis": {"kind": "recorded_process_prefix", "is_final": False,
                          "settled": False, "sample_count": 0}}
    episode = snapshot.finish()
    state = with_evidence(task.native, snapshot.rows[-1]["objects"], episode)
    return {"evaluation": task.native_evaluate(state, persona, scope="geometry_only"),
            "basis": {"kind": "recorded_process_prefix", "is_final": False, "settled": False,
                      "scope": "geometry_only", "physics": bool(episode.meta.get("physics", False)),
                      "sample_count": len(episode.time), "first_time_s": float(episode.time[0]),
                      "last_time_s": float(episode.time[-1]), "current_time_s": float(env.elapsed),
                      "evaluation_fixture": bool(episode.meta.get("evaluation_fixture", False)),
                      "note": "Current recorded prefix only; the last recorded pose is treated as its endpoint. "
                              "No settling or final runtime checks were performed. Later motion can change "
                              "placement order, carrying trips and final success."}}


def finish_if_success(env):
    """Settle measured physics, then validate an independent, non-final snapshot."""
    from .env import CONTROL_HZ
    from .scoring import score_episode

    basis = {"kind": "settled_recording_prefix", "is_final": False, "settle_s": 0.0,
             "note": "Intermediate validation only; env.finish performs final settling and scoring again."}
    if env.held or env.handle_hold:
        return {"status": "failed", "reason": "finish_if_success requires empty hands and released handles",
                "validation": {"basis": basis, "predicate": {"nothing_held": False}}}
    start = env.elapsed
    for _ in range(CONTROL_HZ):
        env._apply(check_time=False)
    basis.update(settle_s=float(env.elapsed - start), time_s=float(env.elapsed))
    snapshot = copy.copy(env.recorder)
    snapshot.meta = copy.deepcopy(env.recorder.meta)
    snapshot.rows = list(env.recorder.rows)
    snapshot.events = copy.deepcopy(env.recorder.events)
    snapshot.writers, snapshot.frames = {}, {}
    snapshot.meta.update(final_state=env.backend.object_state(),
                         runtime_checks=copy.deepcopy(env.backend.runtime_checks()),
                         timeout=bool(env.timeout or env.elapsed > env.time_limit))
    if hasattr(env.backend, "diagnostics"):
        snapshot.meta["backend_diagnostics"] = copy.deepcopy(env.backend.diagnostics())
    episode = snapshot.finish()
    predicate = {"nothing_held": True,
                 "physical_runtime": env.backend.physics is True and env.backend.scope == "runtime"
                                     and episode.meta.get("physics") is True and episode.meta.get("scope") == "runtime",
                 "native_evidence_available": True}
    try:
        if hasattr(env.task.native, "record_episode_evidence"):
            if not callable(getattr(env.backend, "native_evidence", None)):
                raise ValueError("Backend does not provide required native measured evidence")
            evidence = copy.deepcopy(env.backend.native_evidence())
            samples = native_evidence_samples(evidence, physical_runtime=predicate["physical_runtime"])
            if samples is None or len(samples) == 0:
                raise ValueError("Required native measured evidence is empty")
            env.task.native.record_episode_evidence(episode, evidence)
        score = score_episode(env.task, episode)
    except Exception as exc:
        predicate["native_evidence_available"] = False
        return {"status": "failed", "reason": f"Snapshot validation unavailable: {type(exc).__name__}: {exc}",
                "validation": {"basis": basis, "predicate": predicate}}
    process = score.get("process", {})
    predicate.update(
        non_synthetic=not (score.get("evaluation_fixture") or episode.meta.get("evaluation_fixture")
                           or episode.meta.get("synthetic_fixture")
                           or episode.meta.get("native_evidence", {}).get("synthetic_fixture")),
        personalized_success=score.get("outcome", {}).get("personalized_success") is True,
        process_valid=process.get("validity") is True,
        process_preference=process.get("preference_success") is not False,
        execution_faithful=score.get("execution", {}).get("faithful") is True,
        within_time_limit=score.get("timeout") is False,
    )
    passed = all(predicate.values())
    return {"status": "ok" if passed else "failed",
            "reason": "Measured success validated; final scoring still required" if passed
                      else "Intermediate success predicate failed; replan from the current measured state",
            "validation": {"basis": basis, "predicate": predicate, "score": score}}


class FileSkillController:
    def __init__(self, task, persona, directory, episode_id, model="gpt-6-astra", reasoning_effort="ultra",
                 timeout_s=900, poll_s=0.25, privileged=False, max_requests=16, allow_rear_approach=False):
        if not math.isfinite(timeout_s) or timeout_s <= 0 or not math.isfinite(poll_s) or poll_s <= 0:
            raise ValueError("controller timeout and poll interval must be positive and finite")
        if max_requests < 1:
            raise ValueError("controller max_requests must be positive")
        self.task, self.persona = task, persona
        self.directory = Path(directory) / episode_id
        self.episode_id, self.model, self.reasoning_effort = episode_id, model, reasoning_effort
        self.timeout_s, self.poll_s, self.privileged = timeout_s, poll_s, privileged
        self.max_requests = max_requests
        from .control.planning_scope import rear_approach_record
        self.planner_override = rear_approach_record(task, allow_rear_approach)
        self.allow_rear_approach = self.planner_override["allow_rear_approach_applied"]
        native_skill = NATIVE_SKILLS.get(task.key)
        self.allowed_skills = ([native_skill, "done", "finish_if_success"] if native_skill
                               else [s["properties"]["skill"]["enum"][0] for s in ACTION_SCHEMAS
                                     if s["properties"]["skill"]["enum"][0] not in NATIVE_SKILLS.values()])
        if task.key != "whiteboard_reset":
            self.allowed_skills = [name for name in self.allowed_skills if name != "wipe_region"]
        if not task.fixture_names:
            self.allowed_skills = [name for name in self.allowed_skills if name not in ("operate", "operate_handle")]
        from .control.skills import generic_fold_objects
        self.fold_objects = generic_fold_objects(task)
        objects = task.config.get("objects", {}).values()
        if not self.fold_objects:
            self.allowed_skills = [name for name in self.allowed_skills if name not in ("fold", "unfold")]
        if not any(cfg.get("kind") == "lift_table_top" for cfg in objects):
            self.allowed_skills = [name for name in self.allowed_skills if name != "set_table_height"]
        self.response_schema = copy.deepcopy(RESPONSE_SCHEMA)
        self.response_schema["properties"]["steps"]["items"]["properties"]["action"]["anyOf"] = [
            copy.deepcopy(s) for s in ACTION_SCHEMAS if s["properties"]["skill"]["enum"][0] in self.allowed_skills]
        for schema in self.response_schema["properties"]["steps"]["items"]["properties"]["action"]["anyOf"]:
            if schema["properties"]["skill"]["enum"][0] in ("fold", "unfold"):
                schema["properties"]["object"]["enum"] = list(self.fold_objects)
            if task.key == "tool_handover" and schema["properties"]["skill"]["enum"] == ["pick"]:
                # The careful reference pick paces its lift separately from its reach and tuck.
                schema["properties"]["lift_speed_mps"] = _nullable(POSITIVE)
                schema["required"].append("lift_speed_mps")
        # Native adapters may expose narrowly parameterized, physically measured
        # skills. The model selects their arguments; the adapter never selects the
        # desired persona on the model's behalf. Keep these schemas task-local.
        for schema in getattr(task.native, "external_action_schemas", ()):
            name = schema["properties"]["skill"]["enum"][0]
            if name in self.allowed_skills or name not in getattr(task.native, "skill_handlers", {}):
                raise ValueError(f"Invalid or duplicate native external skill {name!r}")
            self.allowed_skills.append(name)
            self.response_schema["properties"]["steps"]["items"]["properties"]["action"]["anyOf"].append(
                copy.deepcopy(schema))
        # A task whose expert plan turns a carried object (`expert.carry_yaw_deg`, the strategy
        # its benchmark_spec discloses to the model) must also let a schema-conformant model
        # execute that strategy: expose the turn parameters on the pick/place actions.
        if task.spec.get("expert", {}).get("carry_yaw_deg"):
            for schema in self.response_schema["properties"]["steps"]["items"]["properties"]["action"]["anyOf"]:
                name = schema["properties"]["skill"]["enum"][0]
                if name == "place":  # the carried turn itself: carried heading and turn-back height
                    schema["properties"].update(carry_yaw_deg=_nullable(NUMBER),
                                                lift_m=_nullable(POSITIVE))
                    schema["required"] += ["carry_yaw_deg", "lift_m"]
                elif name == "pick":  # the grasp that holds through the turn
                    schema["properties"].update(lift_m=_nullable(POSITIVE),
                                                 shape_steps=_nullable({"type": "integer", "minimum": 1,
                                                                        "maximum": 20}))
                    schema["required"] += ["lift_m", "shape_steps"]
        # The carry knobs are exposed only to tasks whose expert uses them: carried as set down
        # (`expert.carry_goal_orientation`), the final carry's IK seeded (`expert.place_ik_seed`), or
        # a native expert plan's own knobs (`expert.action_knobs`). Other tasks keep the request
        # they had before the knobs existed.
        self.carry_knobs = carry_knobs(task)
        for schema in self.response_schema["properties"]["steps"]["items"]["properties"]["action"]["anyOf"]:
            name = schema["properties"]["skill"]["enum"][0]
            for knob, (skill, knob_schema) in CARRY_KNOBS.items():
                if knob in self.carry_knobs and name == skill:
                    schema["properties"][knob] = _nullable(knob_schema)
                    schema["required"].append(knob)
        # A task whose benchmark_spec discloses an opt-in turnover handover (`expert.handover`,
        # control/handover.py) must also expose `handover` on `place` so a schema-conformant model
        # can execute that trajectory.
        if task.spec.get("expert", {}).get("handover"):
            for schema in self.response_schema["properties"]["steps"]["items"]["properties"]["action"]["anyOf"]:
                if schema["properties"]["skill"]["enum"][0] == "place":
                    schema["properties"]["handover"] = _nullable(HANDOVER)
                    schema["required"].append("handover")
        self.attempt_id = uuid.uuid4().hex
        self.queue, self.history, self.requests, self.last_result = [], [], [], None
        self.last_step, self.error, self.termination = None, None, None
        self.active_request_id = None
        (self.directory / "requests").mkdir(parents=True, exist_ok=True)
        (self.directory / "responses").mkdir(parents=True, exist_ok=True)
        previous = [int(p.stem) for p in (self.directory / "requests").glob("*.json") if p.stem.isdigit()]
        self.sequence = max(previous, default=-1) + 1
        obstacles_path = Path(__file__).resolve().parent / "data" / "scene_obstacles.json"
        self.static_colliders = (json.loads(obstacles_path.read_text()).get(task.key, [])
                                 if obstacles_path.exists() else [])
        self._event("attempt_started", model=model, reasoning_effort=reasoning_effort, privileged=privileged,
                    planner_override=self.planner_override)
        self._status("started")

    def _event(self, kind, **data):
        with (self.directory / "decisions.jsonl").open("a") as handle:
            handle.write(_dumps({"event": kind, "attempt_id": self.attempt_id,
                                 "wall_time": time.time(), **data}) + "\n")

    def _status(self, status):
        atomic_json(self.directory / "status.json", {"status": status, "attempt_id": self.attempt_id,
                    "request_id": self.active_request_id, "updated_at": time.time(), "error": self.error})

    def _privileged_context(self, state, env=None):
        task = self.task
        goal = task.reference_state(self.persona)
        movers = task.goal_movers(self.persona)
        fixture_values = {name: state["objects"][name]["joint_position"] for name in task.fixture_names}
        basis = {"kind": "current_geometry", "is_final": False, "settled": False,
                 "scope": "geometry_only", "current_time_s": state.get("time_s")}
        try:
            prefix = recorded_process_prefix(env, task, self.persona) if env is not None else None
            if prefix is not None:
                evaluation, basis = prefix["evaluation"], prefix["basis"]
            else:
                evaluation = task.native_evaluate(state["objects"], self.persona)
        except Exception as exc:
            evaluation = {"unavailable": str(exc)}
        context = {"disclosure": "Privileged reference goals, evaluator-derived allowable yaws, and geometry-only "
                              "native evaluation are exposed. This is not an unprivileged learned-policy evaluation. "
                              "Process-task evaluations use the measured recording prefix when available, "
                              "without settling or closing the episode. This does not replace final trajectory/physics scoring.",
                "reference_state": {name: value for name, value in goal.items() if not name.startswith("_")},
                "goal_movers": movers, "goal_fixtures": task.goal_fixtures(self.persona),
                "placement_targets": {n: task.placement_target(goal, n, fixture_values) for n in movers},
                "yaw_options_deg": {n: task.yaw_options(self.persona, n) for n in movers},
                "geometry_evaluation": evaluation, "evaluation_basis": basis, "benchmark_spec": task.spec}
        criteria_path = task.root / "config" / "success_criteria.json"
        if criteria_path.exists():
            context["success_criteria"] = json.loads(criteria_path.read_text())
        return context

    def _request(self, observation, state, env=None):
        if len(self.requests) >= self.max_requests:
            raise ControllerError(f"controller request limit ({self.max_requests}) reached")
        number = self.sequence
        self.sequence += 1
        request_id = f"{self.episode_id}:{self.attempt_id}:{number:06d}"
        self.active_request_id = request_id
        path = self.directory / "requests" / f"{number:06d}.json"
        response_path = self.directory / "responses" / path.name
        request = {"protocol_version": PROTOCOL_VERSION, "request_id": request_id,
                   "attempt_id": self.attempt_id, "episode_id": self.episode_id,
                   "expected_model": self.model, "expected_reasoning_effort": self.reasoning_effort,
                   "created_at": time.time(), "expires_at": time.time() + self.timeout_s,
                   "task": {"key": self.task.key, "instruction": self.task.instruction,
                            "objects": self.task.config.get("objects", {}),
                            "fixtures": self.task.config.get("fixtures", {}),
                            "static_colliders": self.static_colliders, "allowed_skills": self.allowed_skills},
                   "observation": observation, "measured_state": state,
                   "last_skill_result": self.last_result, "skill_history": self.history[-8:],
                   "executed_action_count": len(self.history),
                   "response_schema": self.response_schema,
                   "planner_override": self.planner_override,
                   "execution_contract": {
                       "units": "world positions in metres; orientations wxyz; angles radians unless named degrees",
                       "null_optional_action_fields": "null means use the existing skill default",
                       "batching": "Steps execute in order. Guards use fresh held state and the last executed skill's result. "
                                   "Skipped steps do not change last_status. Use on_failure=continue for conditional recovery; "
                                   "replan discards the remaining batch and requests a new model decision. "
                                   "An exhausted batch requests another decision. End with done or finish_if_success.",
                       "finish_if_success": "Append this terminal action after a batch to avoid another model request when successful. "
                                            "Requires empty hands and released fixture handles, advances measured physics for 1 second, "
                                            "and scores a copy of all recorded evidence including native 120 Hz contacts when required. "
                                            "Only measured runtime personalized success with valid process, faithful execution, and no timeout "
                                            "terminates. CPU/geometry-only or synthetic results cannot pass. Failure always discards the batch "
                                            "and requests replanning regardless of on_failure. This validation is intermediate; final scoring runs again.",
                       "prohibited": "No code, raw joint targets, object pose setters, or evaluator modifications.",
                       "assists": "Existing kinematic walking, near-contact rigid grasp, fixture/fold/table skill assists remain enabled.",
                       "process_skills": "place_fixed_base performs collision-checked placement without moving the base; "
                                         "explicit move_base commands may position it first. operate profile=linear keeps "
                                         "a constant requested joint speed; smoothstep is the default. press_button is "
                                         "only for the speaker task: a measured physical volume_down/volume_up press, "
                                         "with native contacts recorded at 120 Hz (not a direct volume setter). "
                                         "push_tiles, press_stamp and press_shutter are the native skills of the tile, "
                                         "stamp-press and portrait tasks: they run the package's fixed-base push controller "
                                         "(tiles in board order; a light_brief or firm_sustained press-hold-release; one "
                                         "shutter press now or after the readiness lamp), and cap travel and contacts are "
                                         "measured at 120 Hz. greet is the native skill of the greeting task: the right arm "
                                         "performs the package's wave, salute or heart gesture and returns to neutral, with "
                                         "the measured joint positions recorded at 120 Hz. "
                                         "pick fixed_base=true keeps the current stance and respects the occupied opposite arm; "
                                         "grasp_kind chooses palm_down/forward/top_down rather than the default search.",
                       "provenance": "Response model/effort are broker attestations; retain inference receipts separately."}}
        if hasattr(getattr(self.task, "native", None), "planner_context"):
            request["task"]["native_context"]=self.task.native.planner_context(env)
        for knob in CARRY_KNOBS:
            if knob in self.carry_knobs:
                request["execution_contract"]["process_skills"] += CARRY_KNOB_CONTRACT[knob]
        if self.carry_knobs:
            request["execution_contract"]["process_skills"] += (
                " These steer the whole-episode execution audit: held-object furniture penetration and drift are "
                "scored over the entire recording.")
        if self.task.spec.get("expert", {}).get("handover"):
            request["execution_contract"]["process_skills"] += (
                " When place exposes handover, supplying a handover settings object turns a palm-down-picked "
                "object over into the opposite hand at the requested receive hold before carrying it as held "
                "to the goal (null performs an ordinary single-hand place). A handover place needs orientation_wxyz: "
                "with it null the place fails without moving.")
        process_path = self.task.root / "config" / "process_criteria.json"
        if process_path.exists():
            request["task"]["process_criteria"] = json.loads(process_path.read_text())
        for name in ("controls", "initial_volume_percent", "step_percent", "regions", "target_areas",
                     "progress_regions", "coordinate_convention", "coordinates"):
            if name in self.task.config:
                request["task"][name] = self.task.config[name]
        from .process_guidance import planning_guidance
        guidance = planning_guidance(self.task, self.persona)
        if guidance:
            request["task"]["planning_guidance"] = guidance
        if self.allow_rear_approach:
            from .control.planning_scope import rear_approach_guidance
            request["task"]["rear_approach_guidance"] = rear_approach_guidance(self.task.key, self.persona)
            request["execution_contract"]["assists"] += (
                " Explicit rear-approach search omits only generated stance.max_y for this Task83/84 episode; "
                "all static collision checks and native criteria remain active.")
        if env is not None and hasattr(env.backend, "base_assist_metadata"):
            request["execution_contract"]["base_support"] = env.backend.base_assist_metadata()
        if self.task.fixture_names:
            from .control.fixture_skills import handle_guidance
            fixture_guidance = handle_guidance(self.task, state["objects"])
            if fixture_guidance:
                request["task"]["fixture_handle_guidance"] = fixture_guidance
        if self.privileged:
            request["privileged_context"] = self._privileged_context(state, env=env)
        atomic_json(path, request)
        self.requests.append({"request_id": request_id, "request_file": str(path), "response_file": str(response_path)})
        self._status("waiting")
        self._event("request", request_id=request_id, request_file=str(path), measured_state=state)
        deadline = time.monotonic() + self.timeout_s
        while not response_path.exists():
            broker_error_path = response_path.with_suffix(".broker-error.json")
            if broker_error_path.exists():
                try:
                    error = json.loads(broker_error_path.read_text())
                except (OSError, ValueError) as exc:
                    raise ControllerError(f"invalid broker error: {exc}") from exc
                if error.get("request_id") != request_id:
                    raise ControllerError("stale or mismatched broker error request_id")
                raise ControllerError(f"inference broker failed: {error.get('error', 'unspecified error')}")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ControllerError(f"controller response timeout after {self.timeout_s:g}s: {request_id}")
            time.sleep(min(self.poll_s, remaining))
        try:
            raw = response_path.read_bytes()
            if len(raw) > 2_000_000:
                raise ControllerError("controller response exceeds 2 MB")
            response = json.loads(raw)
            _validate(response, self.response_schema)
        except (OSError, ValueError) as exc:
            raise ControllerError(f"invalid controller response: {exc}") from exc
        if response["request_id"] != request_id:
            raise ControllerError("stale or mismatched controller request_id")
        if response["model"] != self.model or response["reasoning_effort"] != self.reasoning_effort:
            raise ControllerError("controller response model/reasoning effort does not match the requested configuration")
        # Validate object references and nonzero quaternions before executing any part of a batch.
        for step in response["steps"]:
            action = step["action"]
            if "object" in action and action["object"] not in self.task.object_names:
                raise ControllerError(f"unknown object {action['object']!r}")
            if "fixture" in action and action["fixture"] not in self.task.fixture_names:
                raise ControllerError(f"unknown fixture {action['fixture']!r}")
            if action["skill"] in ("fold", "unfold") and action.get("object") not in self.fold_objects:
                raise ControllerError(f"generic fold/unfold is unsupported for object {action.get('object')!r}")
            for field in ("object_held", "object_not_held"):
                name = step["when"][field]
                if name is not None and name not in self.task.object_names:
                    raise ControllerError(f"unknown guard object {name!r}")
            for pose in (action, action.get("place_hint") or {}):
                quat = pose.get("orientation_wxyz")
                if quat is not None and sum(v * v for v in quat) < 1e-12:
                    raise ControllerError("zero quaternion in controller action")
        self.requests[-1].update(response_sha256=hashlib.sha256(raw).hexdigest(),
                                 model=response["model"], reasoning_effort=response["reasoning_effort"])
        receipt_path = response_path.with_suffix(".receipt.json")
        if receipt_path.exists():
            try:
                receipt = json.loads(receipt_path.read_text())
            except (OSError, ValueError) as exc:
                raise ControllerError(f"invalid inference receipt: {exc}") from exc
            if (receipt.get("request_id") != request_id or receipt.get("model") != self.model
                    or receipt.get("reasoning_effort") != self.reasoning_effort):
                raise ControllerError("inference receipt does not match request/model/effort")
            if receipt.get("response_sha256", self.requests[-1]["response_sha256"]) != self.requests[-1]["response_sha256"]:
                raise ControllerError("inference receipt response hash mismatch")
            self.requests[-1].update(receipt_file=str(receipt_path), inference_receipt=receipt)
        self._event("response", request_id=request_id, response=response,
                    response_sha256=self.requests[-1]["response_sha256"])
        self.queue = response["steps"]
        self._status("executing")

    def action(self, observation, state, env=None):
        while True:
            if not self.queue:
                self._request(observation, state, env=env)
            step = self.queue.pop(0)
            guard = step["when"]
            held = set(state["held"].values())
            status = (self.last_result or {}).get("status")
            matches = ((guard["last_status"] == "any" or guard["last_status"] == status)
                       and (guard["object_held"] is None or guard["object_held"] in held)
                       and (guard["object_not_held"] is None or guard["object_not_held"] not in held))
            if not matches:
                self._event("step_skipped", request_id=self.active_request_id, step=step, measured_state=state)
                continue
            self.last_step = step
            action = {key: value for key, value in step["action"].items() if value is not None}
            self._event("decision", request_id=self.active_request_id, action=action,
                        measured_state=state, previous_skill_result=self.last_result)
            return action

    def observe_result(self, action, result, state):
        self.last_result = copy.deepcopy(result)
        row = {"action": action, "result": result, "time_s": state["time_s"]}
        self.history.append(row)
        self._event("skill_result", request_id=self.active_request_id, **row, measured_state=state)
        if result.get("status") == "failed":
            behavior = "replan" if action.get("skill") == "finish_if_success" else self.last_step["on_failure"]
            if behavior == "replan":
                self.queue = []
            elif behavior == "stop":
                self.termination = "model_stop_after_failure"

    def finish(self, episode):
        record = {"kind": "file_external_skill_controller", "model": self.model,
                  "reasoning_effort": self.reasoning_effort, "privileged": self.privileged,
                  "attempt_id": self.attempt_id, "directory": str(self.directory),
                  "requests": self.requests, "termination": self.termination, "error": self.error,
                  "planner_override": self.planner_override,
                  "provenance_basis": "Broker-attested model/effort; inspect broker inference receipts for actual invocation."}
        episode.meta["controller"] = record
        episode.meta["privileged_policy"] = self.privileged
        episode.meta["planner_override"] = self.planner_override
        episode.meta.setdefault("controller_assists", {})["rear_approach_search"] = self.planner_override
        if "base_support" in episode.meta:
            episode.meta["controller_assists"]["base_support"] = episode.meta["base_support"]
        episode.outcome["controller"] = record
        episode.outcome["privileged_policy"] = self.privileged
        episode.outcome["controller_assists"] = episode.meta["controller_assists"]
        self._event("episode_finished", controller=record, outcome=episode.outcome)
        self._status("finished")


def run_external_episode(env, controller, persona, seed, conditioning="structured", split=None,
                         policy_name="external", max_actions=64):
    """Scope optional search changes before reset and through final settling/scoring."""
    from .control.planning_scope import rear_approach_scope
    with rear_approach_scope(controller.task.key, controller.allow_rear_approach):
        return _run_external_episode(env, controller, persona, seed, conditioning, split, policy_name, max_actions)


def _run_external_episode(env, controller, persona, seed, conditioning="structured", split=None,
                          policy_name="external", max_actions=64):
    """Execute model decisions and score partial episodes when the bridge fails."""
    observation = env.reset(persona, seed=seed, conditioning=conditioning, split=split, policy=policy_name)
    for _ in range(max_actions):
        try:
            action = controller.action(observation, measured_state(env), env=env)
        except Exception as exc:
            controller.error = f"{type(exc).__name__}: {exc}"
            controller.termination = "controller_error"
            controller._event("controller_error", error=controller.error, measured_state=measured_state(env))
            break
        try:
            if action["skill"] == "finish_if_success":
                try:
                    result = finish_if_success(env)
                except Exception as exc:
                    result = {"status": "failed", "reason": f"Validation failed: {type(exc).__name__}: {exc}",
                              "validation": {"basis": {"is_final": False},
                                             "predicate": {"validation_completed": False}}}
                env.recorder.event(env.elapsed, "intermediate_success_validation", action=action, result=result)
                if hasattr(env, "skill_log"):
                    env.skill_log.append({"time": env.elapsed, "action": action, "result": result})
                done = result["status"] == "ok"
                observation = env.observation()
                if done:
                    controller.termination = "model_finish_if_success"
            else:
                observation, done, result = env.step(action)
        except Exception as exc:
            # Preserve and score the physical prefix rather than dropping an episode.
            controller.error = f"{type(exc).__name__}: {exc}"
            controller.termination = "execution_error"
            controller.observe_result(action, {"status": "failed", "reason": controller.error}, measured_state(env))
            break
        controller.observe_result(action, result, measured_state(env))
        if done or controller.termination:
            controller.termination = controller.termination or ("model_done" if action["skill"] == "done" else "simulation_done")
            break
    else:
        controller.termination = "action_limit"
    episode = env.finish()
    controller.finish(episode)
    return episode


if __name__ == "__main__":
    print(json.dumps(RESPONSE_SCHEMA, indent=2))
