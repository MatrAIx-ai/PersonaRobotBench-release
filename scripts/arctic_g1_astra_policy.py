"""Bounded full-G1 Astra action adapter and source-specific physical gate.

All helpers are CPU-only. Actual inference uses the existing AutonomousPlanner
and Codex-backed Medium broker. Private engineering motor plans are never part
of the public task or observation.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

import arctic_g1_grasp_run as physical
import arctic_g1_grasp_sensors as sensors
import prepare_arctic_g1_candidate as base
from arctic_trace_io import TraceTail, iter_trace
from arctic_grab_registry import checker_goals
from arctic_grasp_quality import QUALITY_CONTRACT
from audit_arctic_inference import _check_no_answer_inputs
from persona_robot_bench.external_controller import _validate, atomic_json, ControllerError
from v2d_autonomous_policy import AutonomousPlanner, run_loop
from v2d_contact_astra_policy import MODEL, EFFORT

VERSION = "arctic.full_g1_astra/1"
MAX_DECISIONS, MAX_ACTIONS, MAX_SIM_SECONDS = 20, 80, 180.


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def same(a, b):
    return json_hash(a) == json_hash(b)


def require(value, message):
    if not value: raise ValueError(message)


def gate_controls(controls):
    """Require matching healthy positive/negative controls and recompute scores."""
    require(isinstance(controls, list) and len(controls) == 3, "Three source-specific physical controls are required")
    modes, identity, records, evidence, relocations = set(), None, [], [], []
    for row in controls:
        require(isinstance(row, dict) and set(row) == {"job", "episode", "guard"}, "Control references need job, episode and guard")
        job_dir, episode, guard_path = [Path(row[k]).resolve(strict=True) for k in ("job", "episode", "guard")]
        job, candidate = physical.load_job(job_dir)
        mode = job["mode"]
        require(mode not in modes and mode in {"positive", "no_action", "wrong_action"}, "Duplicate/unknown control condition")
        modes.add(mode)
        condition = {"candidate_spec": job["candidate_spec"], "sensors": job["sensors"],
                     "worker_sources": job["worker_sources"], "initial_settle_s": job["initial_settle_s"],
                     "final_hold_s": job["final_hold_s"], "motor_interpolation": job["motor_interpolation"],
                     "reset_state": job["reset_state"]}
        require(identity is None or same(condition, identity), "Controls use different source/controller/sensor conditions")
        identity = condition
        report_path = episode / "verification.json"
        report, guard = physical.read(report_path), physical.read(guard_path)
        require(report.get("status") == "PHYSICAL_CONTROL_COMPLETED" and report.get("physical_execution_completed") is True
                and report.get("model_calls") == 0 and report.get("mode") == mode and report.get("number") == job["number"],
                "Control lacks complete physical execution or has a different source/mode")
        require(report.get("job") == base.artifact(job_dir / "job.json"), "Control report binds another job")
        require(guard.get("status") == "exited" and guard.get("stop_reason") is None and guard.get("child_exit_code") == 0,
                "Control runtime did not exit healthily under the host guard")
        require(guard.get("qualification_receipt", True) is True and "diagnostic_queue_adapter" not in guard,
                "Diagnostic-only runtime receipts cannot qualify an Astra control gate")
        command = guard.get("command", [])
        require(isinstance(command, list) and "--job" in command and "--out" in command,
                "Guard command does not bind actual job/output")
        if not any(Path(token).resolve() == Path(physical.__file__).resolve() for token in command if isinstance(token, str) and token.endswith(".py")):
            from arctic_control_relocation import verify_path_relocation
            relocations.append(verify_path_relocation(job, candidate, guard))
        require(Path(command[command.index("--job") + 1]).resolve() == job_dir
                and Path(command[command.index("--out") + 1]).resolve() == episode,
                "Guard belongs to another control episode")
        cleanup_path = episode / "cleanup.json"
        cleanup = physical.read(cleanup_path)
        require(cleanup.get("status") == "official_sdk_fast_worker_exit_requested" and cleanup.get("worker_exit_code_requested") == 0
                and cleanup.get("timeline_stopped") is True, "Control lifecycle did not complete its declared standalone-worker exit")
        require(not (episode / "cleanup_error.json").exists() and not (episode / "candidate_callback_cleanup_error.json").exists(),
                "Control has a retained lifecycle error")
        trace_path = episode / "trace.jsonl.gz"
        require(base.digest(trace_path) == report.get("trace_sha256"), "Control raw trace hash differs")
        trace, initial = TraceTail(), None
        for frame in iter_trace(trace_path):
            trace.append(frame)
            if frame.get("phase") == "initial_settle": initial = frame
        require(initial is not None, "Control has no measured initial settling boundary")
        scored = sensors.score_trace(job["sensors"], initial, trace, run_id=episode.name)
        expected = "PASS" if mode == "positive" else "FAIL"
        require(scored["strict_task_outcome"] == expected and scored["physical_quality"]["status"] == expected,
                "Physical positive/negative control acceptance is not satisfied")
        require(report.get("strict_task_outcome") == scored["strict_task_outcome"]
                and same(report.get("physical_quality"), scored["physical_quality"]), "Reported control score differs from raw measured scoring")
        files = [job_dir / "job.json", report_path, trace_path, cleanup_path, guard_path]
        evidence.extend(base.artifact(p) for p in files)
        records.append({"mode": mode, "number": job["number"], "strict_task_outcome": expected,
                        "quality_outcome": expected, "job": str(job_dir), "episode": str(episode)})
    require(modes == {"positive", "no_action", "wrong_action"}, "Incomplete source-specific physical controls")
    result = {"schema_version": "arctic.full_g1_physical_gate/1", "status": "PASS_SOURCE_SPECIFIC_PHYSICAL_CONTROLS",
            "condition": identity, "controls": records, "evidence": evidence,
            "source_persona_outcome": "NOT_VALIDATED", "Astra_inference_executed": False}
    if relocations:
        result["path_relocation_verified"] = relocations
    return result


def obj(properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def action_schema(candidate):
    joints = candidate["joints"]
    values = [obj({"joint": {"type": "string", "enum": [name]},
                   "position_rad": {"type": "number", "minimum": info["limits_rad"][0], "maximum": info["limits_rad"][1]}})
              for name, info in sorted(joints.items())]
    return {"anyOf": [obj({"skill": {"type": "string", "enum": ["command_joints"]},
        "joints": {"type": "array", "minItems": 1, "maxItems": len(joints), "items": {"anyOf": values}},
        "duration_s": {"type": "number", "minimum": .05, "maximum": 5.}}),
        obj({"skill": {"type": "string", "enum": ["hold"]},
             "duration_s": {"type": "number", "minimum": .1, "maximum": 5.}}),
        *[obj({"skill": {"type": "string", "enum": [name]}}) for name in ("observe", "done")]]}


def response_schema(candidate):
    return obj({"request_id": {"type": "string", "minLength": 1},
        "model": {"type": "string", "enum": [MODEL]}, "reasoning_effort": {"type": "string", "enum": [EFFORT]},
        "rationale": {"type": "string"}, "steps": {"type": "array", "minItems": 1, "maxItems": 8,
            "items": obj({"action": action_schema(candidate),
                "when": obj({"last_status": {"type": "string", "enum": ["any"]}, "object_held": {"type": "null"}, "object_not_held": {"type": "null"}}),
                "on_failure": {"type": "string", "enum": ["replan"]}})}})


def decode_action(action, candidate, command):
    _validate(action, action_schema(candidate))
    if action["skill"] != "command_joints": return None
    targets = {}
    for pair in action["joints"]:
        require(pair["joint"] not in targets, "Duplicate native joint target")
        targets[pair["joint"]] = pair["position_rad"]
    value = {"joint_targets_rad": targets, "duration_s": action["duration_s"]}
    base.validate_action(value, candidate["joints"], command, dt=candidate["physics_dt_s"])
    return value


def build_task(candidate, sensor_binding, profile, contract_hash):
    require(isinstance(contract_hash, str) and len(contract_hash) == 64, "Frozen model contract hash is required")
    identity = candidate["source"]["source_sample"]
    task = {"key": f"v2d_clip{candidate['number']}_full_g1_grasp", "clip_id": candidate["number"],
        "instruction": f"Acquire and physically hold the {sensor_binding['object_family']} stably with the right robot hand.",
        "scope": "Full fixed-base G1 with wrist-mounted native Sharpa hands; passive articulated object and authored support table",
        "source_identity": {key: identity[key] for key in ("dataset", "sample_id", "user_id", "action")},
        "frozen_contract_sha256": contract_hash, "task_semantics_version": VERSION,
        "success_criteria": checker_goals(physical.ROOT, candidate["number"]),
        "additional_physical_quality_criteria": copy.deepcopy(QUALITY_CONTRACT),
        "grasp_binding": {key: sensor_binding[key] for key in ("contact_body", "thumb_contact_body", "grasp_object_body", "support_body")},
        "allowed_skills": ["command_joints", "hold", "observe", "done"],
        "skill_interface": {
            "command_joints": "Set named native robot joint targets within their actual limits; unspecified targets persist. Motors interpolate smoothly over duration_s, then return measured joint/contact state.",
            "hold": "Maintain current robot joint targets while physics advances for duration_s.",
            "observe": "Read current measured state and request another decision without moving the robot.",
            "done": "Hold current targets for two seconds and terminate policy decisions; the independent measured checker determines the outcome."},
        "task_goal": "The unchanged original require_lift=false stable-grasp conditions and separately disclosed fixed-pair quality must both pass; table-supported acquisition is allowed.",
        "budget": {"max_decisions": MAX_DECISIONS, "max_actions": MAX_ACTIONS, "max_sim_seconds": MAX_SIM_SECONDS},
        "profile_memory_context": copy.deepcopy(profile),
        "source_conditioning_instruction": profile["personalized_instruction"],
        "source_persona_outcome": "NOT_VALIDATED", "designed_persona_outcome": "N/A"}
    _check_no_answer_inputs(task)
    return task


def public_observation(frame, candidate):
    """Deterministic view of a recorded actual frame; no source targets/plans."""
    result = {"time_s": frame["t"], "measured_frame_sha256": json_hash(frame),
        "robot": {"joint_names": frame["joint_names"], "joint_positions_rad": frame["joint_positions"],
                  "commanded_targets_rad": frame["joint_targets_rad"],
                  "native_joint_limits_rad": {name: info["limits_rad"] for name, info in candidate["joints"].items()}},
        "bodies": copy.deepcopy(frame["bodies"]),
        "selected_contact_patch": copy.deepcopy(frame["selected_contact_patch"]),
        "opposing_contact_patch": copy.deepcopy(frame["thumb_contact_patch"]),
        "contact_measurements_valid": frame["contact_measurements_valid"],
        "passive_object_joint_positions_rad": frame["passive_object_joint_positions_rad"]}
    _check_no_answer_inputs(result)
    return result


class AstraEnvironment:
    """Real ramped motor actions selected exclusively by the received planner."""
    def __init__(self, controller, candidate, measured_sample, events_path, *, phase_setter=lambda value: None):
        self.controller, self.candidate, self.sample = controller, candidate, measured_sample
        self.events_path, self.set_phase = Path(events_path), phase_setter
        self.start = controller.t; self.start_physics = measured_sample()["t"]; self.actions = 0

    def observe(self):
        return public_observation(self.sample(), self.candidate)

    def execute(self, action):
        if self.actions >= MAX_ACTIONS:
            return {"status": "failed", "reason": "action_budget_exhausted"}
        self.actions += 1
        try:
            native_action = decode_action(action, self.candidate, self.controller.command)
        except (ValueError, ControllerError) as exc:
            return {"status": "failed", "finished": False, "reason": "invalid_native_joint_action", "detail": str(exc)}
        skill = action["skill"]
        if skill == "observe": return {"status": "success", "finished": False}
        duration = native_action["duration_s"] if native_action else (2. if skill == "done" else action["duration_s"])
        if self.sample()["t"] - self.start_physics + duration > MAX_SIM_SECONDS + 1e-9:
            return {"status": "failed", "reason": "simulation_budget_exhausted", "finished": False}
        if native_action is None:
            name = self.controller.names[0]
            native_action = {"joint_targets_rad": {name: self.controller.command[name]}, "duration_s": duration}
        self.set_phase("policy_action_" + str(self.actions - 1))
        measured = self.controller.execute(native_action)
        error = max(abs(q - target) for q, target in zip(measured["joint_positions_rad"], measured["commanded_targets_rad"]))
        self.sample()  # Persist actual state at the action boundary, including non-4th callbacks.
        return {"status": "success" if error <= .2 or skill == "done" else "failed", "finished": skill == "done",
                "max_native_joint_tracking_error_rad": error, "executed_motor_target_writes_only": True}

    def record(self, events):
        atomic_json(self.events_path, events)
