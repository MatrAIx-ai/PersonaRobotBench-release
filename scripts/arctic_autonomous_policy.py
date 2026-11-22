"""EXPERIMENTAL CPU contracts for authored ARCTIC Astra skill planning.

Physical controls and a receipt-audited Astra trial have run for clip 412; that
trial ended in authored task FAIL. Each new execution still requires matching
frozen physical controls, runtime and provenance checks. This module neither
implements the SDK environment nor starts a broker or model. It reuses the
existing AutonomousPlanner/run_loop/receipt validator.

Identity/schema definitions cover the exact eligible grabs in the shared source
registry. Eligibility is not physical readiness: every ID needs its own frozen
prepared fixture and fresh positive/no-action/wrong-action controls. The declared
scope is mounted-hand skill planning; source reconstruction and whole-humanoid
manipulation are not validated. Source persona remains NOT_VALIDATED and
designed persona N/A.
"""
from __future__ import annotations

import math
import copy
from pathlib import Path
import re

from arctic_grab_registry import CANDIDATES, SUPPORTED as GRAB_SAMPLES, USE_IDS, checker_goals
from arctic_motor_skills import validate_motor_capabilities
from arctic_grasp_quality import QUALITY_CONTRACT
from v2d_autonomous_policy import AutonomousPlanner, run_loop
from v2d_contact_astra_policy import MODEL, EFFORT, validate_response

STATUS = "EXPERIMENTAL_AUTHORED_SKILL_PLANNING_REQUIRES_FROZEN_CONTROLS"
TASK_SEMANTICS_VERSION = "arctic.authored_grasp_task_semantics/4"
SCOPE = "AUTHORED_CARTESIAN_MOUNTED_SHARPA_PASSIVE_OBJECT_SKILL_PLANNING"
MAX_RESPONSE_STEPS = 8
MAX_DECISIONS = 20
MAX_ACTIONS = 80
MAX_SIM_SECONDS = 180.
ROOT = Path(__file__).resolve().parents[1]
_OBJECT_NAMES = {"box": "box", "laptop": "laptop", "capsulemachine": "capsule machine",
                 "ketchup": "ketchup container"}
# Keep the public identity-dict shape used by the measured environment. The
# registry alone owns exact sequence IDs and the exclusions for410/433.
SUPPORTED = {number: {"dataset": "arctic", "sample_id": GRAB_SAMPLES[number][0],
    "user_id": GRAB_SAMPLES[number][0].split("/")[0], "action": ("use " if number in USE_IDS else "grab ")+GRAB_SAMPLES[number][1],
    "object_name": _OBJECT_NAMES[GRAB_SAMPLES[number][1]]} for number in CANDIDATES}


def _number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _workspace(value):
    if not _number(value) or not 0 < value <= 1.2:
        raise ValueError("Explicit authored workspace limit must be finite and within (0, 1.2] meters")
    return float(value)


def _object(properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def response_schema(workspace_limit_m, *, motor_capabilities=None):
    """Existing response envelope with bounded, parameter-exact motor skills.

    offset_xyz_m means absolute XYZ carriage displacements from the reset mount
    frame, NOT a world object pose or a relative delta from the previous action.
    No unused speed/grip fields are accepted. The execution environment must also
    validate each action and actual postconditions before claiming execution.
    """
    limit = _workspace(workspace_limit_m)
    duration = {"type": "number", "minimum": 1., "maximum": 5.}
    actions = [
        _object({"skill": {"type": "string", "enum": ["move_fixture"]},
                 "offset_xyz_m": {"type": "array", "minItems": 3, "maxItems": 3,
                                  "items": {"type": "number", "minimum": -limit, "maximum": limit}},
                 "duration_s": dict(duration)}),
        *[_object({"skill": {"type": "string", "enum": [skill]}, "duration_s": dict(duration)})
          for skill in ("open_hand", "close_hand")],
        _object({"skill": {"type": "string", "enum": ["hold"]},
                 "duration_s": {"type": "number", "minimum": .1, "maximum": 5.}}),
        *[_object({"skill": {"type": "string", "enum": [skill]}}) for skill in ("observe", "done")],
    ]
    if motor_capabilities is not None:
        capabilities = validate_motor_capabilities(motor_capabilities)
        if capabilities["wrist_enabled"]:
            actions.append(_object({"skill":{"type":"string","enum":["rotate_wrist"]},
                "angles_xyz_rad":{"type":"array","minItems":3,"maxItems":3,
                    "items":{"type":"number","minimum":-math.pi,"maximum":math.pi}},
                "duration_s":dict(duration)}))
        joints = capabilities["finger_joint_limits_rad"]
        actions.append(_object({"skill":{"type":"string","enum":["command_hand_joints"]},
            "joints":{"type":"array","minItems":1,"maxItems":len(joints),"items":{"anyOf":[
                _object({"joint":{"type":"string","enum":[name]},
                         "position_rad":{"type":"number","minimum":max(-math.pi,limits[0]),
                                         "maximum":min(math.pi,limits[1])}})
                for name,limits in sorted(joints.items())]}},"duration_s":dict(duration)}))
    return _object({
        "request_id": {"type": "string", "minLength": 1},
        "model": {"type": "string", "enum": [MODEL]},
        "reasoning_effort": {"type": "string", "enum": [EFFORT]},
        "rationale": {"type": "string"},
        "steps": {"type": "array", "minItems": 1, "maxItems": MAX_RESPONSE_STEPS,
                  "items": _object({
                      "action": {"anyOf": actions},
                      "when": _object({"last_status": {"type": "string", "enum": ["any"]},
                                       "object_held": {"type": "null"},
                                       "object_not_held": {"type": "null"}}),
                      "on_failure": {"type": "string", "enum": ["replan"]},
                  })},
    })


def _source_identity(clip_id, source_index_record):
    if type(clip_id) is not int or clip_id not in SUPPORTED:
        raise ValueError("Only exact eligible grab IDs in the source registry are supported by this protocol")
    if not isinstance(source_index_record, dict):
        raise ValueError("Provide the exact motion_player/index.json sample record")
    required = {"number", "dataset", "sample_id", "key", "action", "user_id"}
    if not required <= set(source_index_record) or set(source_index_record)-required-{"playback"}:
        raise ValueError("Only source index identity metadata and optional playback metadata are accepted")
    expected = SUPPORTED[clip_id]
    if type(source_index_record["number"]) is not int or source_index_record["number"] != clip_id:
        raise ValueError("Source index number does not match the requested clip")
    for field in ("dataset", "sample_id", "user_id", "action"):
        if type(source_index_record[field]) is not str or source_index_record[field] != expected[field]:
            raise ValueError("Source index " + field + " does not match the exact supported sample")
    if source_index_record["key"] != "arctic/" + expected["sample_id"]:
        raise ValueError("Source index key does not match its dataset/sample identity")
    # Never serialize playback paths, future trajectories, images, or other source
    # resources into the model request. Identity is not an inferred preference.
    return {"clip_id": clip_id, "dataset": expected["dataset"], "sample_id": expected["sample_id"],
            "user_id": expected["user_id"], "semantic_action": expected["action"]}


def build_task(clip_id, source_index_record, frozen_contract_sha256, *, workspace_limit_m,
               max_decisions, max_actions, max_sim_seconds, motor_capabilities=None):
    """Build the explicit task contract, not an executable environment.

    The caller must obtain source_index_record from its frozen index and bind
    frozen_contract_sha256 to the independently reviewed scene/controls/schema,
    measurements, unchanged checker and runtime before any model request. This
    pure helper cannot authenticate that freeze, nor certify physical readiness.
    The dispatcher must verify that the actual frozen original checker config
    has require_lift=false before using these nonlifting task semantics.
    """
    identity = _source_identity(clip_id, source_index_record)
    if not isinstance(frozen_contract_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", frozen_contract_sha256):
        raise ValueError("A lowercase SHA-256 of the explicitly frozen execution contract is required")
    limit = _workspace(workspace_limit_m)
    for name, value in (("max_decisions", max_decisions), ("max_actions", max_actions)):
        ceiling = MAX_DECISIONS if name == "max_decisions" else MAX_ACTIONS
        if type(value) is not int or not 0 < value <= ceiling:
            raise ValueError(name + " must be an explicit positive integer within the existing bounded protocol ceiling")
    if not _number(max_sim_seconds) or not 0 < max_sim_seconds <= MAX_SIM_SECONDS:
        raise ValueError("max_sim_seconds must be explicit, positive, finite and at most 180 seconds")
    goals = checker_goals(ROOT, clip_id)
    if goals.get("sample") != {"dataset": "arctic", "sample_id": identity["sample_id"]} or goals.get("task_rules", {}).get("require_lift") is not False:
        raise ValueError("Validated original checker goals do not match this nonlifting source task")
    skills = {
        "move_fixture": ("Set absolute XYZ carriage motor displacements in meters from the reset mount frame, "
                         "within the declared workspace; duration_s is 1–5 seconds. This commands robot motors, "
                         "never an object pose. Only carriage targets change; existing finger motor targets remain applied. "
                         "The environment must enforce measured postconditions."),
        "open_hand": ("Apply the fixed reviewed finger targets in observation.robot.skill_motor_targets.open_hand "
                      "over duration_s (1–5 seconds), retaining current carriage targets."),
        "close_hand": ("Apply the fixed reviewed finger targets in observation.robot.skill_motor_targets.close_hand "
                       "over duration_s (1–5 seconds), retaining current carriage targets. These fixed targets are "
                       "independent of the currently measured or commanded open-hand positions. A successful skill "
                       "postcondition does not grant task success; the original measured checker remains authoritative."),
        "hold": "Maintain current robot motor targets while real physics advances for duration_s (0.1–5 seconds).",
        "observe": "Read fresh measured state; it does not authorize or perform object manipulation.",
        "done": ("Stop additional manipulation and settle current motor targets. It ends the policy, not the task "
                 "checker; the separately evaluated measured state determines success or failure."),
    }
    capabilities = None if motor_capabilities is None else validate_motor_capabilities(motor_capabilities)
    if capabilities is not None:
        if capabilities["wrist_enabled"]:
            skills["rotate_wrist"] = ("Set the three absolute authored wrist motor joint angles angles_xyz_rad "
                "within [-pi,pi], using the disclosed wrist_rotation_order; duration_s is1–5seconds. "
                "These are serial robot joint coordinates, not a world object orientation or a relative rotation. "
                "Existing carriage and finger motor targets persist; actual measured tracking must be checked.")
        skills["command_hand_joints"] = ("Set an explicit partial list joints of unique native right-hand joint/position_rad "
            "targets within the disclosed original joint limits and [-pi,pi]; duration_s is1–5seconds. "
            "Unknown/duplicate names, nonfinite targets and limit violations are rejected without clipping. "
            "Unmentioned finger targets and all carriage/wrist targets persist. No object joint may be commanded.")
    obj = SUPPORTED[clip_id]["object_name"]
    task = {
        "key": f"v2d_clip{clip_id}_authored_grasp", "clip_id": clip_id,
        "instruction": (f"Acquire and physically hold the {obj} stably with the mounted robot hand. "
                        "Under the original require_lift=false criterion, table-supported stable contact acquisition "
                        "is permitted when all unchanged measured grasp checks pass. Lifting is optional. "
                        "This prospective authored trial additionally requires the disclosed fixed-pair physical "
                        "quality checks on both declared hand contacts; they do not replace the original checker. "
                        "The object must remain passive and move only through physical contact. "
                        "The unchanged measured grasp checker determines the task outcome."),
        "scope": SCOPE, "protocol_status": STATUS, "task_semantics_version": TASK_SEMANTICS_VERSION,
        "success_criteria": goals,
        "additional_physical_quality_criteria": copy.deepcopy(QUALITY_CONTRACT),
        "motor_capabilities": capabilities,
        "task_success_scope": {
            "original_checker": "stable_grasp", "require_lift": False,
            "table_supported_stable_acquisition_permitted": True,
            "condition": ("All unchanged contact acquisition, force, control-source, relative translation/rotation, "
                          "slip and measured hold-window requirements must pass. Lifting is optional and cannot "
                          "substitute for these requirements."),
            "skill_postcondition_grants_task_success": False,
        },
        "source_identity": identity, "frozen_contract_sha256": frozen_contract_sha256,
        "persona": {"id": None, "explicit_persona": {}, "status": "NOT_VALIDATED"},
        "source_persona_outcome": "NOT_VALIDATED", "designed_persona_outcome": "N/A",
        "allowed_skills": list(skills), "skill_interface": skills,
        "workspace": {"limit_m_per_axis": limit,
                      "offset_xyz_m_semantics": "absolute XYZ carriage displacements from the reset mount frame"},
        "execution_contract": {
            "robot_control": "motor targets only; no direct state injection or object attachments",
            "object_control": "passive dynamic contact only; no object pose/velocity/force/drive commands",
            "postconditions": "Use actual measured feedback. A failed skill discards the remaining plan and requires replanning.",
            "persistent_motor_commands": ("Motor targets persist until explicitly changed. move_fixture retains finger "
                "targets; open_hand and close_hand retain carriage targets. A failed skill does not roll back motor "
                "targets or actual physical state; an unmet carriage target may remain applied during a later finger skill or hold."),
            "fixed_primitive_effects": ("Every observation supplies robot.skill_motor_targets.open_hand and close_hand. "
                "These are the fixed reviewed finger targets, not object targets, future source motion or an approach plan. "
                "Use actual joint/body readback and current motor targets to distinguish commanded from achieved state."),
            "checker_binding": ("success_criteria preserves the exact original numeric rule template and config hash. "
                "The execution environment binds it to this prepared scene's declared sensor entity. Active contacts "
                "on another object part do not substitute for that fixed measured success binding."),
            "terminal": "done does not grant success; task, physics and persona remain separate judgments",
            "input_limit": "Measured current state and declared skill capabilities only; no future source trajectory or winning action sequence",
            "readiness": "This protocol definition does not validate a physical controller or broker rollout",
        },
        "budget": {"max_decisions": max_decisions, "max_actions": max_actions,
                   "max_sim_seconds": float(max_sim_seconds)},
    }
    if clip_id in USE_IDS:
        from arctic_use_subaction_b05 import task_overrides
        task.update(task_overrides(clip_id, obj, goals))
        task["execution_contract"]["checker_binding"] = ("success_criteria is the frozen authored subaction contract and its "
            "config hash. It is scored on the measured hinge, hand-on-moving-part contact and base state of the whole trace.")
    return task


__all__ = ["STATUS", "SCOPE", "TASK_SEMANTICS_VERSION", "SUPPORTED", "response_schema", "build_task",
           "AutonomousPlanner", "run_loop", "validate_response"]
