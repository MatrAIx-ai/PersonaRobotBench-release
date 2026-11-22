"""Optional NEW authored hinge-cycle contract; not original ARCTIC use semantics.

No numerical criteria are supplied by default. A reviewer/experiment author must
explicitly define and justify thresholds using independent object-joint limits,
then freeze the contract before model evaluation. A passing closed/open/closed
exercise does not certify dispensing ketchup, typing, brewing, full video
reconstruction, or the source participant's persona. Existing grab rules are
never modified or replaced.

This CPU checker reads measured passive-object joint angle/velocity and actual
hand-to-moving-part contact telemetry. It does not implement an Isaac exporter,
sensor, robot controller, or model interface. Frozen-contract and trace labels
cannot authenticate themselves: a separate execution/provenance audit must prove
the frozen hash was used before model requests and bind raw sensor/control logs.
"""
from __future__ import annotations

import argparse
import copy
import datetime
import json
from pathlib import Path

from arctic_grasp_measurements import (
    ContractIssue, _binding, _digest, _fail, _measurement, _number, _provenance, _text,
)

CONTRACT_SCHEMA = "arctic.authored_articulation_cycle/1"
TRACE_SCHEMA = "arctic.dynamic_articulation_telemetry/1"
FROZEN_SCHEMA = "arctic.frozen_articulation_cycle/1"
SCOPE = "authored_closed_open_closed_object_joint_exercise_not_source_use_semantics"


def validate_contract(contract):
    if not isinstance(contract, dict) or contract.get("schema_version") != CONTRACT_SCHEMA:
        _fail("CONTRACT_SCHEMA", "contract", "An explicit authored-cycle contract is required")
    if contract.get("scope") != SCOPE:
        _fail("CONTRACT_SCOPE", "scope", "Original source-use success must not be claimed")
    sample = contract.get("sample")
    if not isinstance(sample, dict) or sample.get("dataset") != "arctic" or not _text(sample.get("sample_id")):
        _fail("CONTRACT_IDENTITY", "sample", "Exact ARCTIC sample identity is required")
    if (not isinstance(contract.get("object_name"), str)
            or contract["object_name"] not in {"box", "laptop", "ketchup", "capsulemachine"}):
        _fail("CONTRACT_OBJECT", "object_name", "Unsupported object family")
    if contract.get("sequence") != ["closed", "open", "closed"]:
        _fail("CONTRACT_SEQUENCE", "sequence", "This optional contract is one explicit closed/open/closed cycle")
    binding = contract.get("binding")
    _binding(binding)
    for key in ("joint_path", "moving_body"):
        if not _text(binding.get(key)):
            _fail("CONTRACT_BINDING", "binding." + key, "Explicit passive joint/moving-part body IDs are required")
    if binding["moving_body"] in (binding["hand_body"], binding["support_body"]):
        _fail("CONTRACT_BINDING", "binding.moving_body", "Moving object part cannot be the hand or support")
    limits = contract.get("independent_joint_limits")
    if not isinstance(limits, dict):
        _fail("CONTRACT_LIMITS", "independent_joint_limits", "Independent asset limits are required")
    for key in ("lower_rad", "upper_rad"):
        if not _number(limits.get(key)):
            _fail("CONTRACT_LIMITS", "independent_joint_limits." + key, "Finite radian limits are required")
    if limits["lower_rad"] >= limits["upper_rad"]:
        _fail("CONTRACT_LIMITS", "independent_joint_limits", "A nonempty revolute-joint range is required")
    sha = limits.get("asset_sha256")
    if (not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha)
            or not _text(limits.get("asset_path")) or not _text(limits.get("joint_name"))
            or limits.get("basis") != "independent_object_asset_limits_not_query_motion"):
        _fail("CONTRACT_LIMIT_PROVENANCE", "independent_joint_limits", "Bind limits to the independent asset and joint")
    criteria = contract.get("criteria")
    required = {"closed_max_rad", "open_min_rad", "hold_s", "max_gap_s",
                "max_rest_velocity_rad_s", "min_transition_contact_force_N",
                "joint_limit_tolerance_rad"}
    if not isinstance(criteria, dict) or set(criteria) != required or not all(_number(v) for v in criteria.values()):
        _fail("CONTRACT_CRITERIA", "criteria", "Every numerical criterion must be explicitly supplied, with no defaults")
    if not (limits["lower_rad"] <= criteria["closed_max_rad"] < criteria["open_min_rad"] <= limits["upper_rad"]):
        _fail("CONTRACT_CRITERIA", "criteria", "Closed/open thresholds must be disjoint within independent joint limits")
    if (criteria["hold_s"] <= 0 or criteria["max_gap_s"] <= 0
            or criteria["max_gap_s"] > criteria["hold_s"]
            or criteria["max_rest_velocity_rad_s"] < 0
            or criteria["min_transition_contact_force_N"] <= 0
            or criteria["joint_limit_tolerance_rad"] < 0):
        _fail("CONTRACT_CRITERIA", "criteria", "Duration/gap/contact thresholds must be physically meaningful")
    for key in ("criteria_rationale", "embodiment_description"):
        if not _text(contract.get(key)):
            _fail("CONTRACT_RATIONALE", key, "Explicit criteria rationale and embodiment scope are required")
    assumptions = contract.get("fixture_assumptions")
    if not isinstance(assumptions, list) or not assumptions or not all(_text(v) for v in assumptions):
        _fail("CONTRACT_ASSUMPTIONS", "fixture_assumptions", "Declare authored mounting/workholding/simplification assumptions")
    _digest(contract)
    return copy.deepcopy(contract)


def freeze_contract(contract, path):
    """Persist an immutable fresh snapshot; this does not certify trial chronology."""
    contract = validate_contract(contract)
    frozen = {"schema_version": FROZEN_SCHEMA, "contract": contract,
              "contract_sha256": _digest(contract),
              "frozen_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "chronology_requires_independent_model_receipt_audit": True}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(frozen, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    return frozen


def score_cycle(frozen, telemetry, mode="strict"):
    """Score only this authored exercise; never call replay a physical success."""
    result = {"authored_cycle_outcome": "NOT_EVALUABLE", "scope": SCOPE, "issues": [],
              "source_use_semantics_outcome": "NOT_VALIDATED",
              "source_persona_outcome": "N/A_NOT_VALIDATED",
              "physical_execution_authenticity": "REQUIRES_INDEPENDENT_AUDIT"}
    try:
        if mode not in ("strict", "preview"):
            _fail("MODE", "mode", "Use strict or preview")
        if not isinstance(frozen, dict) or frozen.get("schema_version") != FROZEN_SCHEMA:
            _fail("UNFROZEN_CONTRACT", "contract", "Freeze an explicit contract before any model trial")
        contract = validate_contract(frozen.get("contract"))
        digest = _digest(contract)
        if frozen.get("contract_sha256") != digest or not _text(frozen.get("frozen_utc")):
            _fail("FROZEN_CONTRACT_CHANGED", "contract", "Frozen contract hash/time is missing or changed")
        if not isinstance(telemetry, dict):
            _fail("TELEMETRY", "telemetry", "An actual measured trace is required")
        provenance = _provenance(telemetry, TRACE_SCHEMA)
        if mode == "strict" and provenance["kind"] != "robot_execution":
            _fail("SYNTHETIC_NOT_BENCHMARK", "provenance.kind", "Synthetic contract fixtures require preview")
        if telemetry.get("contract_sha256") != digest or telemetry.get("sample") != contract["sample"]:
            _fail("TRACE_BINDING", "contract_sha256/sample", "The trace must bind this frozen contract and sample")
        control = telemetry["control"]
        if control.get("object_joint_actuation") != "passive" or control.get("object_joint_motor_enabled") is not False:
            _fail("OBJECT_JOINT_ACTUATED", "control", "The hand must move a passive object joint through contact")
        frames = telemetry.get("frames")
        if not isinstance(frames, list) or len(frames) < 2:
            _fail("MISSING_FRAMES", "frames", "A complete measured execution trace is required")
        binding, criteria, limits = (contract[k] for k in ("binding", "criteria", "independent_joint_limits"))
        samples = []
        for i, frame in enumerate(frames):
            field = "frames[%d]" % i
            if not isinstance(frame, dict) or not _number(frame.get("t")) or frame["t"] < 0:
                _fail("TIMESTAMP", field, "Finite measured nonnegative timestamps are required")
            angle = _measurement(frame, "object_joint_angle", "rad", "joint_state_readback",
                                 binding["joint_path"], provenance["kind"], field)
            velocity = _measurement(frame, "object_joint_velocity", "rad/s", "joint_velocity_readback",
                                    binding["joint_path"], provenance["kind"], field)
            force = _measurement(frame, "hand_contact_force", "N", "contact_report",
                                 binding["entity_id"], provenance["kind"], field,
                                 [binding["hand_body"], binding["moving_body"]])
            source = _measurement(frame, "object_control_source", "1", "control_audit",
                                  binding["object_body"], provenance["kind"], field)
            if any(v.get("valid") is not True or v.get("value") is None for v in (angle, velocity, force, source)):
                _fail("INVALID_OBSERVATION", field, "Missing/invalid sensors cannot be filled from the reference")
            if not all(_number(v["value"]) for v in (angle, velocity, force)) or force["value"] < 0:
                _fail("MEASUREMENT_TYPE", field, "Measured angles, velocities and nonnegative contact forces must be finite")
            if source["value"] != "contact_dynamics":
                _fail("NON_DYNAMIC_CONTROL", field, "Externally prescribed object states are not physical execution")
            samples.append((frame["t"], angle["value"], velocity["value"], force["value"]))
        times = [x[0] for x in samples]
        if any(b <= a for a, b in zip(times, times[1:])):
            _fail("TIMESTAMP_ORDER", "frames", "The adapter does not sort, resample or duplicate timestamps")
        if max(b-a for a, b in zip(times, times[1:])) > criteria["max_gap_s"] + 1e-9:
            _fail("OBSERVATION_GAP", "frames", "Trace contains an excessive unobserved interval")
        lower, upper, tolerance = limits["lower_rad"], limits["upper_rad"], criteria["joint_limit_tolerance_rad"]
        limits_ok = all(lower-tolerance <= angle <= upper+tolerance for _, angle, _, _ in samples)
        stages, start, transition_force = [], None, 0.
        for index, (t, angle, velocity, force) in enumerate(samples):
            if len(stages) == 3:
                break
            phase = contract["sequence"][len(stages)]
            moving = (abs(velocity) > criteria["max_rest_velocity_rad_s"]
                      or (index > 0 and abs(angle-samples[index-1][1]) > 1e-9))
            if stages and moving:
                transition_force = max(transition_force, force)
            in_range = (angle <= criteria["closed_max_rad"] if phase == "closed"
                        else angle >= criteria["open_min_rad"])
            if in_range and abs(velocity) <= criteria["max_rest_velocity_rad_s"]:
                if start is None:
                    start = (index, t)
                if t-start[1] + 1e-9 >= criteria["hold_s"]:
                    stages.append({"phase": phase, "start_s": start[1], "end_s": t,
                                   "hold_s": t-start[1],
                                   "transition_contact_force_max_N": transition_force if len(stages) else None})
                    start, transition_force = None, 0.
            else:
                start = None
        complete = len(stages) == 3
        contact_ok = complete and all(s["transition_contact_force_max_N"] >= criteria["min_transition_contact_force_N"]
                                      for s in stages[1:])
        terminal = []
        for sample in reversed(samples):
            if (sample[1] > criteria["closed_max_rad"]
                    or abs(sample[2]) > criteria["max_rest_velocity_rad_s"]):
                break
            terminal.append(sample)
        terminal_hold = terminal[0][0]-terminal[-1][0] if terminal else 0.
        checks = {"all_observed_angles_within_independent_joint_limits": limits_ok,
                  "ordered_closed_open_closed_with_observed_holds": complete,
                  "measured_hand_contact_on_both_transitions": contact_ok,
                  "terminal_closed_rest_observed": bool(terminal) and terminal_hold+1e-9 >= criteria["hold_s"]}
        result.update(authored_cycle_outcome="PASS" if all(checks.values()) else "FAIL",
                      checks=checks, stages=stages, contract_sha256=digest,
                      source_telemetry_sha256=_digest(telemetry), provenance=provenance,
                      metrics={"observed_min_rad": min(s[1] for s in samples),
                               "observed_max_rad": max(s[1] for s in samples),
                               "measured_duration_s": times[-1]-times[0], "frames": len(samples),
                               "terminal_closed_hold_s": terminal_hold},
                      note="Authored contract outcome only; not source-use, source-persona, full reconstruction or authenticated physics success.")
    except ContractIssue as exc:
        result["issues"].append({"code": exc.code, "field": exc.field, "message": str(exc)})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze")
    freeze.add_argument("--contract", type=Path, required=True)
    freeze.add_argument("--out", type=Path, required=True)
    score = commands.add_parser("score")
    score.add_argument("--frozen-contract", type=Path, required=True)
    score.add_argument("--telemetry", type=Path, required=True)
    score.add_argument("--out", type=Path, required=True)
    score.add_argument("--mode", choices=("strict", "preview"), default="strict")
    args = parser.parse_args()
    read = lambda path: json.loads(path.read_text())
    if args.command == "freeze":
        result = freeze_contract(read(args.contract), args.out)
        print(json.dumps({"contract_sha256": result["contract_sha256"], "out": str(args.out)}))
        return 0
    result = score_cycle(read(args.frozen_contract), read(args.telemetry), args.mode)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"authored_cycle_outcome": result["authored_cycle_outcome"], "out": str(args.out)}))
    return 0 if result["authored_cycle_outcome"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
