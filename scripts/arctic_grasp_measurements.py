"""Fail-closed ARCTIC grasp telemetry binding for the existing stable-grasp rules.

This is a CPU measurement-contract adapter, not an Isaac sensor implementation.
It cannot authenticate a producer merely from its self-declared JSON metadata.
An execution audit must independently bind the trace to the frozen simulator
driver, actual motor commands, contact reports and broker receipts before any
robot/model result can be claimed. No historical replay is upgraded here.

Input schema ``arctic.dynamic_grasp_telemetry/1`` uses ``initial`` and an explicit
``final_window`` of measured frames. Each frame has ``t`` and ``measurements``.
Two pose signals, ``hand_pose_world`` and ``object_pose_world``, contain
``position_m`` and ``quaternion_wxyz`` (unit ``pose``; origin
``rigid_body_readback``). Contact force/slip and support signals must be exported
by actual simulator sensors/geometry, never inferred from hand-object distance.
Every input signal retains source/validity; missing measurements stay missing.

The binding supplies one logical ``entity_id`` and exact ``hand_body``,
``object_body`` and ``support_body`` paths. Pair measurements must name their
actual ``body_pair``. V2 can declare ``support_object_bodies`` for a complete
multi-part support group. Grasp force/slip/pose still bind one fixed object
part. Support force sums nonnegative per-part force magnitudes; clearance takes
the minimum per-part geometry value. Ordered component body pairs and validity
are mandatory; the aggregate values are independently recomputed.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "arctic.dynamic_grasp_telemetry/1"
SCHEMA_V2 = "arctic.dynamic_grasp_telemetry/2"
SIGNALS = {
    "hand_contact_force": ("N", "contact_report", "hand_object"),
    "contact_slip_speed": ("m/s", "contact_kinematics", "hand_object"),
    "support_clearance": ("m", "whole_object_support_geometry", "object_support"),
    "support_contact_force": ("N", "contact_report", "object_support"),
    "object_control_source": ("1", "control_audit", "object"),
}
REQUIRED_SIGNALS = set(SIGNALS) | {
    "hand_object_translation_drift", "hand_object_rotation_drift"
}


class ContractIssue(ValueError):
    def __init__(self, code, field, message):
        super().__init__(message)
        self.code, self.field = code, field


def _fail(code, field, message):
    raise ContractIssue(code, field, message)


def _number(value):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _digest(value):
    try:
        payload = json.dumps(value, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False, allow_nan=False).encode()
    except (TypeError, ValueError):
        _fail("NONFINITE_TELEMETRY", "telemetry", "Telemetry must contain finite JSON values")
    return hashlib.sha256(payload).hexdigest()


def _binding(binding):
    if not isinstance(binding, dict):
        _fail("BINDING", "binding", "Explicit body binding is required")
    for key in ("entity_id", "hand_body", "object_body", "support_body"):
        if not _text(binding.get(key)) or binding[key] == "_unassigned":
            _fail("BINDING", "binding." + key, "A real, nonempty entity/body ID is required")
    if len({binding[k] for k in ("hand_body", "object_body", "support_body")}) != 3:
        _fail("BINDING", "binding", "Hand, object and support must be distinct bodies")
    if "support_object_bodies" in binding:
        parts = binding["support_object_bodies"]
        if (not isinstance(parts, list) or len(parts) < 2
                or not all(_text(p) and p.startswith("/") for p in parts)
                or len(set(parts)) != len(parts) or binding["object_body"] not in parts
                or binding["hand_body"] in parts or binding["support_body"] in parts):
            _fail("SUPPORT_BINDING", "binding.support_object_bodies",
                  "Declare unique actual object parts, including the fixed grasped part and excluding hand/support")


def bind_config(config, binding):
    """Bind the seven existing signals without editing any parameter or original."""
    _binding(binding)
    if (not isinstance(config, dict) or not isinstance(config.get("sample"), dict)
            or config["sample"].get("dataset") != "arctic"
            or config.get("task_group_id") not in {
                "box_grab", "capsulemachine_grab", "ketchup_grab", "laptop_grab"}):
        _fail("UNSUPPORTED_TASK", "config", "Only existing ARCTIC grab contracts are supported")
    targets = config.get("target_rules")
    if not isinstance(targets, dict) or len(targets) != 1:
        _fail("TARGET_BINDING", "target_rules", "Exactly one grasp relation is required")
    entity, rules = next(iter(targets.items()))
    if (entity not in ("_unassigned", binding["entity_id"])
            or not isinstance(rules, dict) or set(rules) != REQUIRED_SIGNALS):
        _fail("TARGET_BINDING", "target_rules", "Unexpected target or stable-grasp signal set")
    result = copy.deepcopy(config)
    result["target_rules"] = {binding["entity_id"]: copy.deepcopy(rules)}
    return result


def _qmul(a, b):
    w, x, y, z = a
    v, p, q, r = b
    return (w*v-x*p-y*q-z*r, w*p+x*v+y*r-z*q,
            w*q-x*r+y*v+z*p, w*r+x*q-y*p+z*v)


def _conjugate(q):
    return q[0], -q[1], -q[2], -q[3]


def _rotate(q, p):
    return _qmul(_qmul(q, (0., *p)), _conjugate(q))[1:]


def _pose(measurement, field):
    value = measurement.get("value")
    if not isinstance(value, dict):
        _fail("POSE", field, "A measured world pose is required")
    p, q = value.get("position_m"), value.get("quaternion_wxyz")
    if (not isinstance(p, list) or len(p) != 3 or not all(_number(v) for v in p)
            or not isinstance(q, list) or len(q) != 4 or not all(_number(v) for v in q)):
        _fail("POSE", field, "Pose must contain finite position and WXYZ quaternion arrays")
    norm = math.sqrt(sum(v*v for v in q))
    if abs(norm - 1.) > .001:
        _fail("POSE", field, "Measured quaternion must already be unit length")
    return p, tuple(v/norm for v in q)


def _relative(hand, obj):
    hp, hq = hand
    op, oq = obj
    return (_rotate(_conjugate(hq), tuple(a-b for a, b in zip(op, hp))),
            _qmul(_conjugate(hq), oq))


def _measurement(frame, key, unit, origin, entity, kind, field, body_pair=None):
    measurements = frame.get("measurements")
    if not isinstance(measurements, dict) or key not in measurements:
        _fail("MISSING_SIGNAL", field + "." + key, "Missing measured signal: " + key)
    value = measurements[key]
    if not isinstance(value, dict):
        _fail("SIGNAL_SHAPE", field + "." + key, "Measurement must be an object")
    if type(value.get("valid")) is not bool:
        _fail("VALIDITY", field + "." + key, "Measurement validity must be an explicit boolean")
    if (value.get("unit") != unit or value.get("entity_id") != entity
            or value.get("origin") != origin):
        _fail("SIGNAL_BINDING", field + "." + key,
              "Signal unit, origin or entity does not match the explicit body binding")
    allowed = {"fixture"} if kind == "synthetic_fixture" else {"simulator_state", "sensor"}
    if not isinstance(value.get("source"), str) or value["source"] not in allowed:
        _fail("SIGNAL_SOURCE", field + "." + key, "Unsupported measurement provenance")
    if body_pair is not None:
        pair = value.get("body_pair")
        if (not isinstance(pair, list) or len(pair) != 2
                or not all(_text(item) for item in pair) or set(pair) != set(body_pair)):
            _fail("CONTACT_BINDING", field + "." + key,
                  "The measured body pair does not match the declared contact/support relation")
    return copy.deepcopy(value)


def _support_parts(binding, key, components, kind, field):
    _binding(binding)
    parts = binding.get("support_object_bodies")
    if not parts or key not in ("support_contact_force", "support_clearance"):
        _fail("SUPPORT_BINDING", field, "Explicit multi-part support binding and support signal are required")
    if not isinstance(components, list) or len(components) != len(parts):
        _fail("SUPPORT_COMPONENTS", field, "Every declared object part requires exactly one support component")
    unit, origin = ("N", "contact_report") if key == "support_contact_force" else ("m", "part_support_geometry")
    values, validated = [], []
    for i, (body, component) in enumerate(zip(parts, components)):
        value = _measurement({"measurements": {key: component}}, key, unit, origin, body, kind,
                             field+".components[%d]" % i, [body, binding["support_body"]])
        if (value.get("body_pair") != [body, binding["support_body"]]
                or any(k in value for k in ("body_pairs", "components", "aggregation"))):
            _fail("SUPPORT_COMPONENT_BINDING", field, "Support components must be flat ordered actual part/support pairs")
        number = value.get("value")
        if (number is not None and (not _number(number) or (key == "support_contact_force" and number < 0))
                or (value["valid"] and number is None)):
            _fail("SUPPORT_COMPONENT_VALUE", field, "Measured force magnitudes must be nonnegative; valid components need finite values")
        values.append(number)
        validated.append(value)
    if len({v["source"] for v in validated}) != 1:
        _fail("SUPPORT_COMPONENT_SOURCE", field, "Support components must have consistent measured provenance")
    try:
        aggregate = None if any(v is None for v in values) else (math.fsum(values) if key == "support_contact_force" else min(values))
    except OverflowError:
        _fail("SUPPORT_AGGREGATE_VALUE", field, "Support aggregation overflowed finite measured values")
    if aggregate is not None and not _number(aggregate):
        _fail("SUPPORT_AGGREGATE_VALUE", field, "Support aggregation must remain finite")
    return validated, aggregate, all(v["valid"] and v.get("value") is not None for v in validated)


def aggregate_support_measurement(binding, key, components, kind="robot_execution"):
    """Construct v2 support metadata from actual components, never fake zeros.

    The producer still owns measurement authenticity. Invalid numeric values
    are retained with false validity; any missing value keeps the aggregate
    missing. Grasp-contact aggregation is deliberately not offered.
    """
    if kind not in ("robot_execution", "synthetic_fixture"):
        _fail("SUPPORT_PROVENANCE", key, "Use actual robot execution or explicitly synthetic contract fixtures")
    validated, value, valid = _support_parts(binding, key, components, kind, key)
    unit, origin, _ = SIGNALS[key]
    return {"value": value, "unit": unit, "origin": origin, "entity_id": binding["entity_id"],
            "source": validated[0]["source"], "valid": valid,
            "body_pairs": [[body, binding["support_body"]] for body in binding["support_object_bodies"]],
            "components": validated,
            "aggregation": "sum_nonnegative_force_magnitudes" if key == "support_contact_force" else "minimum_part_clearance"}


def _support_measurement(frame, key, binding, kind, field):
    unit, origin, _ = SIGNALS[key]
    value = _measurement(frame, key, unit, origin, binding["entity_id"], kind, field)
    expected_pairs = [[body, binding["support_body"]] for body in binding["support_object_bodies"]]
    if "body_pair" in value or value.get("body_pairs") != expected_pairs:
        _fail("SUPPORT_AGGREGATE_BINDING", field+"."+key, "Aggregate support must name every actual part/support pair, not relabel a single part")
    components, expected, valid = _support_parts(binding, key, value.get("components"), kind, field+"."+key)
    operation = "sum_nonnegative_force_magnitudes" if key == "support_contact_force" else "minimum_part_clearance"
    if (value.get("aggregation") != operation or value["source"] != components[0]["source"]
            or value["valid"] is not valid
            or (expected is None and value.get("value") is not None)
            or (expected is not None and (not _number(value.get("value")) or value["value"] != expected))):
        _fail("SUPPORT_AGGREGATE_VALUE", field+"."+key,
              "Support aggregate/value/validity must exactly match all declared components")
    return value


def _provenance(telemetry, schema=SCHEMA):
    if telemetry.get("schema_version") != schema:
        _fail("SCHEMA", "schema_version", "Unsupported dynamic-grasp telemetry schema")
    p = telemetry.get("provenance")
    if not isinstance(p, dict) or not all(_text(p.get(k)) for k in ("kind", "run_id", "producer", "clock")):
        _fail("PROVENANCE", "provenance", "Complete trace provenance is required")
    if p["kind"] not in ("robot_execution", "synthetic_fixture"):
        _fail("NOT_EXECUTION_EVIDENCE", "provenance.kind", "Replay/reconstruction is not dynamic grasp evidence")
    if p["clock"] != "measured":
        _fail("UNVERIFIED_CLOCK", "provenance.clock", "Measured execution timestamps are required")
    control = telemetry.get("control")
    required = {"actuation": "joint_motor_targets", "object_motion": "dynamic_contact",
                "direct_state_writes": False, "teleportation": False,
                "kinematic_state_replay": False, "object_kinematic": False}
    if not isinstance(control, dict) or any(
            type(control.get(k)) is not type(v) or control.get(k) != v for k, v in required.items()):
        _fail("NON_DYNAMIC_CONTROL", "control", "Motor-driven dynamic contact without state injection is required")
    return copy.deepcopy(p)


def build_checker_inputs(config, telemetry, binding):
    """Return bound data or NOT_EVALUABLE; READY never means task/physics PASS.

    The completion window must be chosen explicitly by the producer's frozen
    protocol. This adapter neither searches for a passing window nor resamples,
    fills gaps, changes timestamps or upgrades synthetic provenance.
    """
    result = {"status": "NOT_EVALUABLE", "issues": [],
              "scope": "measurement_contract_only_not_physical_or_model_validation"}
    try:
        bound = bind_config(config, binding)
        if not isinstance(telemetry, dict):
            _fail("TELEMETRY", "telemetry", "A telemetry object is required")
        multi_support = "support_object_bodies" in binding
        expected_schema = SCHEMA_V2 if multi_support else SCHEMA
        provenance = _provenance(telemetry, expected_schema)
        if telemetry.get("sample") != config["sample"]:
            _fail("SAMPLE_MISMATCH", "sample", "Trace identity must exactly match the task configuration")
        initial, final = telemetry.get("initial"), telemetry.get("final_window")
        if not isinstance(initial, dict) or not isinstance(final, list) or len(final) < 2:
            _fail("MISSING_WINDOW", "initial/final_window", "Initial state and at least two final observations are required")
        times = [f.get("t") if isinstance(f, dict) else None for f in [initial, *final]]
        if (not all(_number(t) and t >= 0 for t in times)
                or any(b <= a for a, b in zip(times, times[1:]))):
            _fail("TIMESTAMP_ORDER", "initial/final_window", "Measured nonnegative timestamps must increase strictly")
        data = {"schema_version": "1.0", "sample": copy.deepcopy(telemetry["sample"]),
                "provenance": provenance, "initial": {"t": initial["t"], "measurements": {}},
                "final_window": [{"t": f["t"], "measurements": {}} for f in final]}
        result.update(bound_config=bound, checker_input=data,
                      source_telemetry_sha256=_digest(telemetry), binding=copy.deepcopy(binding))
        kind, entity = provenance["kind"], binding["entity_id"]
        # Acquisition force is measured before the completion window, never set
        # to zero by this adapter merely to manufacture a contact-force gain.
        initial_force = _measurement(initial, "hand_contact_force", "N", "contact_report",
                                     entity, kind, "initial", [binding["hand_body"], binding["object_body"]])
        if multi_support and any(k in initial_force for k in ("components", "body_pairs", "aggregation")):
            _fail("GRASP_AGGREGATION", "initial.hand_contact_force", "Acquisition baseline must stay on the single frozen hand/object pair")
        data["initial"]["measurements"]["hand_contact_force"] = initial_force
        poses = []
        for i, (frame, exported) in enumerate(zip(final, data["final_window"])):
            field = "final_window[%d]" % i
            for name, (unit, origin, relation) in SIGNALS.items():
                pair = ([binding["hand_body"], binding["object_body"]] if relation == "hand_object"
                        else [binding["object_body"], binding["support_body"]] if relation == "object_support" else None)
                physical_entity = binding["object_body"] if relation == "object" else entity
                value = (_support_measurement(frame, name, binding, kind, field) if multi_support and relation == "object_support"
                         else _measurement(frame, name, unit, origin, physical_entity, kind, field, pair))
                if multi_support and relation == "hand_object" and any(k in value for k in ("components", "body_pairs", "aggregation")):
                    _fail("GRASP_AGGREGATION", field+"."+name, "Grasp force/slip must stay on the single frozen hand/object pair")
                if name == "object_control_source" and value.get("value") not in (None, "contact_dynamics"):
                    _fail("NON_DYNAMIC_CONTROL", field + "." + name, "Externally prescribed object motion is not execution evidence")
                value["entity_id"] = entity
                exported["measurements"][name] = value
            hand = _measurement(frame, "hand_pose_world", "pose", "rigid_body_readback",
                                binding["hand_body"], kind, field)
            obj = _measurement(frame, "object_pose_world", "pose", "rigid_body_readback",
                               binding["object_body"], kind, field)
            if hand["source"] != obj["source"]:
                _fail("POSE_PROVENANCE", field, "The paired poses must use the same readback source")
            valid = hand["valid"] and obj["valid"] and hand.get("value") is not None and obj.get("value") is not None
            pose = _relative(_pose(hand, field), _pose(obj, field)) if valid else None
            if pose is not None and not all(_number(x) for part in pose for x in part):
                _fail("NONFINITE_POSE", field, "Relative measured pose arithmetic is nonfinite")
            poses.append((pose, valid, hand["source"]))
        baseline = poses[0][0]
        for exported, (pose, valid, source) in zip(data["final_window"], poses):
            valid = valid and baseline is not None
            translation = math.dist(pose[0], baseline[0]) if valid else None
            dot = abs(sum(a*b for a, b in zip(pose[1], baseline[1]))) if valid else None
            rotation = 2*math.acos(min(1., max(-1., dot))) if valid else None
            if valid and not all(_number(v) for v in (translation, rotation)):
                _fail("NONFINITE_POSE", "final_window", "Derived drift is nonfinite")
            for key, value, unit in [("hand_object_translation_drift", translation, "m"),
                                     ("hand_object_rotation_drift", rotation, "rad")]:
                exported["measurements"][key] = {"value": value, "unit": unit, "valid": bool(valid),
                                                  "source": source, "entity_id": entity,
                                                  "origin": "paired_rigid_body_readback"}
        if any(m.get("valid") is not True or m.get("value") is None
               for f in [data["initial"], *data["final_window"]] for m in f["measurements"].values()):
            _fail("INVALID_OBSERVATION", "measurements", "Unavailable/invalid measurements are preserved, not filled")
        result["status"] = "READY_FOR_CHECKER"
    except ContractIssue as exc:
        result["issues"].append({"code": exc.code, "field": exc.field, "message": str(exc)})
    return result


def evaluate(config, telemetry, binding, mode="strict"):
    """Run the unchanged upstream checker; CPU fixture PASS is not physical PASS."""
    result = build_checker_inputs(config, telemetry, binding)
    result["task_outcome"] = "NOT_EVALUABLE"
    if result["status"] != "READY_FOR_CHECKER":
        return result
    # The repository also has scripts/task_registry.py. Use a short-lived CPU
    # interpreter so a caller's module cache cannot substitute that unrelated
    # registry or alter the frozen checker's absolute imports.
    program = '''import inspect,json,sys
sys.path.insert(0,sys.argv[1])
from preprocessing.prepare import prepare_context
from preprocessing.validation import CannotEvaluate,InvalidInput
from rules import test_stable_grasp as rules
p=json.load(sys.stdin)
try:
    context=prepare_context(p['config'],p['measurements'],p['mode'])
    state=rules.prepare(context)
    checks=[]
    for name,fn in inspect.getmembers(rules,inspect.isfunction):
        if not name.startswith('test_'):continue
        try:fn(state);passed=True
        except AssertionError:passed=False
        checks.append({'name':name,'passed':passed})
    result={'task_outcome':'PASS' if checks and all(c['passed'] for c in checks) else 'FAIL','checks':checks}
except (CannotEvaluate,InvalidInput) as exc:
    result={'task_outcome':'NOT_EVALUABLE','issues':[{'code':exc.code,'fields':exc.fields,'message':exc.message}]}
print(json.dumps(result,allow_nan=False))
'''
    try:
        completed = subprocess.run([sys.executable, "-c", program, str(ROOT / "success_check")],
                                   input=json.dumps({"config": result["bound_config"],
                                                     "measurements": result["checker_input"], "mode": mode},
                                                    allow_nan=False),
                                   capture_output=True, text=True, timeout=30, check=True)
        scored = json.loads(completed.stdout)
        result.update(scored)
        if result["task_outcome"] == "NOT_EVALUABLE":
            result["status"] = "NOT_EVALUABLE"
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        result.update(status="NOT_EVALUABLE", task_outcome="NOT_EVALUABLE")
        result["issues"].append({"code": "UPSTREAM_CHECKER_UNAVAILABLE", "field": "checker",
                                  "message": type(exc).__name__ + ": upstream CPU checker could not complete"})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--telemetry", type=Path, required=True)
    parser.add_argument("--binding", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("strict", "preview"), default="strict")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must be a fresh path; earlier evidence is never overwritten")
    read = lambda path: json.loads(path.read_text())
    result = evaluate(read(args.config), read(args.telemetry), read(args.binding), args.mode)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also protects against a concurrent writer after preflight.
    with args.out.open("x") as output:
        json.dump(result, output, indent=2, ensure_ascii=False, allow_nan=False)
        output.write("\n")
    print(json.dumps({"status": result["status"], "task_outcome": result["task_outcome"], "out": str(args.out)}))
    return 0 if result["task_outcome"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
