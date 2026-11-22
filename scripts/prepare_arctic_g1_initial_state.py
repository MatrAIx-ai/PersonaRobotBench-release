"""Initial-state autonomous G1 candidates with retained source-motion conflicts.

The six admitted recordings have legal released first-frame object states and
later source hinge values outside the unchanged inherited native limits. New
motor episodes start from that exact first state. Their full-source replay
fidelity failure remains explicit; semantic and source-persona checks remain
unevaluated until independently implemented and calibrated.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
import json
import math
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import arctic_grab_registry as registry
import prepare_arctic_g1_candidate as runtime
import prepare_arctic_g1_sources as sources

ROOT = Path(__file__).resolve().parents[1]
VERSION = "arctic.g1_initial_state_candidate/1"
VALIDATION_SCOPE = "INITIAL_STATE_AUTONOMOUS"
IDS = (409, 420, 428, 430, 444, 451)
SAMPLES = {409: "s02/ketchup_use_01", 420: "s06/ketchup_use_01", 428: "s08/ketchup_use_01",
           430: "s09/ketchup_use_01", 444: "s06/ketchup_use_02", 451: "s07/ketchup_use_02"}
PINNED_SOURCES = {
 409: "0ef137e5438ac03ddeb7048f43cf33b7d91f597a3f276430c422d21db2eb7513",
 420: "d619dcb8ac84974b02ac48315c0c816729eb234cff51231e94355d181ab4d3c8",
 428: "b03a8d1b8549e715ba68b13d42fcb1cc2568b1963ddb5792c05a6980f02bba5c",
 430: "0e73417dfbcfa85eca0d64ac4d11d01f14cb2ce0bf75073cdbcaa3130f829506",
 444: "cc5ab4fcddf2fd2039c293c80dbb12251410122c8bd9d2e23a7a1d44d67d7785",
 451: "077cab02ca2aa7ec8201ce13e1e271774bd2ee18dacfa470f9bdf951386927da"}
PROGRESS = sources.PROGRESS
require, read, one = sources.require, sources.read, sources.one
build_native_source_scene = sources.build_native_source_scene
delivery_inventory = sources.delivery_inventory


def hinge_validation(angles, limits, source_sha256):
    require(isinstance(angles, list) and angles and all(registry._number(a) for a in angles),
            "Source hinge history must contain finite actual measurements")
    require(isinstance(limits, list) and len(limits) == 2 and all(registry._number(v) for v in limits)
            and limits[0] < limits[1], "Require unchanged finite native limits")
    low, high = limits
    initial_legal = low <= angles[0] <= high
    failures = [i for i, value in enumerate(angles)
                if value < low - registry.NUMERIC_ROUNDOFF_RAD or value > high + registry.NUMERIC_ROUNDOFF_RAD]
    return {"status": "FAIL_NATIVE_LIMITS" if failures else "PASS_NATIVE_LIMITS",
        "source_file_sha256": source_sha256, "initial_hinge_rad": angles[0],
        "limits_rad": list(limits), "initial_source_hinge_within_native_limits": initial_legal,
        "full_source_motion_within_native_limits": not failures,
        "frames": len(angles), "conflicting_frames": len(failures),
        "first_conflicting_frame0": failures[0] if failures else None,
        "min_hinge_rad": min(angles), "max_hinge_rad": max(angles),
        "source_arrays_modified": False, "native_limits_modified": False,
        "future_frame_roundoff_tolerance_rad": registry.NUMERIC_ROUNDOFF_RAD,
        "initial_state_tolerance_rad": 0.0,
        "scope": "Source replay fidelity; separate from the new autonomous task"}


def resolve(root, number):
    """Authenticate an exact initial-state task; retain full-motion defects separately."""
    root = Path(root).absolute()
    require(type(number) is int and number in IDS, "Only the six independently audited initial-state source IDs are admitted")
    progress = read(root / PROGRESS)
    claim = one(progress["samples"], "number", number)
    require(claim["exact_numeric_robot_trajectory"] == "RECOVERED_HASH_VERIFIED",
            "BLOCKED_MISSING_EXACT_FINAL_TRAJECTORY: no sample alias or replacement fit")
    index = one(read(root / "motion_player/index.json")["samples"], "number", number)
    for key in ("dataset", "sample_id", "user_id", "action"):
        require(index.get(key) == claim.get(key), "Progress/index source identity mismatch")
    require(index["dataset"] == "arctic" and index["key"] == "arctic/" + index["sample_id"] and
            index["sample_id"] == SAMPLES[number], "Wrong dataset/sample key")
    manifest = one(read(root / "manifests/arctic.json")["samples"], "sample_id", index["sample_id"])
    require(all(manifest.get(k) == index[k] for k in ("user_id", "action")), "Manifest source identity mismatch")
    intent, family = index["action"].split(" ", 1)
    require(intent in ("grab", "use") and family in registry.OBJECT_URDF_SHA256, "Unknown ARCTIC source action/object")
    record = one(read(root / "reports/internal_data_delivery/arctic_artifacts.json")["samples"], "sample_id", index["sample_id"])
    folder = registry._path(root, record["replay_directory"])
    inventory = delivery_inventory(root)

    def checked(path):
        relative = str(path.relative_to(root))
        require(relative in inventory, "Native file lacks independent delivery hash: " + relative)
        item = registry._record(path, inventory[relative]["sha256"])
        require(item["bytes"] == inventory[relative]["bytes"], "Native file byte length differs")
        return item

    receipt = folder / "replay_evidence.json"
    receipt_record = checked(receipt)
    evidence = read(receipt)
    expected = {"sample_id": index["sample_id"], "user_id": index["user_id"],
                "source_dataset": "arctic", "semantic_action": index["action"]}
    require(all(k not in evidence or evidence[k] == v for k, v in expected.items()) and
            evidence.get("object_name") == family, "Native replay receipt identity/object differs")
    sources = evidence.get("source_files")
    require(isinstance(sources, list) and len(sources) == 1, "Expected one exact final numerical source")
    relative = registry._historical_relative(sources[0]["path"], "data/v2d")
    sequence = "/sequence_id=dataset_" + index["sample_id"].replace("/", "_") + "/robot_name=sharpa_wave/"
    require(sequence in "/" + relative, "Native final trajectory belongs to another recording")
    source_path = registry._path(root, relative)
    source_record = checked(source_path)
    require(source_record["sha256"] == sources[0].get("sha256") == PINNED_SOURCES[number],
            "Receipt/delivery/pinned initial-state source hashes disagree")
    assets = {}
    for role, relative_asset in (("left", "left/left_sharpa_wave/left_sharpa_wave.usda"),
                                 ("right", "right/right_sharpa_wave/right_sharpa_wave.usda"),
                                 ("object", "object/" + family + "/" + family + ".usda")):
        asset = folder / "converted_assets" / relative_asset
        declared = registry._historical_relative(evidence["converted_assets"][role], "data/isaac")
        require(declared == str(asset.relative_to(root)), "Converted actor belongs to another recording")
        assets[role] = checked(asset)
    prefix = str((folder / "converted_assets").relative_to(root)) + "/"
    wanted = {p for p in inventory if p.startswith(prefix)}
    actual = {str(p.relative_to(root)) for p in (folder / "converted_assets").rglob("*") if p.is_file() or p.is_symlink()}
    require(wanted and actual == wanted, "Incomplete or unlisted native converted asset files")
    asset_files = [checked(registry._path(root, p)) for p in sorted(wanted)]
    object_urdf = registry._path(root, "data/v2d/arctic_authorized_pilot/human_motion_data/arctic/object_assets/urdfs/arctic/" + family + ".urdf")
    urdf_record = registry._record(object_urdf, registry.OBJECT_URDF_SHA256[family])
    require(evidence["urdfs"]["object"]["sha256"] == urdf_record["sha256"] and
            evidence["urdfs"]["right"]["sha256"] == registry.HISTORICAL_RIGHT_SHA256,
            "Original object/hand URDF provenance differs")
    urdf_joints = [j for j in ET.parse(object_urdf).getroot().findall("joint") if j.get("type") != "fixed"]
    require(len(urdf_joints) == 1 and urdf_joints[0].get("name") == "rotation" and
            urdf_joints[0].get("type") == "revolute", "Unexpected native object joint")
    bound = urdf_joints[0].find("limit")
    lower, upper = float(bound.get("lower")), float(bound.get("upper"))
    require(math.isfinite(lower) and math.isfinite(upper) and lower <= upper, "Unbounded object hinge")
    data = registry._read_sequence(source_path)
    frames = len(data.get("object_articulation", []))
    require(data.get("object_name") == family and registry._number(data.get("fps")) and data["fps"] > 0 and
            frames > 0 and frames == evidence["source_frames"], "Numerical source object/clock differs")
    keys = ("robot_right_wrist_position", "robot_right_wrist_wxyz", "robot_right_finger_joints",
            "object_root_position", "object_root_axis_angle", "object_articulation")
    require(all(isinstance(data.get(k), list) and len(data[k]) == frames for k in keys), "Source arrays have different clocks")
    fidelity = hinge_validation(data["object_articulation"], [lower, upper], source_record["sha256"])
    require(fidelity["initial_source_hinge_within_native_limits"],
            "BLOCKED_INITIAL_HINGE_OUTSIDE_UNCHANGED_NATIVE_LIMITS")
    require(not fidelity["full_source_motion_within_native_limits"],
            "Expected the separately recorded full-source-motion fidelity conflict for this frozen cohort")
    require(fidelity["conflicting_frames"] == claim["source_motion_joint_limit_violation_frames"],
            "Measured full-source conflict count differs from the retained original audit")
    def vector(key, size):
        value = data[key][0]
        require(isinstance(value, list) and len(value) == size and all(registry._number(v) for v in value), "Invalid first source vector")
        return value
    names = data["right_robot_finger_joint_names"]
    limits, hand_urdf = registry._hand_limits(root, None)
    require(isinstance(names, list) and len(names) == len(set(names)) == 22 and set(names) == set(limits), "Invalid source finger joint names")
    hand = dict(zip(names, vector("robot_right_finger_joints", 22)))
    require(all(limits[n][0] - registry.NUMERIC_ROUNDOFF_RAD <= v <= limits[n][1] + registry.NUMERIC_ROUNDOFF_RAD
                for n, v in hand.items()), "Source initial hand exceeds original bounds")
    quat = vector("robot_right_wrist_wxyz", 4)
    require(abs(math.sqrt(sum(q * q for q in quat)) - 1.) < .001, "Non-unit source wrist quaternion")
    config = root / ("success_check/configs/task_configs/arctic/" + index["sample_id"] + ".json")
    if intent == "use":
        require(not config.exists() and claim["existing_task_checker"] is None, "New semantic checker requires explicit review before source candidate preparation")
    state = {"hand_position": vector("robot_right_wrist_position", 3), "hand_quaternion_wxyz": quat,
             "hand_joints": hand, "object_position": vector("object_root_position", 3),
             "object_axis_angle": vector("object_root_axis_angle", 3), "object_joint_rad": data["object_articulation"][0],
             "source_sample": copy.deepcopy(index), "source_file": relative, "source_sha256": source_record["sha256"]}
    return {"number": number, "source_root": str(root), "source_validation_scope": VALIDATION_SCOPE,
            "initial_source_hinge_within_native_limits": True, "full_source_motion_within_native_limits": False,
            "full_source_motion_validation": fidelity, "source_checker": None,
            "source_persona_outcome": "NOT_EVALUATED", "identity": index, "state": state, "folder": str(folder), "assets": assets,
            "asset_files": asset_files, "source": source_record, "source_frames": frames,
            "object_urdf": urdf_record, "hand_urdf": hand_urdf, "object_joint_limits_rad": [lower, upper],
            "receipt": receipt_record, "legacy_receipt_identity_fields_missing": [k for k in expected if k not in evidence],
            "identity_inputs": [runtime.artifact(root / p) for p in (PROGRESS, "motion_player/index.json",
                 "manifests/arctic.json", "reports/internal_data_delivery/arctic_artifacts.json", "reports/internal_data_delivery/arctic_files.json")],
            "task_checker": None if intent == "use" else runtime.artifact(config),
            "readiness": "INITIAL_STATE_BOUND_ONLY_REQUIRES_PHYSICAL_AND_TASK_VALIDATION"}


def prepare(root, output, *, number):
    from pxr import UsdUtils
    binding = resolve(root, number)
    require(binding["identity"]["action"].startswith("use "), "Use the existing original-checker G1 preparer for grab tasks")
    output = Path(output).absolute()
    if output.exists():
        raise FileExistsError("Use a fresh source candidate directory")
    output.mkdir(parents=True)
    stage, bodies = build_native_source_scene(output / "initial.usda", binding)
    robot = runtime.compose_full_robot(stage, runtime.PORTABLE / "00_g1_29dof_rev_1_0.usda",
        {side: binding["assets"][side]["path"] for side in ("left", "right")}, binding["state"])
    stage.GetRootLayer().Save()
    layers, assets, missing = UsdUtils.ComputeAllDependencies(str(output / "initial.usda"))
    require(not missing, "Unresolved source/full-G1 scene assets")
    paths = {Path(layer.realPath).resolve() for layer in layers if layer.realPath}
    paths.update(Path(p).resolve() for p in assets); paths.discard((output / "initial.usda").resolve())
    snapshot = output / "generator_snapshot.py"
    shutil.copyfile(__file__, snapshot)
    spec = {"schema_version": VERSION, "number": number, "scene": "initial.usda", **robot,
        "articulation_path": "/World/Robot/BaseAnchor", "physics_dt_s": 1 / 240,
        "observed_body_paths": [robot["pelvis_body"], robot["hand_mounts"]["left"]["palm_body"], robot["hand_mounts"]["right"]["palm_body"], *bodies],
        "source": binding["state"], "source_binding": binding,
        "source_validation_scope": VALIDATION_SCOPE, "initial_source_hinge_within_native_limits": True,
        "full_source_motion_within_native_limits": False,
        "full_source_motion_validation": binding["full_source_motion_validation"], "source_checker": None, "original_checker": None, "task_checker": None,
        "object_bodies": bodies, "source_persona_outcome": "NOT_EVALUATED", "task_outcome": "NOT_EVALUABLE",
        "source_action": binding["identity"]["action"],
        "readiness": "CPU_AUTHORED_INITIAL_STATE_MOTOR_INTERFACE_ONLY_TASK_CHECKER_MISSING",
        "missing_semantic_dependency": "Independently calibrated full source use-action goal/checker and applicable source-persona contract",
        "runtime_experience": runtime.artifact(runtime.DEFAULT_EXPERIENCE),
        "runtime_configuration": {"fast_shutdown": True, "renderer_required": False, "full_extension_cleanup_fixed": False},
        "generator": runtime.artifact(__file__), "generator_snapshot": runtime.artifact(snapshot),
        "source_adapter": runtime.artifact(sources.__file__),
        "base_runtime": runtime.artifact(runtime.__file__), "scene_sha256": runtime.digest(output / "initial.usda"),
        "preparation_sources": [runtime.artifact(ROOT / p) for p in runtime.PREPARATION_SOURCES],
        "asset_dependencies": [runtime.artifact(p) for p in sorted(paths)],
        "motor_smoke_criteria": {"max_joint_tracking_error_rad": .2, "max_fixed_pelvis_drift_m": .005,
            "minimum_directional_fraction_of_nudge": .5, "max_nudge_tracking_error_rad": .05,
            "scope": "Same prospectively fixed whole-G1 motor diagnostics; semantic task is not scored"},
        "action_interface": {"skill": "command_joint_positions", "joint_names": sorted(robot["joints"]),
            "targets": "Native robot-joint targets only; unspecified targets persist", "duration_s": [.05, 5.]},
        "future_source_motion_in_observation": False, "source_full_body_reconstruction": False,
        "original_checker_thresholds_changed": False,
        "runtime_adapter": "Process-local input preflight dispatch; unchanged base G1 reset/step/readback/shutdown"}
    runtime.save(output / "g1_candidate.json", spec)
    preflight(output)
    return spec


def preflight(prepared):
    prepared = Path(prepared).resolve(strict=True)
    spec = read(prepared / "g1_candidate.json")
    require(spec.get("schema_version") == VERSION and spec.get("scene") == "initial.usda",
            "Unsupported initial-state candidate schema")
    require(spec.get("number") in IDS and spec.get("source_validation_scope") == VALIDATION_SCOPE,
            "Initial-state cohort/scope differs")
    require(spec.get("initial_source_hinge_within_native_limits") is True and
            spec.get("full_source_motion_within_native_limits") is False and
            spec.get("source_checker") is None and spec.get("source_persona_outcome") == "NOT_EVALUATED",
            "Initial admission must retain the unevaluated source/persona and failed full-motion scope")
    require(spec.get("original_checker") is None and spec.get("task_checker") is None and
            spec.get("task_outcome") == "NOT_EVALUABLE", "No semantic task score exists for this candidate")
    require(runtime.digest(prepared / spec["scene"]) == spec["scene_sha256"], "Prepared initial-state scene changed")
    binding = spec["source_binding"]
    require(resolve(binding["source_root"], spec["number"]) == binding,
            "Initial-state source binding or retained fidelity evidence changed")
    require(spec["source"] == binding["state"] and
            spec["full_source_motion_validation"] == binding["full_source_motion_validation"],
            "Initial state or source-motion failure summary differs from measured source")
    files = [spec["generator"], spec["generator_snapshot"], spec["source_adapter"], spec["base_runtime"],
             spec["runtime_experience"], *spec["asset_dependencies"], *spec["preparation_sources"]]
    for row in files:
        require(runtime.artifact(row["path"]) == row, "Frozen initial-state candidate input/code changed")
    require(spec.get("runtime_root_pose_commands") is False and spec.get("runtime_object_commands") is False,
            "Runtime root/object pose controls are forbidden")
    return spec


@contextmanager
def initial_state_preflight_dispatch():
    previous = runtime.preflight
    runtime.preflight = preflight
    try:
        yield
    finally:
        runtime.preflight = previous


def control(prepared, output, **kwargs):
    preflight(prepared)
    with initial_state_preflight_dispatch():
        return runtime.control(prepared, output, **kwargs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare"); p.add_argument("--root", type=Path, required=True)
    p.add_argument("--number", type=int, choices=IDS, required=True); p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("preflight"); p.add_argument("--prepared", type=Path, required=True)
    p = sub.add_parser("control"); p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True); p.add_argument("--mode", choices=("no_action", "joint_nudge"), required=True)
    p.add_argument("--wall-seconds", type=float, default=75.)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        spec = prepare(args.root, args.out, number=args.number)
        print(json.dumps({"number": spec["number"], "scope": VALIDATION_SCOPE, "robot_dofs": len(spec["joints"]),
                          "full_source_motion_within_native_limits": False, "task_outcome": "NOT_EVALUABLE"}))
    elif args.command == "preflight":
        spec = preflight(args.prepared)
        print(json.dumps({"number": spec["number"], "scope": VALIDATION_SCOPE, "status": "PASS_FROZEN_INITIAL_STATE_INPUTS"}))
    else:
        result = control(args.prepared, args.out, mode=args.mode, wall_s=args.wall_seconds)
        print(json.dumps({"status": result["status"], "scope": VALIDATION_SCOPE, "task_outcome": result["task_outcome"]}))
        return 0 if result["status"] == "PASS_MOTOR_READBACK" else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
