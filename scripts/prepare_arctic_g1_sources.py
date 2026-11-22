"""Exact-source full-G1 scene candidates for B06 ARCTIC `use` recordings.

Scenes provide real reset/joint-target/readback interfaces. An absent semantic
checker stays absent: motor diagnostics do not establish using a laptop, box or
capsule machine. Source/persona and task acceptance remain independently open.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
import json
import math
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET

import arctic_grab_registry as registry
import prepare_arctic_g1_candidate as runtime

ROOT = Path(__file__).resolve().parents[1]
VERSION = "arctic.g1_source_candidate/1"
PROGRESS = "reports/claims/B06/progress.json"


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    value = json.loads(Path(path).read_text())
    json.dumps(value, allow_nan=False)
    return value


def one(rows, field, value):
    matches = [row for row in rows if row.get(field) == value]
    require(len(matches) == 1, "Missing or ambiguous exact source identity")
    return matches[0]


def delivery_inventory(root):
    result = {}
    for name in ("arctic_artifacts.json", "arctic_files.json"):
        path = root / "reports/internal_data_delivery" / name
        data = read(path)
        require(isinstance(data.get("files"), list), "Missing native delivery file inventory")
        seen = set()
        for row in data["files"]:
            relative = row.get("path")
            require(isinstance(relative, str) and relative not in seen and not Path(relative).is_absolute()
                    and ".." not in Path(relative).parts, "Unsafe or duplicate delivery path")
            seen.add(relative)
            require(type(row.get("bytes")) is int and row["bytes"] >= 0 and
                    isinstance(row.get("sha256"), str) and len(row["sha256"]) == 64,
                    "Malformed delivery hash/length")
            if relative in result:
                require(all(row[k] == result[relative][k] for k in ("sha256", "bytes")), "Conflicting delivery inventories")
            result[relative] = row
    return result


def resolve(root, number, *, independent_delivery=False):
    """Authenticate only the exact recording; return first-frame source state."""
    root = Path(root).absolute()
    require(type(independent_delivery) is bool, "Explicit boolean delivery-verification mode required")
    claim = None
    if independent_delivery:
        require(type(number) is int and 401 <= number <= 500, "Only indexed pilot ARCTIC IDs401..500 are assigned")
    else:
        require(type(number) is int and 404 <= number <= 453, "Only B06 IDs 404..453 are assigned")
        progress = read(root / PROGRESS)
        claim = one(progress["samples"], "number", number)
        require(claim["exact_numeric_robot_trajectory"] == "RECOVERED_HASH_VERIFIED",
                "BLOCKED_MISSING_EXACT_FINAL_TRAJECTORY: no sample alias or replacement fit")
        require(not claim["source_motion_joint_limit_violation_frames"],
                "BLOCKED_SOURCE_ASSET_LIMIT_CONFLICT: original source and URDF limits remain unchanged")
    index = one(read(root / "motion_player/index.json")["samples"], "number", number)
    for key in ("dataset", "sample_id", "user_id", "action"):
        if claim is not None:
            require(index.get(key) == claim.get(key), "Progress/index source identity mismatch")
    require(index["dataset"] == "arctic" and index["key"] == "arctic/" + index["sample_id"], "Wrong dataset/sample key")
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
    require(source_record["sha256"] == sources[0].get("sha256"), "Receipt/delivery source hashes disagree")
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
    require(all(registry._number(a) and lower - registry.NUMERIC_ROUNDOFF_RAD <= a <= upper + registry.NUMERIC_ROUNDOFF_RAD
                for a in data["object_articulation"]), "BLOCKED_SOURCE_ASSET_LIMIT_CONFLICT: numerical source crosses unchanged hinge bounds")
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
        require(not config.exists() and (claim is None or claim["existing_task_checker"] is None),
                "New semantic checker requires explicit review before source candidate preparation")
    state = {"hand_position": vector("robot_right_wrist_position", 3), "hand_quaternion_wxyz": quat,
             "hand_joints": hand, "object_position": vector("object_root_position", 3),
             "object_axis_angle": vector("object_root_axis_angle", 3), "object_joint_rad": data["object_articulation"][0],
             "source_sample": copy.deepcopy(index), "source_file": relative, "source_sha256": source_record["sha256"]}
    return {"number": number, "identity": index, "state": state, "folder": str(folder), "assets": assets,
            "asset_files": asset_files, "source": source_record, "source_frames": frames,
            "object_urdf": urdf_record, "hand_urdf": hand_urdf, "object_joint_limits_rad": [lower, upper],
            "receipt": receipt_record, "legacy_receipt_identity_fields_missing": [k for k in expected if k not in evidence],
            "identity_inputs": [runtime.artifact(root / p) for p in
                 (() if independent_delivery else (PROGRESS,)) + ("motion_player/index.json",
                 "manifests/arctic.json", "reports/internal_data_delivery/arctic_artifacts.json", "reports/internal_data_delivery/arctic_files.json")],
            "verification_mode": "independent_exact_delivery_bytes" if independent_delivery else "legacy_B06_claim_plus_exact_delivery_bytes",
            "task_checker": None if intent == "use" else runtime.artifact(config),
            "readiness": "SOURCE_BOUND_ONLY_REQUIRES_PHYSICAL_AND_TASK_VALIDATION"}


def build_native_source_scene(path, binding):
    """Passive object/table only; no grasp checker or semantic goal is invented."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
    stage = Usd.Stage.CreateNew(str(path))
    world = UsdGeom.Xform.Define(stage, "/World"); stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1.); UsdGeom.SetStageUpAxis(stage, "Z")
    physics = UsdPhysics.Scene.Define(stage, "/World/Physics")
    physics.CreateGravityDirectionAttr((0., 0., -1.)); physics.CreateGravityMagnitudeAttr(9.81)
    physics.GetPrim().AddAppliedSchema("PhysxSceneAPI")
    physics.GetPrim().CreateAttribute("physxScene:timeStepsPerSecond", Sdf.ValueTypeNames.Int).Set(240)
    physics.GetPrim().CreateAttribute("physxScene:solverType", Sdf.ValueTypeNames.Token).Set("PGS")
    UsdGeom.Xform.Define(stage, "/World/Fixture")  # Composer replaces this authoring marker with the complete robot.
    obj = UsdGeom.Xform.Define(stage, "/World/Object")
    obj.GetPrim().GetReferences().AddReference(binding["assets"]["object"]["path"])
    state = binding["state"]
    obj.AddTranslateOp().Set(Gf.Vec3d(*state["object_position"]))
    q = Rotation.from_rotvec(state["object_axis_angle"]).as_quat(scalar_first=True)
    obj.AddOrientOp().Set(Gf.Quatf(float(q[0]), Gf.Vec3f(*q[1:])))
    bodies = []
    for prim in Usd.PrimRange(obj.GetPrim()):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies.append(str(prim.GetPath()))
            UsdPhysics.RigidBodyAPI(prim).CreateKinematicEnabledAttr(False)
            UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(True)
            prim.CreateAttribute("physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool).Set(False)
            prim.AddAppliedSchema("PhysxRigidBodyAPI")
            prim.CreateAttribute("physxRigidBody:sleepThreshold", Sdf.ValueTypeNames.Float).Set(0.)
        if prim.IsA(UsdPhysics.RevoluteJoint):
            drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
            drive.CreateStiffnessAttr(0.); drive.CreateDampingAttr(0.); drive.CreateMaxForceAttr(0.)
            prim.AddAppliedSchema("PhysicsJointStateAPI:angular")
            prim.CreateAttribute("state:angular:physics:position", Sdf.ValueTypeNames.Float).Set(math.degrees(state["object_joint_rad"]))
    bodies.sort(key=lambda p: (p.count("/"), p))
    require(len(bodies) == 2 and bodies[0].endswith("/bottom") and bodies[1].endswith("/top"), "Expected exact native two-body object")
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"]).ComputeWorldBound(obj.GetPrim()).ComputeAlignedRange()
    low, high = np.asarray(box.GetMin()), np.asarray(box.GetMax())
    require(np.isfinite(low).all() and np.isfinite(high).all() and (high > low).all(), "Object has no finite native render geometry")
    table_top = float(low[2] - .002)
    table = UsdGeom.Cube.Define(stage, "/World/Table"); table.CreateSizeAttr(1.)
    table.AddTranslateOp().Set(Gf.Vec3d(float((low[0] + high[0]) / 2), float((low[1] + high[1]) / 2), table_top - .02))
    table.AddScaleOp().Set(Gf.Vec3d(max(.7, float(high[0] - low[0] + .25)), max(.7, float(high[1] - low[1] + .25)), .04))
    UsdPhysics.CollisionAPI.Apply(table.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(table.GetPrim()).CreateKinematicEnabledAttr(True)
    stage.GetRootLayer().Save()
    return stage, bodies


def prepare(root, output, *, number, independent_delivery=False):
    from pxr import UsdUtils
    binding = resolve(root, number, independent_delivery=independent_delivery)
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
        "source": binding["state"], "source_binding": binding, "original_checker": None, "task_checker": None,
        "object_bodies": bodies, "source_persona_outcome": "NOT_VALIDATED", "task_outcome": "NOT_EVALUABLE",
        "source_action": binding["identity"]["action"],
        "readiness": "CPU_AUTHORED_MOTOR_INTERFACE_ONLY_SEMANTIC_CHECKER_MISSING",
        "missing_semantic_dependency": "Independently calibrated full source use-action goal/checker and applicable source-persona contract",
        "runtime_experience": runtime.artifact(runtime.DEFAULT_EXPERIENCE),
        "runtime_configuration": {"fast_shutdown": True, "renderer_required": False, "full_extension_cleanup_fixed": False},
        "generator": runtime.artifact(__file__), "generator_snapshot": runtime.artifact(snapshot),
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
    require(spec.get("schema_version") == VERSION and spec.get("scene") == "initial.usda", "Unsupported source candidate schema")
    require(spec.get("original_checker") is None and spec.get("task_checker") is None and
            spec.get("task_outcome") == "NOT_EVALUABLE" and spec.get("source_action", "").startswith("use "),
            "An absent source-use checker must not be replaced or relabeled")
    require(runtime.digest(prepared / spec["scene"]) == spec["scene_sha256"], "Prepared source scene changed")
    files = [spec["generator"], spec["generator_snapshot"], spec["base_runtime"], spec["runtime_experience"],
             spec["source_binding"]["source"], spec["source_binding"]["receipt"],
             spec["source_binding"]["object_urdf"], spec["source_binding"]["hand_urdf"],
             *spec["source_binding"]["identity_inputs"], *spec["asset_dependencies"], *spec["preparation_sources"]]
    for row in files:
        require(runtime.artifact(row["path"]) == row, "Frozen source candidate input/dependency changed")
    require(spec.get("runtime_root_pose_commands") is False and spec.get("runtime_object_commands") is False,
            "Runtime root/object motion commands are forbidden")
    return spec


@contextmanager
def source_preflight_dispatch():
    """Single standalone worker adapter; no simulator or scoring code changes."""
    previous = runtime.preflight
    runtime.preflight = preflight
    try:
        yield
    finally:
        runtime.preflight = previous


def control(prepared, output, **kwargs):
    preflight(prepared)
    with source_preflight_dispatch():
        return runtime.control(prepared, output, **kwargs)


def audit(root, output):
    rows = []
    for number in range(404, 454):
        try:
            binding = resolve(root, number)
            rows.append({"number": number, "status": "SOURCE_BOUND_ONLY", "action": binding["identity"]["action"],
                "source_sha256": binding["source"]["sha256"], "task_checker": binding["task_checker"],
                "source_persona_outcome": "NOT_VALIDATED", "task_outcome": "NOT_EVALUABLE"})
        except (OSError, ValueError, KeyError) as exc:
            rows.append({"number": number, "status": "BLOCKED", "reason": str(exc),
                         "task_outcome": "NOT_EVALUABLE", "source_persona_outcome": "NOT_VALIDATED"})
    result = {"schema_version": "arctic.g1_source_audit/1", "samples": rows,
              "source_bound": sum(r["status"] == "SOURCE_BOUND_ONLY" for r in rows),
              "blocked": sum(r["status"] == "BLOCKED" for r in rows), "new_simulations": 0}
    runtime.save(output, result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("audit"); p.add_argument("--root", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("prepare"); p.add_argument("--root", type=Path, required=True); p.add_argument("--number", type=int, required=True); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--independent-delivery", action="store_true", help="Authenticate indexed source bytes directly; do not depend on a legacy B06 progress claim")
    p = sub.add_parser("preflight"); p.add_argument("--prepared", type=Path, required=True)
    p = sub.add_parser("control"); p.add_argument("--prepared", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=("no_action", "joint_nudge"), required=True)
    p.add_argument("--wall-seconds", type=float, default=75.)
    args = parser.parse_args(argv)
    if args.command == "audit":
        result = audit(args.root, args.out)
        print(json.dumps({k: result[k] for k in ("source_bound", "blocked", "new_simulations")}))
    elif args.command == "prepare":
        spec = prepare(args.root, args.out, number=args.number, independent_delivery=args.independent_delivery)
        print(json.dumps({"number": spec["number"], "status": spec["readiness"], "robot_dofs": len(spec["joints"])}))
    elif args.command == "preflight":
        spec = preflight(args.prepared); print(json.dumps({"number": spec["number"], "status": "PASS_FROZEN_SOURCE_INPUTS"}))
    else:
        result = control(args.prepared, args.out, mode=args.mode, wall_s=args.wall_seconds)
        print(json.dumps({"status": result["status"], "task_outcome": result["task_outcome"]}))
        return 0 if result["status"] == "PASS_MOTOR_READBACK" else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
