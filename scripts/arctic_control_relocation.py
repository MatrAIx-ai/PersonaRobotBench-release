"""Verify same-source physical control reuse across byte-identical checkouts.

The original guard command, job, candidate, assets and raw outcome remain
unchanged. This verifier admits code pathname relocation only. It cannot move
scene assets, relabel a source, substitute a checker, or authenticate a PASS;
the caller must still recompute the original task/quality scores from raw data.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath

import arctic_g1_grasp_run as physical
import arctic_g1_grasp_sensors as sensors
import arctic_g1_reset as reset
import arctic_grasp_physx as native
import prepare_arctic_g1_candidate as base

IDENTITY = ("number", "dataset", "sample_id", "user_id", "key", "action")


def require(value, message):
    if not value: raise ValueError(message)


def read(path): return json.loads(Path(path).read_text())


def closure_paths():
    return [Path(physical.__file__), Path(sensors.__file__), Path(reset.__file__),
            Path(base.__file__), Path(native.__file__), *[physical.ROOT / p for p in native.EXECUTION_DEPENDENCIES]]


def confined(value):
    p = PurePosixPath(value)
    require(not p.is_absolute() and p.parts and ".." not in p.parts, "Unconfined logical source path")
    return Path(*p.parts)


def checked(record):
    require(isinstance(record, dict) and set(record) == {"path", "bytes", "sha256"}, "Incomplete frozen artifact identity")
    require(base.artifact(record["path"]) == record, "Frozen artifact bytes changed: " + str(record["path"]))
    return record


def logical_records(records, root):
    require(isinstance(records, list) and records, "Complete nonempty logical producer closure required")
    mapped = {}
    for record in records:
        checked(record)
        path = Path(record["path"])
        require(path.is_absolute() and path == path.resolve(), "Canonical original producer path required")
        try: relative = str(path.relative_to(root))
        except ValueError as exc: raise ValueError("Producer lies outside executed worker's repository") from exc
        require(relative not in mapped, "Duplicate logical producer identity")
        mapped[relative] = record
    return mapped


def exact_source(candidate, runtime_root):
    """Cross-check scene identity and raw bytes against the current delivery."""
    if candidate.get('source_validation_scope') == 'PRIMARY_RELEASED_OBJECT_INITIAL_STATE_AUTHORED_G1':
        import arctic_grab_registry as registry
        require(candidate.get('number') == 410 and 410 in registry.PRIMARY_OBJECT_IDS,
                'The separate primary410 route requires its explicit frozen producer opt-in')
        from arctic_persona20_primary410_closure import exact_primary_source
        return exact_primary_source(candidate, runtime_root)
    source = candidate["source"]; identity = source["source_sample"]
    matches = [x for x in read(runtime_root / "motion_player/index.json")["samples"] if x.get("number") == candidate["number"]]
    require(len(matches) == 1 and all(identity.get(k) == matches[0].get(k) for k in IDENTITY), "Actual source identity differs from target runtime index")
    require(identity["dataset"] == "arctic" and identity["key"] == "arctic/" + identity["sample_id"], "Invalid exact ARCTIC source identity")
    manifest = [x for x in read(runtime_root / "manifests/arctic.json")["samples"] if x.get("sample_id") == identity["sample_id"]]
    require(len(manifest) == 1 and all(manifest[0].get(k) == identity[k] for k in ("user_id", "action")), "Target manifest source identity differs")
    binding = source["native_binding"]
    require(binding.get("sample_id") == identity["sample_id"] and binding.get("source_sha256") == source["source_sha256"], "Scene native source binding differs")
    relative = confined(source["source_file"])
    require(str(relative) == binding["source_file"] and
            "/sequence_id=dataset_" + identity["sample_id"].replace("/", "_") + "/robot_name=sharpa_wave/" in "/" + str(relative),
            "Raw numerical sequence path belongs to another recording")
    delivery = {}
    for name in ("arctic_artifacts.json", "arctic_files.json"):
        for item in read(runtime_root / "reports/internal_data_delivery" / name)["files"]:
            if item["path"] == str(relative):
                if delivery: require(all(item[k] == delivery[k] for k in ("bytes", "sha256")), "Conflicting raw-source delivery hashes")
                delivery = item
    require(delivery and delivery["sha256"] == source["source_sha256"], "Raw source lacks matching independent delivery evidence")
    roots = {runtime_root}
    # The unchanged asset closure identifies the shared read-only data mount.
    # No arbitrary path search, basename match or asset substitution is allowed.
    for record in candidate["asset_dependencies"]:
        for marker in ("/data/isaac/", "/data/v2d/"):
            if marker in record["path"]: roots.add(Path(record["path"].split(marker, 1)[0]))
    paths = [root / relative for root in sorted(roots) if (root / relative).is_file()]
    require(paths, "Exact raw numerical source is unavailable at declared runtime/asset roots")
    raw = []
    for path in paths:
        record = base.artifact(path)
        require(all(record[k] == delivery[k] for k in ("bytes", "sha256")), "Actual raw source bytes differ")
        raw.append(record)
    checker = runtime_root / "success_check/configs/task_configs/arctic" / (identity["sample_id"] + ".json")
    current_checker = base.artifact(checker)
    require(all(current_checker[k] == candidate["original_checker"][k] for k in ("bytes", "sha256")), "Original task criteria differ in target runtime")
    return {"identity": {k: identity[k] for k in IDENTITY}, "raw_numeric_sources": raw,
            "target_checker": current_checker, "original_checker": checked(candidate["original_checker"])}


def verify_path_relocation(job, candidate, guard, *, runtime_root=None):
    runtime_root = Path(runtime_root or physical.ROOT).resolve(strict=True)
    current_worker = runtime_root / "scripts/arctic_g1_grasp_run.py"
    command = guard.get("command", [])
    require(isinstance(command, list) and all(isinstance(x, str) for x in command), "Original guard argv must be retained")
    workers = [Path(x).resolve(strict=True) for x in command if x.endswith("/scripts/arctic_g1_grasp_run.py")]
    require(len(workers) == 1, "Guard must name exactly one native full-G1 control worker")
    old_worker = workers[0]; old_root = old_worker.parent.parent
    require(old_worker != current_worker.resolve(strict=True), "Relocation proof is only for a different worker path")
    expected_command_sha = hashlib.sha256(json.dumps(command, ensure_ascii=False).encode()).hexdigest()
    require(guard.get("command_sha256") == expected_command_sha, "Original guard command hash differs")
    old = logical_records(job.get("worker_sources"), old_root)
    expected = {str(p.resolve().relative_to(physical.ROOT.resolve())) for p in closure_paths()}
    require(set(old) == expected and "scripts/arctic_g1_grasp_run.py" in old, "Complete logical native producer closure differs")
    changes = []
    for relative in sorted(expected):
        current = base.artifact(runtime_root / relative); original = old[relative]
        require(all(current[k] == original[k] for k in ("bytes", "sha256")), "Relocated producer bytes differ: " + relative)
        changes.append({"logical_path": relative, "original": original, "relocated": current})
    snapshots = job.get("worker_source_snapshots")
    require(isinstance(snapshots, list) and len(snapshots) == len(old), "Complete saved producer closure required")
    saved = {}
    for row in snapshots:
        checked(row); marker = "/source_snapshot/"
        require(marker in row["path"], "Unexpected saved producer location")
        relative = str(confined(row["path"].split(marker, 1)[1]))
        require(relative in old and relative not in saved and all(row[k] == old[relative][k] for k in ("bytes", "sha256")), "Saved producer logical bytes differ")
        saved[relative] = row
    require(set(saved) == expected, "Saved producer closure is incomplete")
    assets = candidate.get("asset_dependencies")
    require(isinstance(assets, list) and assets and len({x["path"] for x in assets}) == len(assets), "Exact nonempty scene asset closure required")
    for asset in assets: checked(asset)
    kit = base.artifact(runtime_root / "scripts/arctic_g1_physics_worker.kit")
    require(all(kit[k] == candidate["runtime_experience"][k] for k in ("bytes", "sha256")), "Relocated runtime experience differs")
    source = exact_source(candidate, runtime_root)
    checked(job["candidate_spec"])
    require(read(job["candidate_spec"]["path"]) == candidate, "Actual candidate differs from the executed job")
    require(job["number"] == candidate["number"] and job["sensors"]["config_sha256"] == candidate["original_checker"]["sha256"], "Source or sensor/checker binding differs")
    require(job["reset_state"]["body"] == candidate["object_bodies"][0] and
            job["reset_state"]["hinge_angle_rad"] == candidate["source"]["object_joint_rad"], "Source reset differs")
    condition = {k: job[k] for k in ("candidate_spec", "sensors", "reset_state", "initial_settle_s", "final_hold_s", "motor_interpolation")}
    return {"schema_version": "arctic.control_code_path_relocation/1", "status": "PATH_RELOCATION_VERIFIED",
        "original_worker": str(old_worker), "relocated_worker": str(current_worker.resolve()),
        "original_guard_command": list(command), "original_guard_command_sha256": expected_command_sha,
        "logical_source_closure": changes, "unchanged_scene_assets": assets, "runtime_experience": kit,
        "exact_source": source, "unchanged_condition": condition,
        "scope": "Code path relocation only; original guard/job/scene/reset/sensors/criteria and raw execution remain unchanged. Raw score recomputation remains mandatory."}
