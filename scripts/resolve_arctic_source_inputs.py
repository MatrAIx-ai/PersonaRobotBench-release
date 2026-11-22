#!/usr/bin/env python3
"""Restore exact-source ARCTIC scenes and prepare fresh controls, without Isaac.

Historical measured controls stay immutable. Restoring a scene does not promote
their outcomes to a new machine: the unchanged native gate must accept three
fresh physical controls before emitting runnable model cases.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
OLD_ROOT = "/home/haodi-hu/Desktop/PersonaRobotBench/.runtime/v2d-b06-20261105"
ARCHIVES = {
    412: ("reports/v2d_tasks/evidence/clip_412/astra_medium_v1.tar.gz", "s05/ketchup_grab_01"),
    425: ("reports/v2d_tasks/evidence/clip_425/astra_medium_complete_geometry_v1.tar.gz", "s05/capsulemachine_grab_01"),
}
IDENTITY = ("number", "dataset", "sample_id", "key", "action", "user_id")


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def artifact(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha(path)}


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def require_identity(spec, expected):
    source = spec.get("source", {}).get("source_sample", {})
    if spec.get("number") != expected["number"] or any(source.get(k) != expected.get(k) for k in IDENTITY):
        raise ValueError("Prepared scene is not bound to this exact source identity")


def member_name(path):
    pure = PurePosixPath(path)
    if pure.is_absolute() or ".." in pure.parts or not pure.parts:
        raise ValueError("Unsafe archive member")
    return str(pure)


def safe_extract(archive, output):
    """Extract regular files only into a new directory; no tar links/devices."""
    if output.exists():
        raise FileExistsError(output)
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
        names = [member_name(m.name) for m in members]
        if len(set(names)) != len(names) or sum(m.size for m in members) > 1_000_000_000:
            raise ValueError("Duplicate archive names or archive exceeds bounded restoration size")
        if any(not (m.isdir() or m.isfile()) for m in members):
            raise ValueError("Archive links or special files are not accepted")
        output.mkdir(parents=True)
        for m, name in zip(members, names):
            path = output / name
            if m.isdir():
                path.mkdir(parents=True, exist_ok=True)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(m) as source, path.open("xb") as target:
                    while block := source.read(1024 * 1024):
                        target.write(block)
        return {"files": sum(m.isfile() for m in members), "uncompressed_bytes": sum(m.size for m in members)}


def relative_old(path):
    prefix = OLD_ROOT + "/"
    if not str(path).startswith(prefix):
        raise ValueError("Unknown archived root; require an explicit provenance mapping")
    return member_name(str(path)[len(prefix):])


def resolve_record(record, roots):
    rel = relative_old(record["path"])
    for root in roots:
        path = Path(root) / rel
        if path.is_file() and path.stat().st_size == record["bytes"] and sha(path) == record["sha256"]:
            return artifact(path)
    # Archived preparation code may be stored inside an immutable worker
    # snapshot, rather than at its original repository-relative pathname.
    for root in roots:
        if Path(root).name != "original_archive":
            continue
        for path in sorted(Path(root).rglob(Path(rel).name)):
            if path.is_file() and path.stat().st_size == record["bytes"] and sha(path) == record["sha256"]:
                return artifact(path)
    if Path(rel).suffix == ".py":
        for root in roots:
            candidates = Path(root).rglob("*.py") if Path(root).name == "original_archive" else (Path(root) / "scripts").glob("*.py")
            for path in sorted(candidates):
                if path.is_file() and path.stat().st_size == record["bytes"] and sha(path) == record["sha256"]:
                    return artifact(path)
    raise FileNotFoundError("Missing exact bytes for archived dependency: " + rel)


def relocate_scene(payload, mapping):
    """Change USD external asset references only; preserve all numeric bytes."""
    text = payload.decode("utf-8")
    used = []
    def replacement(match):
        path = match.group(1)
        if not path.startswith(OLD_ROOT + "/"):
            return match.group(0)
        if path not in mapping:
            raise ValueError("Scene references an undeclared dependency")
        used.append(path)
        return "@" + mapping[path]["path"] + "@"
    changed = re.sub(r"@([^@\n]+)@", replacement, text)
    if OLD_ROOT in changed:
        raise ValueError("Unresolved original host path in derived scene")
    reversed_text = changed
    for old in used:
        reversed_text = reversed_text.replace("@" + mapping[old]["path"] + "@", "@" + old + "@")
    if reversed_text != text:
        raise ValueError("Non-path scene bytes changed")
    return changed.encode(), sorted(set(used))


def archive_info(root, number, asset_roots):
    archive = root / ARCHIVES[number][0]
    with tarfile.open(archive) as tar:
        names = tar.getnames()
        specs = [n for n in names if n.endswith("/g1_candidate.json")]
        contracts = [n for n in names if n.endswith("/contract.json")]
        if len(specs) != 1 or len(contracts) != 1:
            raise ValueError("Expected one exact candidate and model contract in source archive")
        spec = json.load(tar.extractfile(specs[0]))
        contract = json.load(tar.extractfile(contracts[0]))
        index = next(r for r in read(root / "motion_player/index.json")["samples"] if r["number"] == number)
        require_identity(spec, index)
        if spec["source"]["source_sample"]["sample_id"] != ARCHIVES[number][1]:
            raise ValueError("Archive does not contain the declared source sample")
        scene_name = str(PurePosixPath(specs[0]).parent / "initial.usda")
        scene_bytes = tar.extractfile(scene_name).read()
        if hashlib.sha256(scene_bytes).hexdigest() != spec["scene_sha256"]:
            raise ValueError("Archived source scene hash differs")
        dependencies, missing = [], []
        for row in spec["asset_dependencies"]:
            try:
                match = resolve_record(row, asset_roots)
                dependencies.append({"original": row, "local": match})
            except FileNotFoundError:
                missing.append(row)
        return {"clip_id": number, "source_identity": {k: index[k] for k in IDENTITY},
                "archive": artifact(archive), "candidate_member": specs[0],
                "contract_member": contracts[0], "scene_member": scene_name,
                "source_scene_sha256": spec["scene_sha256"],
                "local_asset_matches": dependencies, "missing_asset_bytes": missing,
                "historical_control_count": len(contract.get("controls", [])),
                "status": "RESTORABLE_REQUIRES_FRESH_CONTROLS" if not missing else "BLOCKED_MISSING_ASSETS"}


def guarded_control_command(cpu_python, root, wrapper, lock, job, episode, guard):
    # The driver wrapper only sets library paths and execs argv. It does not
    # choose Python; keep the venv interpreter explicitly after the wrapper.
    return [str(cpu_python), str(root / "scripts/run_v2d_guarded.py"), "--out", str(guard),
            "--timeout", "180", "--lock", str(lock), "--cwd", str(root), "--",
            str(wrapper), str(cpu_python), str(root / "scripts/arctic_g1_grasp_run.py"),
            "run", "--job", str(job), "--out", str(episode), "--wall-seconds", "120"]


def compatible_experience(original, replacement):
    """Allow only Isaac 6's removed pip-archive dependency to change.

    The new experience is frozen into a fresh candidate and needs fresh physical
    controls; this does not transfer historical acceptance to the new runtime.
    """
    try:
        import tomllib
    except ImportError:  # Python 3.10 remains supported for inventory/tests.
        import tomli as tomllib
    before = tomllib.loads(Path(original["path"]).read_text())
    after_record = artifact(replacement)
    after = tomllib.loads(Path(after_record["path"]).read_text())
    expected = copy.deepcopy(before)
    removed = expected.get("dependencies", {}).pop("omni.isaac.ml_archive", None)
    if removed is None or after != expected:
        raise ValueError("Runtime compatibility permits only removing omni.isaac.ml_archive; preserve all physics settings and other dependencies")
    return after_record, {
        "original": original, "replacement": after_record,
        "only_semantic_change": "Remove omni.isaac.ml_archive dependency; use environment-provided ML packages",
        "all_other_dependencies_and_settings_unchanged": True,
        "fresh_physical_controls_required": True,
        "reference": "https://docs.isaacsim.omniverse.nvidia.com/latest/migration_guides/isaac_sim_6_0/migration_strategy.html",
    }


def restore(root, number, output, asset_roots, *, cpu_python, isaac_wrapper, lock, experience=None):
    info = archive_info(root, number, asset_roots)
    if info["missing_asset_bytes"]:
        raise ValueError("Cannot restore scene without all exact asset dependencies")
    output.mkdir(parents=True, exist_ok=False)
    original = output / "original_archive"
    extracted = safe_extract(Path(info["archive"]["path"]), original)
    original_spec_path = original / info["candidate_member"]
    original_spec = read(original_spec_path)
    spec = copy.deepcopy(original_spec)
    candidate = output / "candidate"
    candidate.mkdir()
    all_roots = [original, root, *asset_roots]
    mapping = {row["original"]["path"]: row["local"] for row in info["local_asset_matches"]}
    scene, changed_paths = relocate_scene((original / info["scene_member"]).read_bytes(), mapping)
    (candidate / "initial.usda").write_bytes(scene)
    for field in ("original_checker", "generator", "generator_snapshot", "runtime_experience"):
        spec[field] = resolve_record(spec[field], all_roots)
    compatibility = None
    if experience is not None:
        spec["runtime_experience"], compatibility = compatible_experience(spec["runtime_experience"], experience)
    spec["preparation_sources"] = [resolve_record(r, all_roots) for r in spec["preparation_sources"]]
    spec["asset_dependencies"] = [mapping[r["path"]] for r in original_spec["asset_dependencies"]]
    spec["scene_sha256"] = sha(candidate / "initial.usda")
    spec["readiness"] = "PATH_RELOCATED_REQUIRES_FRESH_LOCAL_PHYSICAL_CONTROLS"
    # Retain original source state, kinematics, limits, checker and thresholds.
    spec["relocation_provenance"] = {"original_candidate": artifact(original_spec_path),
                                    "restorer": artifact(__file__), "original_scene_sha256": original_spec["scene_sha256"],
                                    "allowed_change": "External USD asset reference paths and artifact location records only",
                                    "historical_control_acceptance_transferred": False}
    if compatibility is not None:
        spec["relocation_provenance"]["runtime_compatibility"] = compatibility
        spec["relocation_provenance"]["allowed_change"] += "; explicitly recorded removal of obsolete ML package archive dependency"
    source_rel = spec["source"]["source_file"]
    source_sha = spec["source"]["source_sha256"]
    source_matches = [p / source_rel for p in asset_roots if (p / source_rel).is_file() and sha(p / source_rel) == source_sha]
    if not source_matches:
        raise ValueError("Exact archived numerical source bytes unavailable")
    save(candidate / "g1_candidate.json", spec)
    # All calls below are CPU preparation only. SimulationApp is never created.
    sys.path.insert(0, str(root / "scripts"))
    import prepare_arctic_g1_candidate as base
    base.preflight(candidate)
    controls = read(original / info["contract_member"])["controls"]
    command_rows, references = [], []
    for row in controls:
        old_job = read(original / relative_old(row["job"] + "/job.json"))
        if old_job["number"] != number:
            raise ValueError("Archived control belongs to another source")
        mode = old_job["mode"]
        if mode not in {"positive", "no_action", "wrong_action"}:
            raise ValueError("Unexpected archived control mode")
        job, episode, guard = output / "fresh_controls" / (mode + "_job"), output / "fresh_controls" / (mode + "_episode"), output / "fresh_controls" / (mode + "_guard")
        command = [str(cpu_python), str(root / "scripts/arctic_g1_grasp_run.py"), "prepare", "--prepared", str(candidate),
                   "--out", str(job), "--mode", mode,
                   "--contact-link", old_job["sensors"]["contact_body"].rsplit("/", 1)[-1],
                   "--thumb-contact-link", old_job["sensors"]["thumb_contact_body"].rsplit("/", 1)[-1],
                   "--object-part", old_job["sensors"]["grasp_object_part"]]
        original_plan = old_job["motor_plan_file"]
        if original_plan:
            command += ["--motor-plan", resolve_record(original_plan, all_roots)["path"]]
        log = output / f"prepare_{mode}.log"
        with log.open("x") as stream:
            result = subprocess.run(command, cwd=root, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"CPU native control preparation failed for {mode}; inspect {log}")
        fresh = read(job / "job.json")
        # Geometry, measured sensor definitions and authored reset must match.
        old_sensors = copy.deepcopy(old_job["sensors"])
        # The checker bytes/hash remain identical; its absolute pathname is
        # necessarily local in the freshly prepared sensor binding.
        if fresh["sensors"].get("config") != spec["original_checker"]["path"]:
            raise ValueError("Fresh sensor binding selects another checker")
        old_sensors["config"] = spec["original_checker"]["path"]
        if fresh["sensors"] != old_sensors or fresh["reset_state"] != old_job["reset_state"]:
            raise ValueError("Relocated scene changed sensor geometry or authored reset")
        if fresh["motor_plan"] != old_job["motor_plan"]:
            raise ValueError("Restoration changed the original engineering control plan")
        run_command = guarded_control_command(cpu_python, root, isaac_wrapper, lock, job, episode, guard)
        command_rows.append({"mode": mode, "status": "PREPARED_NOT_EXECUTED", "command": run_command,
                             "job": artifact(job / "job.json"), "sensor_geometry_unchanged": True,
                             "reset_unchanged": True, "motor_plan_unchanged": True})
        references.append({"job": str(job), "episode": str(episode), "guard": str(guard / "guard.json")})
    if {r["mode"] for r in command_rows} != {"positive", "no_action", "wrong_action"}:
        raise ValueError("Incomplete archived control set")
    save(output / "controls_manifest.json", references)
    result = {**info, "status": "CPU_PREPARED_AWAITING_FRESH_PHYSICAL_CONTROLS", "extracted_original": extracted,
              "prepared_scene": str(candidate), "controls_manifest": str(output / "controls_manifest.json"),
              "original_archive_untouched": sha(info["archive"]["path"]) == info["archive"]["sha256"],
              "derived_scene_sha256": spec["scene_sha256"], "relocated_asset_references": changed_paths,
              "scene_nonpath_bytes_unchanged": True, "numerical_source": artifact(source_matches[0]),
              "fresh_controls": command_rows, "model_calls": 0, "simulator_runs": 0,
              "historical_guard_commands_rewritten": False, "historical_scores_transferred": False}
    if compatibility is not None:
        result["runtime_compatibility"] = compatibility
    save(output / "restoration.json", result)
    return result


def verify(root, outputs):
    sys.path.insert(0, str(root / "scripts"))
    import arctic_g1_astra_policy as policy
    import prepare_arctic_g1_candidate as base
    rows, cases = [], []
    for output in outputs:
        result = read(output / "restoration.json")
        row = {"clip_id": result["clip_id"], "status": "BLOCKED", "source_identity": result["source_identity"]}
        try:
            spec = base.preflight(result["prepared_scene"])
            index = next(r for r in read(root / "motion_player/index.json")["samples"] if r["number"] == result["clip_id"])
            require_identity(spec, index)
            gate = policy.gate_controls(read(result["controls_manifest"]))
            if gate["condition"]["candidate_spec"] != base.artifact(Path(result["prepared_scene"]) / "g1_candidate.json"):
                raise ValueError("Fresh controls belong to a different candidate")
            row.update(status="PASS_SOURCE_BOUND_FRESH_CONTROLS", gate=gate)
            cases.append({"clip_id": result["clip_id"], "name": f"clip{result['clip_id']}_arctic_source_repair",
                          "embodiment": "g1", "prepared_scene": result["prepared_scene"], "controls_manifest": result["controls_manifest"]})
        except (OSError, ValueError, KeyError) as exc:
            row["reason"] = str(exc)
        rows.append(row)
    return {"status": "PASS" if len(cases) == len(outputs) else "BLOCKED", "samples": rows,
            "config": {"defaults": {"backend": "codex", "model": "gpt-6-astra", "reasoning_effort": "medium", "embodiment": "g1"}, "cases": cases}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--asset-root", type=Path, action="append")
    p.add_argument("--number", type=int, choices=sorted(ARCHIVES), action="append")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--restore", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--cpu-python", type=Path, default=Path(sys.executable))
    p.add_argument("--isaac-wrapper", type=Path)
    p.add_argument("--lock", type=Path)
    p.add_argument("--experience", type=Path,
                   help="Fresh Isaac 6 Kit experience; only removal of obsolete omni.isaac.ml_archive is permitted")
    args = p.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    numbers = args.number or sorted(ARCHIVES)
    assets = [r.resolve() for r in (args.asset_root or [root])]
    if args.restore:
        if not args.isaac_wrapper or not args.lock:
            p.error("--restore requires the existing --isaac-wrapper and shared --lock")
        # Preserve the venv executable pathname; resolving its symlink would
        # invoke the base interpreter without the installed USD dependency.
        result = {"samples": [restore(root, n, output / f"clip{n}", assets, cpu_python=args.cpu_python.absolute(),
                                     isaac_wrapper=args.isaac_wrapper.resolve(), lock=args.lock.resolve(),
                                     experience=args.experience) for n in numbers]}
        save(output / "restoration_summary.json", result)
    elif args.verify:
        result = verify(root, [output / f"clip{n}" for n in numbers])
        print(json.dumps(result, indent=2))
        return 0 if result["status"] == "PASS" else 2
    else:
        rows = [archive_info(root, n, assets) for n in numbers]
        result = {"status": "INVENTORY_ONLY_NOT_EXECUTED", "samples": rows}
        save(output, result)
    print(json.dumps({"status": result.get("status", "CPU_PREPARED_AWAITING_FRESH_PHYSICAL_CONTROLS"),
                      "clips": [r["clip_id"] for r in result["samples"]]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
