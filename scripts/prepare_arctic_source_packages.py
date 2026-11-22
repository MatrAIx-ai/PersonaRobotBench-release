#!/usr/bin/env python3
"""Build fresh exact-source ARCTIC grasp candidates from existing local data.

CPU preparation only: source motion is never rewritten, and no control outcome
is inherited. Small metadata snapshots and hash-verified hardlinks make the
native builder's confined asset root portable without duplicating datasets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import sys

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def artifact(path):
    path = Path(path).absolute()
    return dict(path=str(path), bytes=path.stat().st_size, sha256=digest(path))


def save(path, data):
    with Path(path).open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def relative_path(value):
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError("Require a confined relative resource path")
    return Path(*path.parts)


def stage_file(source, destination, *, expected_sha256, expected_bytes=None, hardlink=False):
    """Authenticate bytes before staging; never overwrite or copy raw assets."""
    source, destination = Path(source).resolve(strict=True), Path(destination)
    original = artifact(source)
    if original["sha256"] != expected_sha256 or (expected_bytes is not None and original["bytes"] != expected_bytes):
        raise ValueError("Source differs from released/delivery byte evidence: " + str(source))
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if hardlink:
        # Cross-filesystem copies must be an explicit user choice, never a
        # silent fallback that duplicates the selected raw data.
        os.link(source, destination)
    else:
        with destination.open("xb") as stream:
            stream.write(source.read_bytes())
    staged = artifact(destination)
    if any(staged[key] != original[key] for key in ("bytes", "sha256")):
        raise ValueError("Source changed during staging")
    return dict(source=original, staged=staged, method="same_filesystem_hardlink" if hardlink else "metadata_snapshot")


def delivery_inventory(root):
    records = {}
    for name in ("arctic_artifacts.json", "arctic_files.json"):
        value = read(root / "reports/internal_data_delivery" / name)
        for row in value["files"]:
            relative_path(row["path"])
            if row["path"] in records and any(records[row["path"]][k] != row[k] for k in ("sha256", "bytes")):
                raise ValueError("Conflicting independent delivery hashes")
            records[row["path"]] = row
    return records


def geometry_admitted(value):
    """A legacy purpose-filtered screen is not complete collision admission."""
    return (value.get("status") == "NO_POSITIVE_VOLUME_ROBOT_SCENE_INPUT_OVERLAP"
            and value.get("ignored_enabled_geometry_count") == 0
            and value.get("narrow_phase_positive_overlap_pairs") == []
            and value.get("ambiguous_pairs") == []
            and value.get("unsupported_enabled_colliders") == [])


def stage_resources(metadata_root, data_root, output, numbers, *, intent="grab"):
    """Stage only selected source files, actor dependencies and small metadata."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import arctic_grab_registry as registry

    if intent not in ("grab", "use"):
        raise ValueError("Explicit grab/use source intent is required")

    output.mkdir(parents=True, exist_ok=False)
    index = read(metadata_root / "motion_player/index.json")["samples"]
    deliveries = read(metadata_root / "reports/internal_data_delivery/arctic_artifacts.json")["samples"]
    inventory = delivery_inventory(metadata_root)
    records, staged = [], set()

    def add(source_root, relative, expected, hardlink=False):
        relative = relative_path(relative)
        if str(relative) in staged:
            return
        records.append(stage_file(source_root / relative, output / relative, expected_sha256=expected["sha256"],
                                  expected_bytes=expected.get("bytes"), hardlink=hardlink))
        staged.add(str(relative))

    for relative in ("motion_player/index.json", "manifests/arctic.json", "reports/internal_data_delivery/arctic_artifacts.json",
                     "reports/internal_data_delivery/arctic_files.json", registry.PORTABLE_RIGHT_HAND):
        add(metadata_root, relative, artifact(metadata_root / relative))
    for number in numbers:
        source = next(r for r in index if r["number"] == number)
        if source["dataset"] != "arctic" or not source["action"].startswith(intent + " "):
            raise ValueError("Preparation cannot replace a different dataset/action criterion")
        row = next(r for r in deliveries if r["sample_id"] == source["sample_id"])
        folder = str(relative_path(row["replay_directory"]))
        receipt_relative = folder + "/replay_evidence.json"
        add(data_root, receipt_relative, inventory[receipt_relative])
        receipt = read(data_root / receipt_relative)
        prefix = folder + "/converted_assets/"
        for relative in sorted(path for path in inventory if path.startswith(prefix)):
            add(data_root, relative, inventory[relative], hardlink=True)
        raw = receipt["source_files"]
        if len(raw) != 1:
            raise ValueError("Expected one exact native robot sequence")
        relative = registry._historical_relative(raw[0]["path"], "data/v2d")
        if inventory[relative]["sha256"] != raw[0]["sha256"]:
            raise ValueError("Receipt and delivery disagree on numerical source bytes")
        add(data_root, relative, inventory[relative], hardlink=True)
        family = source["action"].removeprefix(intent + " ")
        relative = "data/v2d/arctic_authorized_pilot/human_motion_data/arctic/object_assets/urdfs/arctic/" + family + ".urdf"
        add(data_root, relative, {"sha256": registry.OBJECT_URDF_SHA256[family]}, hardlink=True)
        relative = "success_check/configs/task_configs/arctic/" + source["sample_id"] + ".json"
        if intent == "grab":
            add(metadata_root, relative, artifact(metadata_root / relative))
        elif (metadata_root / relative).exists():
            raise ValueError("A source-use checker requires explicit review; it cannot be silently discarded")
    # Existing public engineering fixtures are auxiliary, never model inputs.
    recipe_root = "motion_player/task_models/candidates/clip_412/"
    if intent == "grab":
        recipe = read(metadata_root / recipe_root / "recipe.json")
        for relative in (recipe_root + "recipe.json", *[recipe_root + value["path"] for value in recipe["engineering_control_fixtures"].values()]):
            add(metadata_root, relative, artifact(metadata_root / relative))
    save(output / "staging_provenance.json", dict(schema_version="arctic_selected_resource_staging/1", files=records,
        raw_motion_modified=False, source_timestamps_modified=False, raw_data_copies=0))
    return records


def prepare(metadata_root, data_root, output, numbers, reference_candidate=None, *, intent="grab"):
    sys.path.insert(0, str(ROOT / "scripts"))
    import arctic_grab_registry as registry
    import prepare_arctic_g1_candidate as candidate
    import arctic_g1_grasp_run as physical
    import prepare_arctic_g1_ketchup_family as ketchup
    from audit_arctic_g1_initial_collisions import audit as geometry_audit
    import prepare_arctic_g1_sources as use_sources

    if intent not in ("grab", "use"):
        raise ValueError("Explicit grab/use source intent is required")
    allowed = set(registry.CANDIDATES) - {412, 425} if intent == "grab" else {
        row["number"] for row in read(metadata_root / "motion_player/index.json")["samples"]
        if row["dataset"] == "arctic" and row["action"].startswith("use ")}
    if not numbers or len(numbers) != len(set(numbers)) or set(numbers) - allowed:
        raise ValueError("Use distinct currently registered eligible source IDs; existing 412/425 are preserved")
    output.mkdir(parents=True, exist_ok=False)
    builder_snapshot = output / "builder_snapshot.py"
    builder_snapshot.write_bytes(Path(__file__).read_bytes())
    resources = output / "resources"
    staging = stage_resources(metadata_root, data_root, resources, numbers, intent=intent)
    rows = []
    for number in numbers:
        folder = output / f"clip{number}"
        try:
            resolved = registry.resolve_grab(resources, number) if intent == "grab" else use_sources.resolve(resources, number, independent_delivery=True)
            if intent == "use":
                folder.mkdir()
                prepared = folder / "candidate"
                use_sources.prepare(resources, prepared, number=number, independent_delivery=True)
                plans = {}
            elif reference_candidate is not None and number in ketchup.ELIGIBLE:
                built = ketchup.prepare(resources, folder, number=number, reference_candidate=reference_candidate)
                if "candidate" not in built:
                    rows.append(dict(number=number, status=built["status"], report=str(folder / "engineering_transfer.json")))
                    continue
                prepared = Path(built["candidate"])
                plans = {mode: folder / f"{mode}_motor_plan.json" for mode in ("positive", "wrong_action")}
            else:
                folder.mkdir()
                prepared = folder / "candidate"
                candidate.prepare(resources, prepared, number=number)
                plans = {}
            spec = candidate.preflight(prepared) if intent == "grab" else use_sources.preflight(prepared)
            if spec["source"]["source_sha256"] != resolved["state"]["source_sha256"] or spec["source"]["source_sample"]["sample_id"] != resolved["identity"]["sample_id"]:
                raise ValueError("Constructed candidate is not this exact source")
            geometry = geometry_audit(prepared)
            save(folder / "complete_geometry_audit.json", geometry)
            if not geometry_admitted(geometry):
                rows.append(dict(number=number, status="CPU_GEOMETRY_REQUIRES_AUTHORED_PLACEMENT",
                    source_identity=resolved["identity"], candidate=str(prepared),
                    candidate_spec=artifact(prepared / "g1_candidate.json"),
                    geometry_audit=artifact(folder / "complete_geometry_audit.json"),
                    source_arrays_changed=False, timestamps_changed=False, jobs={}, simulator_runs=0, model_calls=0))
                continue
            jobs = {}
            for mode in (() if intent == "use" else ("no_action", *plans)):
                job = folder / (mode + "_job")
                physical.prepare(prepared, job, mode=mode, motor_plan=plans.get(mode), selected="right_index_PP", opposing="right_thumb_elastomer", part="base")
                jobs[mode] = str(job)
            rows.append(dict(number=number, source_identity=resolved["identity"], source_frames=resolved["source_frames"],
                source=artifact(resources / resolved["state"]["source_file"]), candidate=str(prepared),
                candidate_spec=artifact(prepared / "g1_candidate.json"), jobs=jobs,
                geometry_audit=artifact(folder / "complete_geometry_audit.json"),
                status="SOURCE_SCENE_NEEDS_AUTHORED_USE_TASK_INTERFACE" if intent == "use" else
                       "THREE_CONTROLS_PREPARED_NOT_EXECUTED" if len(jobs) == 3 else "SOURCE_SCENE_AND_NO_ACTION_PREPARED",
                source_arrays_changed=False, timestamps_changed=False, source_persona_outcome="NOT_VALIDATED",
                control_outcomes_transferred=False, task_outcome="NOT_EVALUATED", model_calls=0, simulator_runs=0))
        except Exception as exc:
            import traceback
            folder.mkdir(exist_ok=True)
            (folder / "preparation_error.txt").write_text(traceback.format_exc())
            rows.append(dict(number=number, status="CPU_PREPARATION_FAILED", reason=f"{type(exc).__name__}: {exc}"))
    for row in staging:
        if artifact(row["source"]["path"]) != row["source"] or artifact(row["staged"]["path"]) != row["staged"]:
            raise ValueError("Source/staged bytes changed during CPU preparation")
    summary = dict(schema_version="arctic_fresh_source_packages/1", status="CPU_PREPARATION_ONLY", samples=rows,
        builder=artifact(builder_snapshot), resources=str(resources), source_intent=intent, original_motion_modified=False, new_simulations=0, new_model_calls=0,
        runtime_environment={"PRB_ARCTIC_REGISTRY_B05": os.environ.get("PRB_ARCTIC_REGISTRY_B05", "0")},
        scope="Source-bound authored manipulation scenes; auxiliary engineering controls are not original human trajectories or persona evidence")
    save(output / "preparation_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-root", type=Path, default=ROOT)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--number", type=int, action="append", required=True)
    parser.add_argument("--ketchup-reference-candidate", type=Path)
    parser.add_argument("--intent", choices=("grab", "use"), default="grab")
    args = parser.parse_args()
    result = prepare(args.metadata_root.resolve(), args.data_root.resolve(), args.output.absolute(), args.number,
                     args.ketchup_reference_candidate, intent=args.intent)
    print(json.dumps({"status": result["status"], "samples": [{k: r.get(k) for k in ("number", "status", "reason")} for r in result["samples"]]}))


if __name__ == "__main__":
    main()
