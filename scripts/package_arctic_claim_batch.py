#!/usr/bin/env python3
"""Audit B06's existing ARCTIC evidence and emit a media-reference registry.

This CPU-only command hashes delivered native files. It neither starts Isaac
nor copies/rebases a runtime package, and it never treats old kinematic replay
PASS as physical, autonomous, Astra, or persona success. Historical absolute
paths are evidence labels; they are never opened directly.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
from typing import Any


NUMBERS = tuple(range(404, 454))
INPUTS = {
    "index": "motion_player/index.json",
    "manifest": "manifests/arctic.json",
    "artifact_inventory": "reports/internal_data_delivery/arctic_artifacts.json",
    "source_inventory": "reports/internal_data_delivery/arctic_files.json",
    "review_bindings": "reports/arctic_expansion100_visual_review.json",
}
SHA256 = re.compile(r"[0-9a-f]{64}\Z")
SAMPLE_ID = re.compile(r"s(?:0[1-9]|10|7)/[a-z0-9]+_(?:grab|use)_\d+\Z")


class AuditError(ValueError):
    """An actionable evidence or path error, without a fabricated PASS."""


def safe_relative(value: Any) -> str:
    if not isinstance(value, str) or not value or "\\" in value or "\0" in value or ":" in value:
        raise AuditError("unsafe_relative_path")
    parts = value.split("/")
    if value.startswith("/") or any(p in ("", ".", "..") for p in parts) or parts[0] == ".git":
        raise AuditError("unsafe_relative_path")
    return value


def local_file(root: Path, relative: str, *, required: bool = True) -> Path | None:
    """Reject symlinks before resolving/opening any component, including root."""
    relative = safe_relative(relative)
    if root.is_symlink():
        raise AuditError("symlink_not_allowed")
    path = root
    for i, part in enumerate(relative.split("/")):
        path = path / part
        try:
            mode = path.lstat().st_mode
        except FileNotFoundError:
            if required:
                raise AuditError("missing_file: " + relative) from None
            return None
        if stat.S_ISLNK(mode):
            raise AuditError("symlink_not_allowed: " + relative)
        last = i == len(relative.split("/")) - 1
        if last and not stat.S_ISREG(mode):
            raise AuditError("not_regular_file: " + relative)
        if not last and not stat.S_ISDIR(mode):
            raise AuditError("parent_not_directory: " + relative)
    return path


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(root: Path, relative: str) -> dict:
    path = local_file(root, relative)
    try:
        value = json.loads(path.read_text())
    except (ValueError, UnicodeError) as exc:
        raise AuditError("invalid_json: " + relative) from exc
    if not isinstance(value, dict):
        raise AuditError("expected_json_object: " + relative)
    return value


def unique_rows(rows: Any, field: str, kind: str) -> dict:
    if not isinstance(rows, list):
        raise AuditError("missing_rows: " + kind)
    found = {}
    for row in rows:
        if not isinstance(row, dict) or field not in row:
            raise AuditError("invalid_row: " + kind)
        key = row[field]
        if not isinstance(key, (str, int)) or isinstance(key, bool) or key in found:
            raise AuditError("duplicate_or_invalid_identity: " + kind)
        found[key] = row
    return found


def load_inventory(*inventories: dict) -> dict[str, dict]:
    records = {}
    for inventory in inventories:
        own = set()
        for entry in inventory.get("files", []):
            if not isinstance(entry, dict):
                raise AuditError("invalid_inventory_entry")
            path = safe_relative(entry.get("path"))
            if path in own:
                raise AuditError("duplicate_inventory_path: " + path)
            own.add(path)
            if type(entry.get("bytes")) is not int or entry["bytes"] < 0 or not SHA256.fullmatch(str(entry.get("sha256", ""))):
                raise AuditError("invalid_inventory_hash_or_size: " + path)
            if path in records and any(records[path][k] != entry[k] for k in ("bytes", "sha256")):
                raise AuditError("conflicting_inventory_binding: " + path)
            records[path] = entry
    return records


def historical_local_path(value: Any) -> str | None:
    """Only relocate explicit repository roots; never guess a filename match."""
    if not isinstance(value, str) or not value or "\\" in value or "\0" in value:
        raise AuditError("invalid_historical_path")
    if not value.startswith("/"):
        return safe_relative(value)
    parts = PurePosixPath(value).parts
    if any(p in (".", "..") for p in parts):
        raise AuditError("unsafe_historical_path")
    candidates = []
    for i, part in enumerate(parts[:-1]):
        if part in ("persona_pilot_staging", "PersonaRobotBench") and parts[i + 1] in ("data", "reports", "examples"):
            candidates.append("/".join(parts[i + 1:]))
    if len(candidates) > 1:
        raise AuditError("ambiguous_historical_path")
    return safe_relative(candidates[0]) if candidates else None


def bound_file(root: Path, path: str, inventory: dict, verified: dict) -> dict:
    path = safe_relative(path)
    if path not in inventory:
        raise AuditError("file_not_in_delivery_inventory: " + path)
    if path not in verified:
        actual = local_file(root, path)
        expected = inventory[path]
        if actual.stat().st_size != expected["bytes"] or digest(actual) != expected["sha256"]:
            raise AuditError("hash_or_size_mismatch: " + path)
        verified[path] = {"path": path, "bytes": expected["bytes"], "sha256": expected["sha256"]}
    return verified[path]


def check_source_identity(row: dict, manifest: dict, review: dict, evidence: dict) -> None:
    sample, user = row["sample_id"], row["user_id"]
    object_name = sample.split("/")[1].split("_")[0]
    expected_sequence = "dataset_" + sample.replace("/", "_")
    if not SAMPLE_ID.fullmatch(sample) or user != sample.split("/")[0]:
        raise AuditError("invalid_source_identity")
    if row.get("dataset") != "arctic" or row.get("key") != "arctic/" + sample:
        raise AuditError("index_identity_mismatch")
    if manifest.get("user_id") != user or manifest.get("action") != row.get("action"):
        raise AuditError("manifest_identity_mismatch")
    subject = manifest.get("provenance", {}).get("source_subject_id")
    if subject is not None and subject != user:
        raise AuditError("manifest_source_subject_mismatch")
    for key, value in (("sample_id", sample), ("user_id", user), ("semantic_action", row["action"]), ("object_name", object_name)):
        if review.get(key) != value:
            raise AuditError("review_identity_mismatch: " + key)
    for key, value in (("sample_id", sample), ("user_id", user), ("source_dataset", "arctic"),
                       ("semantic_action", row["action"]), ("object_name", object_name), ("source_sequence_id", expected_sequence)):
        if key in evidence and evidence[key] != value:
            raise AuditError("replay_identity_mismatch: " + key)
    sources = evidence.get("source_files")
    if not isinstance(sources, list) or not sources:
        raise AuditError("missing_source_file_bindings")
    required_segment = "sequence_id=" + expected_sequence
    for source in sources:
        if not isinstance(source, dict) or not SHA256.fullmatch(str(source.get("sha256", ""))):
            raise AuditError("invalid_source_file_binding")
        path = source.get("path")
        if not isinstance(path, str) or required_segment not in PurePosixPath(path).parts:
            raise AuditError("source_sequence_identity_mismatch")
        # Reject traversal even when a correct sequence token is also present.
        relative = historical_local_path(path)
        if relative is None or not relative.startswith("data/v2d/"):
            raise AuditError("unmapped_source_motion_path")
    if evidence.get("explicit_persona", manifest.get("explicit_persona", {})) != manifest.get("explicit_persona", {}):
        raise AuditError("released_persona_metadata_mismatch")


def dependency_binding(root: Path, source: dict, inventory: dict, verified: dict) -> dict:
    path, expected = source.get("path"), source.get("sha256")
    if not SHA256.fullmatch(str(expected or "")):
        raise AuditError("invalid_dependency_hash")
    relative = historical_local_path(path)
    result = {"historical_path": path, "sha256": expected, "status": "MISSING_EXTERNAL_DEPENDENCY"}
    if relative is None:
        return result
    result["repository_path"] = relative
    if relative not in inventory:
        result["status"] = "NOT_IN_DELIVERY_INVENTORY"
        return result
    if inventory[relative]["sha256"] != expected:
        raise AuditError("dependency_inventory_hash_mismatch: " + relative)
    if local_file(root, relative, required=False) is None:
        result["status"] = "NOT_MATERIALIZED"
        return result
    bound_file(root, relative, inventory, verified)
    result["status"] = "VERIFIED"
    return result


def audit_batch(repo: Path, *, numbers: tuple[int, ...] = NUMBERS) -> dict:
    repo = Path(repo).absolute()
    if not repo.is_dir() or repo.is_symlink():
        raise AuditError("invalid_or_symlinked_repository_root")
    ancestor = Path(repo.anchor)
    for part in repo.parts[1:]:
        ancestor /= part
        if ancestor.is_symlink():
            raise AuditError("symlinked_repository_ancestor")
    if not numbers or len(set(numbers)) != len(numbers) or not set(numbers).issubset(NUMBERS):
        raise AuditError("invalid_B06_number_selection")
    inputs = {key: read_json(repo, path) for key, path in INPUTS.items()}
    index = unique_rows(inputs["index"].get("samples"), "number", "index")
    manifest = unique_rows(inputs["manifest"].get("samples"), "sample_id", "manifest")
    artifacts = unique_rows(inputs["artifact_inventory"].get("samples"), "sample_id", "artifact_inventory")
    reviews = unique_rows(inputs["review_bindings"].get("samples"), "sample_id", "review_bindings")
    inventory = load_inventory(inputs["artifact_inventory"], inputs["source_inventory"])
    selected = []
    for n in numbers:
        if n not in index or index[n].get("dataset") != "arctic":
            raise AuditError("missing_or_non_ARCTIC_claim_id: " + str(n))
        selected.append(index[n])
    if any(not isinstance(x.get("sample_id"), str) for x in selected):
        raise AuditError("invalid_selected_source_sample")
    if len({x.get("sample_id") for x in selected}) != len(selected):
        raise AuditError("duplicate_selected_source_sample")
    directories = []
    for row in selected:
        sample = row.get("sample_id")
        if sample not in manifest or sample not in artifacts or sample not in reviews:
            raise AuditError("missing_selected_source_binding: " + str(sample))
        directories.append(safe_relative(artifacts[sample].get("replay_directory")))
    if len(set(directories)) != len(directories) or any(a.startswith(b + "/") for a in directories for b in directories if a != b):
        raise AuditError("reused_or_overlapping_replay_directories")

    verified: dict[str, dict] = {}
    rows = []
    for row, directory in zip(selected, directories):
        sample, n = row["sample_id"], row["number"]
        historic, review = artifacts[sample], reviews[sample]
        result = {"number": n, "dataset": "arctic", "sample_id": sample, "user_id": row.get("user_id"),
                  "semantic_action": row.get("action"), "replay_directory": directory,
                  "historical_reported_status": historic.get("reported_status"),
                  "native_replay_integrity": "FAIL", "media_reference_status": "UNAVAILABLE",
                  "portable_runtime_status": "BLOCKED", "physics_task_success": "NOT_EVALUATED",
                  "astra_success": "NOT_EVALUATED", "persona_success": "NOT_EVALUATED",
                  "errors": [], "blockers": [], "verified_files": [], "dependencies": []}
        rows.append(result)
        try:
            entries = sorted(path for path in inventory if path.startswith(directory + "/"))
            if not entries:
                raise AuditError("missing_native_replay_inventory")
            for path in entries:
                result["verified_files"].append(bound_file(repo, path, inventory, verified))
            receipt_paths = {}
            for field in ("replay", "visual_review"):
                binding = review.get(field)
                if not isinstance(binding, dict):
                    raise AuditError("missing_review_receipt_binding: " + field)
                path = historical_local_path(binding.get("path"))
                if path is None:
                    raise AuditError("unmapped_historical_receipt_path: " + field)
                if field == "replay" and not path.startswith(directory + "/"):
                    raise AuditError("receipt_outside_bound_replay: " + field)
                if field == "visual_review" and path not in inventory:
                    result["historical_visual_review"] = {**binding, "status": "NOT_IN_DELIVERY_INVENTORY"}
                    result["blockers"].append("HISTORICAL_VISUAL_REVIEW_NOT_DELIVERED: " + path)
                    continue
                actual = bound_file(repo, path, inventory, verified)
                if binding.get("sha256") != actual["sha256"]:
                    raise AuditError("review_receipt_hash_mismatch: " + field)
                receipt_paths[field] = path
            evidence_path = receipt_paths["replay"]
            evidence = read_json(repo, evidence_path)
            visual = read_json(repo, receipt_paths["visual_review"]) if "visual_review" in receipt_paths else None
            check_source_identity(row, manifest[sample], review, evidence)
            frames, fps = evidence.get("source_frames"), evidence.get("source_fps")
            if type(frames) is not int or frames < 2 or isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0:
                raise AuditError("invalid_replay_clock")
            if evidence.get("frames_written") != frames or review.get("frames") != frames or evidence.get("full_sequence_replayed") is not True:
                raise AuditError("incomplete_replay_frames")
            if evidence.get("replay_kind") != "kinematic_state_replay" or evidence.get("status") != "PASS":
                raise AuditError("unexpected_native_replay_receipt")
            if evidence.get("physics_feasibility_evaluated") is not False:
                raise AuditError("unexpected_physics_scope")
            video = bound_file(repo, directory + "/replay.mp4", inventory, verified)
            if historical_local_path(evidence.get("video")) != video["path"]:
                raise AuditError("replay_video_path_mismatch")
            if evidence.get("video_sha256") != video["sha256"] or review.get("video", {}).get("sha256") != video["sha256"]:
                raise AuditError("replay_video_hash_mismatch")
            if visual is not None:
                visual_video = visual.get("video_sha256", visual.get("video", {}).get("sha256"))
                if visual_video != video["sha256"]:
                    raise AuditError("visual_review_video_hash_mismatch")
                if visual.get("status") not in {"PASS", "PASS_SAMPLED_ACTOR_VISIBILITY_ONLY"}:
                    raise AuditError("unexpected_historical_visual_review_status")
                for key, value in (("sample_id", sample), ("user_id", row["user_id"]), ("source_frames", frames)):
                    if key in visual and visual[key] != value:
                        raise AuditError("visual_review_identity_or_clock_mismatch: " + key)
                result["historical_visual_review"] = {"path": receipt_paths["visual_review"],
                    "sha256": review["visual_review"]["sha256"], "status": "VERIFIED_RECEIPT_BYTES",
                    "reported_review_status": visual["status"]}
            frames_path = local_file(repo, directory + "/frame_evidence.jsonl")
            with frames_path.open() as stream:
                count = 0
                for count, line in enumerate(stream, 1):
                    try:
                        frame = json.loads(line)
                    except ValueError as exc:
                        raise AuditError("invalid_frame_evidence") from exc
                    if not isinstance(frame, dict) or type(frame.get("source_frame")) is not int or frame["source_frame"] != count - 1:
                        raise AuditError("unordered_or_missing_source_frame")
            if count != frames:
                raise AuditError("source_frame_count_mismatch")
            urdfs = evidence.get("urdfs")
            if not isinstance(urdfs, dict) or set(urdfs) != {"left", "right", "object"}:
                raise AuditError("missing_runtime_URDF_bindings")
            for source in evidence["source_files"] + list(urdfs.values()) + review.get("released_hand_object_sources", []):
                result["dependencies"].append(dependency_binding(repo, source, inventory, verified))
            result["blockers"] += [x["status"] + ": " + x.get("repository_path", x["historical_path"])
                                   for x in result["dependencies"] if x["status"] != "VERIFIED"]
            # This command has not rewritten USD/URDF absolute references or
            # validated transitive runtime dependencies. Do not issue portable PASS.
            result["blockers"].append("RUNTIME_RELOCATION_AND_TRANSITIVE_ASSET_VALIDATION_NOT_PERFORMED")
            result.update(native_replay_integrity="PASS", media_reference_status="VERIFIED_NATIVE_VIDEO",
                          video=video, source_frames=frames, nominal_fps=fps,
                          clock_note="Upstream nominal fps; not measured capture timestamps.",
                          receipt=evidence_path,
                          released_explicit_persona=manifest[sample].get("explicit_persona", {}))
        except (AuditError, KeyError, TypeError, ValueError) as exc:
            result["errors"].append(str(exc))

    integrity = all(x["native_replay_integrity"] == "PASS" for x in rows)
    return {"schema": "arctic_claim_batch_media_registry_v1", "batch": "B06", "created_utc": datetime.now(timezone.utc).isoformat(),
            "status": "PARTIAL" if integrity else "FAIL", "native_replay_integrity": "PASS" if integrity else "FAIL",
            "claimed_numbers": list(NUMBERS), "audited_numbers": list(numbers), "selected_count": len(rows),
            "whole_claim_audited": tuple(sorted(numbers)) == NUMBERS,
            "scope": "CPU byte/identity audit and references to existing kinematic replay media; no new simulator, physics, model or persona trial.",
            "inputs": {key: {"path": path, "sha256": digest(local_file(repo, path))} for key, path in INPUTS.items()},
            "summary": {"integrity_pass": sum(x["native_replay_integrity"] == "PASS" for x in rows),
                        "verified_video_references": sum(x["media_reference_status"] == "VERIFIED_NATIVE_VIDEO" for x in rows),
                        "portable_runtime_pass": 0, "historical_reported_pass": sum(x["historical_reported_status"] == "PASS" for x in rows),
                        "unique_files_hashed": len(verified), "bytes_hashed": sum(x["bytes"] for x in verified.values())},
            "samples": rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", required=True, type=Path, help="Fresh ignored report path; refuses to overwrite.")
    args = parser.parse_args(argv)
    if args.out.exists() or args.out.is_symlink():
        parser.error("--out must be a fresh path")
    try:
        report = audit_batch(args.repo)
    except AuditError as exc:
        report = {"schema": "arctic_claim_batch_media_registry_v1", "batch": "B06", "status": "FAIL", "errors": [str(exc)]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for row in report.get("samples", []):
        if row.get("video"):
            row["video"]["href"] = os.path.relpath(args.repo.absolute() / row["video"]["path"], args.out.absolute().parent)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(json.dumps({k: report[k] for k in ("status", "native_replay_integrity", "summary") if k in report}))
    return 0 if report.get("native_replay_integrity") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
