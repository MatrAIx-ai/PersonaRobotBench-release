#!/usr/bin/env python3
"""Verify delivered pilot bytes; this does not validate physics or task success.

The default inventories are reports/internal_data_delivery/*_files.json and
*_artifacts.json. Files must be native, regular files inside this checkout:
symlinked data roots and symlinked descendants are deliberately rejected. Run
against a fresh checkout or the native delivery worktree, not a staging symlink.

With --git-index, also compare the raw file's Git blob SHA-1 with the index.
This detects Git attribute/filter transformations, including newline conversion.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
from typing import Any


class VerificationError(ValueError):
    """A bounded, non-sensitive verification failure."""


def checked_relative_path(value: Any) -> str:
    if not isinstance(value, str) or not value or "\\" in value or "\0" in value:
        raise VerificationError("unsafe_relative_path")
    parts = value.split("/")
    if value.startswith("/") or any(part in ("", ".", "..") for part in parts):
        raise VerificationError("unsafe_relative_path")
    if PurePosixPath(value).is_absolute() or parts[0] == ".git":
        raise VerificationError("unsafe_relative_path")
    return value


def regular_file(root: Path, relative: str) -> Path:
    """Reject symlinks before opening either a directory or the final file."""
    relative = checked_relative_path(relative)
    current = root
    for index, component in enumerate(relative.split("/")):
        current = current / component
        try:
            mode = current.lstat().st_mode
        except FileNotFoundError:
            raise VerificationError("missing_file") from None
        if stat.S_ISLNK(mode):
            raise VerificationError("symlink_not_allowed")
        if index == len(relative.split("/")) - 1:
            if not stat.S_ISREG(mode):
                raise VerificationError("not_regular_file")
        elif not stat.S_ISDIR(mode):
            raise VerificationError("parent_not_directory")
    return current


def file_hashes(path: Path, size: int) -> tuple[str, str]:
    sha256 = hashlib.sha256()
    git_sha1 = hashlib.sha1(b"blob " + str(size).encode("ascii") + b"\0")
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha256.update(chunk)
            git_sha1.update(chunk)
    return sha256.hexdigest(), git_sha1.hexdigest()


def load_git_index(root: Path) -> dict[str, tuple[str, str, str]]:
    try:
        output = subprocess.run(
            ["git", "-C", str(root), "ls-files", "--stage", "-z"],
            check=True, capture_output=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        raise VerificationError("cannot_read_git_index") from None
    records = {}
    for entry in output.split(b"\0"):
        if not entry:
            continue
        metadata, path = entry.split(b"\t", 1)
        mode, blob, stage = metadata.decode("ascii").split()
        name = os.fsdecode(path)
        if stage != "0" or name in records:
            records[name] = (mode, blob, "unmerged")
        else:
            records[name] = (mode, blob, stage)
    return records


def verify(
    repo: Path, inventories: list[Path] | None = None, git_index: bool = False,
) -> dict[str, Any]:
    root = repo.resolve(strict=True)
    if inventories is None:
        folder = root / "reports/internal_data_delivery"
        inventories = sorted(set(folder.glob("*_files.json")) | set(folder.glob("*_artifacts.json")))
    result: dict[str, Any] = {
        "schema": "internal_pilot_data_verification_v1",
        "status": "PASS",
        "scope": "file_size_sha256_and_optional_git_index_only",
        "git_index_checked": git_index,
        "inventory_count": len(inventories),
        "unique_files": 0,
        "verified_bytes": 0,
        "duplicate_records": 0,
        "datasets": {},
        "failures": [],
    }
    records: dict[str, dict[str, Any]] = {}
    invalid_paths: set[str] = set()

    def fail(dataset: str, path: str | None, reason: str) -> None:
        result["failures"].append({"dataset": dataset, "path": path, "reason": reason})
        result["status"] = "FAIL"

    if not inventories:
        fail("inventory", None, "no_inventories")
    for supplied in inventories:
        inventory = supplied if supplied.is_absolute() else root / supplied
        try:
            relative = inventory.relative_to(root).as_posix()
            inventory = regular_file(root, relative)
            data = json.loads(inventory.read_text(encoding="utf-8"))
        except (OSError, ValueError, VerificationError):
            fail("inventory", None, "invalid_or_unsafe_inventory")
            continue
        if not isinstance(data, dict) or not isinstance(data.get("files"), list):
            fail("inventory", relative, "invalid_inventory_structure")
            continue
        dataset = data.get("dataset", inventory.stem.rsplit("_", 1)[0])
        if not isinstance(dataset, str) or not dataset or len(dataset) > 128:
            fail("inventory", relative, "invalid_dataset_name")
            continue
        summary = result["datasets"].setdefault(dataset, {
            "unique_files": 0, "verified_files": 0, "failed_files": 0,
            "verified_bytes": 0, "status": "PASS",
        })
        for record in data["files"]:
            if not isinstance(record, dict):
                fail(dataset, None, "invalid_file_record")
                continue
            try:
                name = checked_relative_path(record.get("path"))
            except VerificationError as error:
                # Never echo an unvalidated path, which may be absolute/private.
                fail(dataset, None, str(error))
                continue
            size, digest = record.get("bytes"), record.get("sha256")
            if type(size) is not int or size < 0 or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                fail(dataset, name, "invalid_size_or_sha256")
                invalid_paths.add(name)
                continue
            if name in records:
                previous = records[name]
                result["duplicate_records"] += 1
                previous["datasets"].add(dataset)
                if (size, digest) != (previous["bytes"], previous["sha256"]):
                    invalid_paths.add(name)
                    fail(dataset, name, "conflicting_duplicate_record")
            else:
                records[name] = {"bytes": size, "sha256": digest, "datasets": {dataset}}

    index = {}
    index_error = None
    if git_index:
        try:
            index = load_git_index(root)
        except VerificationError as error:
            index_error = str(error)
            fail("git_index", None, index_error)

    result["unique_files"] = len(records)
    for name, record in sorted(records.items()):
        error = None
        try:
            if name in invalid_paths:
                raise VerificationError("invalid_or_conflicting_inventory_record")
            path = regular_file(root, name)
            size = path.stat().st_size
            if size != record["bytes"]:
                raise VerificationError("size_mismatch")
            digest, blob = file_hashes(path, size)
            if digest != record["sha256"]:
                raise VerificationError("sha256_mismatch")
            if git_index:
                if index_error:
                    raise VerificationError(index_error)
                if name not in index:
                    raise VerificationError("missing_from_git_index")
                mode, expected_blob, stage = index[name]
                if stage != "0":
                    raise VerificationError("unmerged_git_index")
                if mode not in ("100644", "100755"):
                    raise VerificationError("git_index_not_regular_file")
                if len(expected_blob) != 40:
                    raise VerificationError("git_index_requires_sha1_repository")
                if blob != expected_blob:
                    raise VerificationError("git_index_blob_mismatch")
        except VerificationError as failure:
            error = str(failure)
        except OSError:
            error = "file_read_error"
        if error is None:
            result["verified_bytes"] += record["bytes"]
        for dataset in sorted(record["datasets"]):
            summary = result["datasets"][dataset]
            summary["unique_files"] += 1
            if error:
                summary["failed_files"] += 1
                fail(dataset, name, error)
            else:
                summary["verified_files"] += 1
                summary["verified_bytes"] += record["bytes"]
    for failure in result["failures"]:
        if failure["dataset"] in result["datasets"]:
            result["datasets"][failure["dataset"]]["status"] = "FAIL"
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--inventory", type=Path, action="append",
                        help="Repeat for explicit repo-relative inventories; default: all delivery inventories.")
    parser.add_argument("--git-index", action="store_true",
                        help="Require exact raw bytes in the SHA-1 Git index.")
    parser.add_argument("--out", type=Path, help="Optional JSON report destination.")
    args = parser.parse_args()
    report = verify(args.repo, args.inventory, args.git_index)
    output = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output, encoding="utf-8")
    print(output, end="")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
