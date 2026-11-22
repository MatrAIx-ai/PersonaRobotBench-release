#!/usr/bin/env python3
"""Restore a local team archive using the committed, per-file SHA-256 inventory.

The archive contains regular files relative to data/, without a leading data/
directory. Download authentication is deliberately outside this script. Existing
equal files are retained; conflicting files and links are never overwritten.
All archive contents are verified in temporary storage before installation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tarfile
import tempfile


CHUNK = 1024 * 1024
DEFAULT_MAX_FILES = 20_000
DEFAULT_MAX_BYTES = 2 * 1024**3


def safe_name(value: str) -> str:
    if (not isinstance(value, str) or not value or "\\" in value
            or "\x00" in value or any(p in ("", ".", "..") for p in value.split("/"))
            or ":" in value.split("/")[0]):
        raise ValueError(f"Unsafe relative member path: {value!r}")
    return value


def load_inventory(path: Path, max_files: int, max_bytes: int) -> dict:
    if max_files < 1 or max_bytes < 1:
        raise ValueError("Archive limits must be positive")
    document = json.loads(path.read_text())
    records = [document["partition"]]
    for sample in document["samples"]:
        for group in sample["groups"].values():
            records.extend(group["files"])
    expected = {}
    total = 0
    for record in records:
        name = safe_name(record["path"])
        size, digest = record["bytes"], record["sha256"]
        if name in expected:
            raise ValueError(f"Duplicate inventory member: {name}")
        if type(size) is not int or size < 0:
            raise ValueError(f"Invalid inventory size: {name}")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"Invalid inventory SHA-256: {name}")
        expected[name] = {"bytes": size, "sha256": digest}
        total += size
        if len(expected) > max_files or total > max_bytes:
            raise ValueError("Inventory exceeds configured count/size limit")
    for name in expected:
        parts = name.split("/")
        if any("/".join(parts[:i]) in expected for i in range(1, len(parts))):
            raise ValueError(f"Inventory file also used as a directory: {name}")
    return expected


def _parent_fd(root_fd: int, name: str, create: bool) -> int | None:
    """Open each directory without following any descendant symlinks."""
    fd = os.dup(root_fd)
    try:
        for part in name.split("/")[:-1]:
            if create:
                try:
                    os.mkdir(part, 0o755, dir_fd=fd)
                except FileExistsError:
                    pass
            try:
                next_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            except FileNotFoundError:
                if not create:
                    os.close(fd)
                    return None
                raise
            os.close(fd)
            fd = next_fd
        return fd
    except BaseException:
        os.close(fd)
        raise


def _existing_matches(root_fd: int, name: str, record: dict) -> bool:
    parent_fd = _parent_fd(root_fd, name, create=False)
    if parent_fd is None:
        return False
    try:
        try:
            fd = os.open(name.split("/")[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                         dir_fd=parent_fd)
        except FileNotFoundError:
            return False
        with os.fdopen(fd, "rb") as source:
            info = os.fstat(source.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size != record["bytes"]:
                raise ValueError(f"Existing destination is not an equal regular file: {name}")
            digest = hashlib.sha256()
            for chunk in iter(lambda: source.read(CHUNK), b""):
                digest.update(chunk)
            if digest.hexdigest() != record["sha256"]:
                raise ValueError(f"Existing destination SHA-256 mismatch: {name}")
        return True
    finally:
        os.close(parent_fd)


def restore(archive: Path, data_root: Path, inventory: Path,
            max_files: int = DEFAULT_MAX_FILES, max_bytes: int = DEFAULT_MAX_BYTES) -> dict:
    expected = load_inventory(inventory, max_files, max_bytes)
    # The caller may deliberately supply the repository's data -> staging link.
    # Resolve that one root once; all descendant links are prohibited.
    root = data_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    added = kept = 0
    try:
        for name, record in expected.items():
            _existing_matches(root_fd, name, record)
        with tempfile.TemporaryDirectory(prefix=".gait3d-restore-", dir=root) as temporary:
            staging = Path(temporary)
            staged = {}
            total = 0
            # Stream bounded file payloads; never use TarFile.extract/extractall.
            with tarfile.open(archive, mode="r|gz") as source:
                for member in source:
                    name = safe_name(member.name)
                    if name in staged:
                        raise ValueError(f"Duplicate archive member: {name}")
                    if name not in expected:
                        raise ValueError(f"Unexpected archive member: {name}")
                    if not member.isfile() or member.issparse():
                        raise ValueError(f"Archive member is not an ordinary regular file: {name}")
                    record = expected[name]
                    if member.size != record["bytes"]:
                        raise ValueError(f"Archive size mismatch: {name}")
                    total += member.size
                    if len(staged) + 1 > max_files or total > max_bytes:
                        raise ValueError("Archive exceeds configured count/size limit")
                    target = staging / str(len(staged))
                    stream = source.extractfile(member)
                    if stream is None:
                        raise ValueError(f"Archive has no payload: {name}")
                    digest = hashlib.sha256()
                    received = 0
                    with stream, target.open("xb") as output:
                        while True:
                            chunk = stream.read(min(CHUNK, record["bytes"] - received + 1))
                            if not chunk:
                                break
                            received += len(chunk)
                            if received > record["bytes"]:
                                raise ValueError(f"Archive payload exceeds expected size: {name}")
                            digest.update(chunk)
                            output.write(chunk)
                    if received != record["bytes"] or digest.hexdigest() != record["sha256"]:
                        raise ValueError(f"Archive payload size/SHA-256 mismatch: {name}")
                    staged[name] = target
            missing = set(expected) - set(staged)
            if missing:
                raise ValueError(f"Archive is missing {len(missing)} inventoried files; first: {min(missing)}")
            # Recheck the whole destination after verification, before adding files.
            for name, record in expected.items():
                _existing_matches(root_fd, name, record)
            for name, temporary_file in staged.items():
                if _existing_matches(root_fd, name, expected[name]):
                    kept += 1
                    continue
                parent_fd = _parent_fd(root_fd, name, create=True)
                try:
                    # Atomic no-clobber installation; a concurrent writer cannot
                    # cause us to overwrite an existing destination.
                    try:
                        os.link(temporary_file, name.split("/")[-1], dst_dir_fd=parent_fd,
                                follow_symlinks=False)
                        added += 1
                    except FileExistsError:
                        if not _existing_matches(root_fd, name, expected[name]):
                            raise ValueError(f"Concurrent destination conflict: {name}")
                        kept += 1
                finally:
                    os.close(parent_fd)
    finally:
        os.close(root_fd)
    return {"status": "PASS", "archive": str(archive), "data_root": str(root),
            "inventory": str(inventory),
            "inventory_sha256": hashlib.sha256(inventory.read_bytes()).hexdigest(),
            "files_verified": len(expected), "bytes_verified": sum(r["bytes"] for r in expected.values()),
            "files_added": added, "equal_files_kept": kept}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--inventory", type=Path, default=Path("reports/gait3d_team50_delivery.json"))
    parser.add_argument("--max-files", type=int, default=DEFAULT_MAX_FILES)
    parser.add_argument("--max-total-bytes", type=int, default=DEFAULT_MAX_BYTES)
    args = parser.parse_args()
    try:
        result = restore(args.archive, args.data_root, args.inventory, args.max_files, args.max_total_bytes)
    except (ValueError, OSError, KeyError, TypeError, tarfile.TarError) as error:
        print(json.dumps({"status": "FAIL", "error": str(error)}, indent=2))
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
