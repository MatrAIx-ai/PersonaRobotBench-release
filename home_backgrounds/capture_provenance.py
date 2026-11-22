"""Validate capture hashes across the documented task-directory relocation.

Captured source hashes remain capture-time facts. A relocated layer is accepted
only when reversing its recorded asset-path edits reproduces those exact bytes
and each edited asset still points to the same relocated repository file.
"""
from functools import lru_cache
import hashlib
import json
from pathlib import Path, PurePosixPath
import posixpath
import re


ROOT = Path(__file__).resolve().parents[1]
RELOCATION = ROOT / "home_backgrounds/task_directory_relocation.json"
ASSET_PATH = re.compile(rb"@([^@\r\n]*)@")


@lru_cache(maxsize=1)
def relocation_manifest():
    return json.loads(RELOCATION.read_text()) if RELOCATION.is_file() else {}


def relocated_path(path):
    """Resolve a recorded path without rewriting its historical capture hash."""
    path = Path(path)
    if path.is_absolute():
        path = path.relative_to(ROOT)
    mapping = relocation_manifest().get("directory_map", {})
    parts = path.parts
    if parts and parts[0] in mapping:
        path = Path(mapping[parts[0]], *parts[1:])
    result = (ROOT / path).resolve()
    if not result.is_relative_to(ROOT):
        raise ValueError("Capture dependency is outside the repository: " + str(path))
    return result


def _relocated_target(path, directory_map):
    parts = PurePosixPath(path).parts
    if parts and parts[0] in directory_map:
        return str(PurePosixPath(directory_map[parts[0]], *parts[1:]))
    return path


def capture_hash_matches(path, expected):
    """Accept unchanged bytes or a verified asset-path-only relocation.

    A source already stale before relocation remains a mismatch. This function
    cannot certify changes to geometry, physics, materials or camera settings.
    """
    path = relocated_path(path)
    if not path.is_file():
        return False
    content = path.read_bytes()
    actual = hashlib.sha256(content).hexdigest()
    if actual == expected:
        return True
    manifest = relocation_manifest()
    relative = str(path.relative_to(ROOT))
    record = manifest.get("changed_layers", {}).get(relative)
    if (not record or record["previous_sha256"] != expected
            or record["sha256"] != actual):
        return False
    mapping = manifest["directory_map"]
    reverse = {}
    for edit in record["asset_path_changes"]:
        old, new = edit["previous"], edit["current"]
        previous_target = posixpath.normpath(posixpath.join(
            str(PurePosixPath(record["previous_path"]).parent), old))
        current_target = posixpath.normpath(posixpath.join(
            str(PurePosixPath(relative).parent), new))
        if _relocated_target(previous_target, mapping) != current_target:
            return False
        if new.encode() in reverse and reverse[new.encode()] != old.encode():
            return False
        reverse[new.encode()] = old.encode()
    reconstructed = ASSET_PATH.sub(
        lambda match: b"@" + reverse.get(match[1], match[1]) + b"@", content)
    return hashlib.sha256(reconstructed).hexdigest() == expected
