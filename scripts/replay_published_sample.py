#!/usr/bin/env python3
"""Validate or replay a portable real-human sample without V2D or model weights.

Validation needs only NumPy. Rendering additionally needs Isaac Sim 6 and
FFmpeg. Replay measures supplied kinematic states, not physical task success.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile
import xml.etree.ElementTree as ET

import numpy as np


DEFAULT_SAMPLE = Path(__file__).resolve().parents[1] / "examples/real_human/actionsense_s00_slice"

# The first published inventory included the collection's mutable README. Keep
# its original hash and bytes intact, while allowing that shared index to evolve.
# This exact inventory/entry binding applies only to documentation, never to a
# motion, mesh, metadata, URDF, or other replay dependency. The snapshot is the
# byte-exact README from Git commit 51f19f5556b005dccc365d3734a8789dbc808359.
DOCUMENTATION_RELOCATIONS = {
    ("237c4b5c4744de21aacfeccd230a7579dc06e4358d04cdb8eea24ad10a3366f4", "../README.md"):
        ("d30022dd12a91de291a96cf3f6cc624b3ec2bc05d35c26450c30fe47b2535147",
         "documentation/original_collection_readme.md"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def no_symlinks(path: Path) -> Path:
    """Check lexical components before resolving, including a symlink before '..'."""
    path = path.absolute()
    current = Path(path.anchor)
    for part in path.parts[1:]:
        current /= part
        if current.is_symlink():
            raise ValueError(f"Symlink is not allowed: {current}")
    return path.resolve()


def bounded_path(base: Path, value: str, boundary: Path, *, directory=False) -> Path:
    if not isinstance(value, str) or not value or Path(value).is_absolute() or ":" in value or "\\" in value:
        raise ValueError(f"Expected a relative portable path: {value!r}")
    path = no_symlinks(base / value)
    if not path.is_relative_to(boundary):
        raise ValueError(f"Path escapes the published sample collection: {value}")
    if not (path.is_dir() if directory else path.is_file()):
        raise ValueError(f"Missing {'directory' if directory else 'file'}: {value}")
    return path


def validate_sample(sample: Path, end_frame: int | None = None):
    """Return validated metadata, engine arrays/URDFs, and a validation report."""
    sample = no_symlinks(Path(sample))
    if not sample.is_dir():
        raise ValueError(f"Sample directory does not exist: {sample}")
    boundary = sample.parent
    checksum_path = bounded_path(sample, "checksums.json", boundary)
    checksums = json.loads(checksum_path.read_text())
    entries = checksums.get("files") if isinstance(checksums, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError("checksums.json must contain a nonempty files list")
    inventory_digest = sha256(checksum_path)
    documentation_relocations = []
    listed = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Invalid checksum entry")
        size, digest = entry.get("bytes"), entry.get("sha256")
        if type(size) is not int or size < 0 or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"Invalid size/SHA256 entry: {entry.get('path')}")
        source_path = entry.get("path")
        if not isinstance(source_path, str):
            raise ValueError(f"Expected a relative portable path: {source_path!r}")
        relocation = DOCUMENTATION_RELOCATIONS.get((inventory_digest, source_path))
        if relocation is not None:
            expected_digest, snapshot = relocation
            if digest != expected_digest:
                raise ValueError("Original documentation checksum binding does not match")
            path = bounded_path(sample, snapshot, boundary)
            documentation_relocations.append({
                "original_path": source_path, "validated_path": snapshot,
                "sha256": digest, "bytes": size,
                "reason": "Byte-exact original documentation snapshot; shared index may evolve",
            })
        else:
            path = bounded_path(sample, source_path, boundary)
        if path == checksum_path or path in listed:
            raise ValueError("Checksum list contains itself or a duplicate file")
        if path.stat().st_size != size or sha256(path) != digest:
            raise ValueError(f"Size/SHA256 mismatch: {entry['path']}")
        listed[path] = entry

    def dependency(base, value):
        path = bounded_path(base, value, boundary)
        if path not in listed:
            raise ValueError(f"Dependency is not listed in checksums.json: {path}")
        return path

    metadata_path = dependency(sample, "sample.json")
    metadata = json.loads(metadata_path.read_text())
    if not isinstance(metadata, dict) or type(metadata.get("schema_version")) is not int or metadata["schema_version"] != 1:
        raise ValueError("Expected sample schema_version 1")
    if metadata.get("dataset") not in ("actionsense", "autsl", "wlasl"):
        raise ValueError("This sample schema supports actionsense, autsl and wlasl")
    hand_only = metadata["dataset"] in ("autsl", "wlasl")
    actors = ("left", "right") if hand_only else ("left", "right", "object")
    for field in ("sample_id", "user_id", "semantic_action"):
        if not isinstance(metadata.get(field), str) or not metadata[field].strip():
            raise ValueError(f"Missing sample field: {field}")
    if hand_only:
        if "object_name" not in metadata or metadata["object_name"] is not None:
            raise ValueError("Hand-only signing samples require object_name=null")
    elif not isinstance(metadata.get("object_name"), str) or not metadata["object_name"].strip():
        raise ValueError("ActionSense requires a named rigid object")
    count, fps = metadata.get("frames"), metadata.get("fps")
    if type(count) is not int or count < 2 or type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Require at least two frames and a finite positive fps")
    end = count if end_frame is None else end_frame
    if type(end) is not int or not 2 <= end <= count:
        raise ValueError("end-frame must be between 2 and the source frame count (exclusive end index)")
    bounded_path(sample, metadata.get("assets_root"), boundary, directory=True)
    paths, names = metadata.get("urdfs"), metadata.get("joint_names")
    if not isinstance(paths, dict) or set(paths) != set(actors):
        raise ValueError(f"Expected exactly these actor URDFs: {', '.join(actors)}")
    if not isinstance(names, dict) or set(names) != {"left", "right"}:
        raise ValueError("Expected left and right joint_names")
    link_names = metadata.get("link_names")
    if "link_names" in metadata and (not isinstance(link_names, dict) or set(link_names) != {"left", "right"}):
        raise ValueError("Optional link_names must contain both left and right hands")
    urdfs = {actor: dependency(sample, path) for actor, path in paths.items()}
    for actor, path in urdfs.items():
        root = ET.parse(path).getroot()
        if root.tag != "robot":
            raise ValueError(f"Invalid URDF root: {actor}")
        movable = [joint.get("name") for joint in root.findall("joint") if joint.get("type") != "fixed"]
        if any(not name for name in movable) or len(set(movable)) != len(movable):
            raise ValueError(f"Invalid URDF movable joint names: {actor}")
        if actor == "object":
            if movable:
                raise ValueError("This portable sample requires a rigid object URDF")
        else:
            joint_names = names[actor]
            if (not isinstance(joint_names, list) or not joint_names
                    or any(not isinstance(name, str) or not name for name in joint_names)
                    or len(set(joint_names)) != len(joint_names)
                    or set(joint_names) != set(movable)):
                raise ValueError(f"Joint names do not match {actor} URDF movable joints")
            if link_names is not None:
                actor_links = link_names[actor]
                urdf_links = {link.get("name") for link in root.findall("link")}
                if (not isinstance(actor_links, list) or not actor_links
                        or any(not isinstance(name, str) or not name for name in actor_links)
                        or len(set(actor_links)) != len(actor_links)
                        or not set(actor_links).issubset(urdf_links)):
                    raise ValueError(f"Invalid link_names for {actor} URDF")
        meshes = root.findall(".//mesh")
        if not meshes:
            raise ValueError(f"URDF has no mesh geometry: {actor}")
        for mesh in meshes:
            dependency(path.parent, mesh.get("filename"))
        for texture in root.findall(".//texture"):
            dependency(path.parent, texture.get("filename"))

    motion = dependency(sample, metadata.get("motion"))
    shapes = {f"{actor}_{field}": (count, width)
              for actor in actors
              for field, width in (("position", 3), ("quaternion", 4))}
    shapes.update({f"{actor}_joints": (count, len(names[actor])) for actor in ("left", "right")})
    shapes["timestamps"] = (count,)
    if link_names is not None:
        shapes.update({f"{actor}_{field}": (count, len(link_names[actor]), width)
                       for actor in ("left", "right")
                       for field, width in (("link_positions", 3), ("link_wxyz", 4))})
    with np.load(motion, allow_pickle=False) as archive:
        if set(archive.files) != set(shapes):
            raise ValueError("Motion NPZ fields do not match the published schema")
        values = {}
        for key, shape in shapes.items():
            value = archive[key]
            if value.shape != shape or value.dtype.kind != "f" or not np.isfinite(value).all():
                raise ValueError(f"Invalid motion shape/type/finite values: {key}; expected {shape}")
            expected_dtype = "float64" if key == "timestamps" or "_link_" in key else "float32"
            if value.dtype != np.dtype(expected_dtype):
                raise ValueError(f"Replay values must preserve {expected_dtype}: {key}")
            if key.endswith(("_quaternion", "_link_wxyz")) and not np.allclose(np.linalg.norm(value, axis=-1), 1, rtol=0, atol=1e-4):
                raise ValueError(f"Quaternions must be normalized wxyz: {key}")
            values[key] = value
    timestamps = values["timestamps"]
    # WLASL 13697/24946/50039/56842 have original 1/90000 s time bases
    # at 24000/1001 fps (data/raw/wlasl/videos/*.ffprobe.json). Their saved
    # source PTS differ from nominal time by up to 5.556e-6 s: half a tick,
    # plus nanosecond serialization rounding. Allow 10 us for signing only;
    # preserve the supplied timestamps and keep ActionSense's 1 us contract.
    timestamp_tolerance = 1e-5 if hand_only else 1e-6
    nominal_timestamps = np.arange(count) / fps
    if np.any(np.diff(timestamps) <= 0) or not np.allclose(timestamps, nominal_timestamps, rtol=0, atol=timestamp_tolerance):
        raise ValueError("Timestamps must be ordered nominal arange(frames)/fps seconds")
    arrays = {actor: {field: values[f"{actor}_{field}"] for field in ("position", "quaternion")}
              for actor in actors}
    for actor in ("left", "right"):
        arrays[actor].update(joints=values[f"{actor}_joints"], joint_names=names[actor])
        if link_names is not None:
            arrays[actor].update(link_names=link_names[actor],
                                 link_positions=values[f"{actor}_link_positions"],
                                 link_wxyz=values[f"{actor}_link_wxyz"])
    report = {
        "status": "VALIDATED", "replay_kind": "kinematic_state_replay",
        "dataset": metadata["dataset"], "sample_id": metadata["sample_id"],
        "user_id": metadata["user_id"], "semantic_action": metadata["semantic_action"],
        "robot_embodiment": "dual Sharpa Wave floating hands", "object_name": metadata["object_name"],
        "physics_feasibility_evaluated": False, "reconstruction_evaluated": False,
        "persona_task_success_evaluated": False, "support_geometry_included": False,
        "primary_metric": {"status": "NOT_EVALUATED", "value": None},
        "source_frames": count, "requested_frames": end, "source_fps": float(fps),
        "frames_written": 0, "articulated_object": False,
        "timestamp_basis": "nominal arange(frames)/fps; not measured capture timestamps",
        "timestamp_tolerance_s": timestamp_tolerance,
        "maximum_nominal_timestamp_deviation_s": float(np.max(np.abs(timestamps - nominal_timestamps))),
        "validated_files": len(listed), "checksums_sha256": inventory_digest,
        "documentation_relocations": documentation_relocations,
        "source_files": [{"path": str(p), "sha256": sha256(p)} for p in (metadata_path, motion)],
        "urdfs": {actor: {"path": str(p), "sha256": sha256(p)} for actor, p in urdfs.items()},
    }
    if hand_only:
        report.update(semantic_sign_correctness_evaluated=False,
                      timestamp_basis="source presentation timestamps relative to the first frame; nominal rate checked within 1e-5 s")
    return metadata, arrays, urdfs, report


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    parser.add_argument("--output", type=Path, help="Empty output directory; required for rendering")
    parser.add_argument("--end-frame", type=int, help="Exclusive end index, between 2 and the source frame count")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--validate-only", action="store_true", help="Check the bundle with NumPy, without importing Isaac")
    args = parser.parse_args(argv)
    try:
        if min(args.width, args.height) < 16 or args.width % 2 or args.height % 2:
            raise ValueError("Video dimensions must be even numbers >= 16")
        if args.output is not None:
            args.output = no_symlinks(args.output)
            if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
                raise ValueError("Use an empty output directory to exclude stale success evidence")
        elif not args.validate_only:
            raise ValueError("--output is required for rendering")
        _, arrays, urdfs, report = validate_sample(args.sample, args.end_frame)
    except (ValueError, OSError, ET.ParseError) as exc:
        parser.error(str(exc))
    if args.validate_only:
        print(json.dumps(report, indent=2))
        return
    from replay_v2d_isaac6 import replay_prepared

    report.update(status="RUNNING", engine="Isaac Sim 6")
    # The engine's assets argument only controls an optional support-stage lookup.
    # An empty temporary root prevents unlisted neighboring geometry from loading.
    with tempfile.TemporaryDirectory(prefix="published-sample-support-") as support_root:
        replay_prepared(args, arrays, urdfs, report, Path(support_root))


if __name__ == "__main__":
    main()
