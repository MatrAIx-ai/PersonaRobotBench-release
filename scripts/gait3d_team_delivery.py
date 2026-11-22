#!/usr/bin/env python3
"""Audit or restore only hash-listed Gait3D files from an authorized local copy.

This tool never uploads, downloads source media, unpickles data, or overwrites
existing files. --data-root is the directory containing raw/, isaac/, and v2d/.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
PARTITION_URL = "https://raw.githubusercontent.com/Gait3D/Gait3D-Benchmark/cbbafe7c28b11da85aaabb2b5a4303503c82f70c/datasets/Gait3D/Gait3D.json"
GROUPS = ("selected", "parsing_selected", "replay", "retarget")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_path(root, relative):
    part = PurePosixPath(relative)
    if part.is_absolute() or ".." in part.parts or not part.parts or "\\" in relative:
        raise ValueError(f"Unsafe relative path: {relative}")
    path = root.joinpath(*part.parts)
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes data root: {relative}")
    current = root
    for component in part.parts:
        current /= component
        if current.is_symlink():
            raise ValueError(f"Symlink in transfer path: {relative}")
    return path


def file_record(path, data_root):
    relative = path.relative_to(data_root).as_posix()
    safe_path(data_root, relative)
    return {"path": relative, "bytes": path.stat().st_size, "sha256": sha(path)}


def folder_record(path, data_root):
    files = [file_record(p, data_root) for p in sorted(path.rglob("*")) if p.is_file()] if path.is_dir() else []
    return {"path": path.relative_to(data_root).as_posix(), "present": path.is_dir(),
            "file_count": len(files), "bytes": sum(f["bytes"] for f in files), "files": files}


def audit(data_root, selection, repo_root=ROOT):
    ids = json.loads(selection.read_text())["sample_ids"]
    if len(ids) != 50 or len(set(ids)) != 50:
        raise ValueError("The team request must contain exactly 50 distinct sequences")
    rows = json.loads((repo_root / "motion_player/index.json").read_text())["samples"]
    numbers = {r["sample_id"]: r for r in rows if r["dataset"] == "gait3d"}
    manifest = {s["sample_id"]: s for s in json.loads((repo_root / "manifests/gait3d.json").read_text())["samples"]}
    samples = []
    for sid in ids:
        if not re.fullmatch(r"\d{4}-camid\d+_videoid\d+-seq\d+", sid):
            raise ValueError("Invalid sequence ID")
        paths = {"selected": data_root / "raw/gait3d/selected" / sid,
                 "parsing_selected": data_root / "raw/gait3d/parsing_selected" / sid,
                 "replay": data_root / "isaac/gait3d_scale100" / sid / "current_quality_run01",
                 "retarget": data_root / "v2d/gait3d/scale100" / sid / "current_quality_run01"}
        groups = {k: folder_record(p, data_root) for k, p in paths.items()}
        issues = []
        for key, group in groups.items():
            if not group["present"] or not group["files"]:
                issues.append(f"missing_or_empty:{key}")
        source_index = paths["selected"] / "sequence_index.json"
        frame_count = None
        if source_index.is_file():
            index = json.loads(source_index.read_text())
            frame_count = len(index["frames"])
            found = {f["path"]: f for f in groups["selected"]["files"]}
            for frame in index["frames"]:
                name = (paths["selected"] / frame["file"]).relative_to(data_root).as_posix()
                actual = found.get(name)
                if not actual or actual["sha256"] != frame["sha256"] or actual["bytes"] != frame["bytes"]:
                    issues.append(f"source_frame_mismatch:{name}")
            if frame_count != index["expected_frames"] or frame_count != manifest[sid]["num_frames"]:
                issues.append("source_frame_count_mismatch")
        else:
            issues.append("missing:sequence_index.json")
        parsing_index = paths["parsing_selected"] / "parsing_index.json"
        if parsing_index.is_file():
            index = json.loads(parsing_index.read_text())
            target = paths["parsing_selected"] / index["file"]
            if not target.is_file() or sha(target) != index["sha256"] or target.stat().st_size != index["bytes"]:
                issues.append("parsing_hash_or_size_mismatch")
        else:
            issues.append("missing:parsing_index.json")
        replay_path = paths["replay"] / "replay_evidence.json"
        replay = json.loads(replay_path.read_text()) if replay_path.is_file() else {}
        review_path = paths["replay"] / "visual_review.json"
        review = json.loads(review_path.read_text()) if review_path.is_file() else {}
        video = paths["replay"] / "replay.mp4"
        if not video.is_file() or sha(video) != review.get("video_sha256"):
            issues.append("review_video_hash_mismatch_or_missing")
        if replay.get("frames_written") != frame_count or replay.get("status") != "PASS":
            issues.append("replay_record_incomplete")
        usd = paths["replay"] / "replay_scene.usda"
        absolute_refs = sum(name.startswith("/") for name in re.findall(r"@([^@]+)@", usd.read_text())) if usd.is_file() else None
        samples.append({"sample_id": sid, "user_id": sid.split("-")[0],
                        "clip_id": numbers.get(sid, {}).get("number"),
                        "inventory_status": "PASS" if not issues else "BLOCKED", "issues": issues,
                        "source_frame_count": frame_count, "groups": groups,
                        "recorded_replay_status": replay.get("status", "MISSING"),
                        "recorded_replay_kind": replay.get("replay_kind"),
                        "recorded_visual_review_scope": review.get("scope"),
                        "usd_absolute_reference_count": absolute_refs,
                        "motion_player_playback_available": bool(numbers.get(sid, {}).get("playback")),
                        "task_success": "NOT_EVALUATED", "persona_success": "NOT_EVALUATED"})
    partition = data_root / "raw/gait3d/partition.json"
    totals = {key: {"files": sum(s["groups"][key]["file_count"] for s in samples),
                    "bytes": sum(s["groups"][key]["bytes"] for s in samples)} for key in GROUPS}
    return {"schema_version": 1, "audited_at_utc": datetime.now(timezone.utc).isoformat(),
            "scope": "Exact requested team50; local file/hash audit, no new Isaac execution or VLM inference.",
            "selection": "configs/datasets/gait3d_team50.json", "sample_count": len(samples),
            "user_count": len({s["user_id"] for s in samples}),
            "inventory_status_counts": dict(Counter(s["inventory_status"] for s in samples)),
            "partition": file_record(partition, data_root) if partition.is_file() else None,
            "partition_source_url": PARTITION_URL, "totals": totals,
            "raw_distribution": "Restricted; release agreement section 3 permits internal copies at one site within the same organization, not general GitHub redistribution.",
            "retarget_distribution": "Robot-only derivatives are not explicitly named by section 3; permission for their general redistribution has not been established. They are not uploaded by this tool.",
            "agreement_urls": ["https://gait3d.github.io/resources/AgreementForGait3D.pdf", "https://gait3d.github.io/gait3d-parsing-hp/resources/AgreementForGait3D-Parsing.pdf"],
            "samples": samples}


def records(report, groups):
    if report.get("partition"):
        yield report["partition"]
    for sample in report["samples"]:
        for group in groups:
            yield from sample["groups"][group]["files"]


def matches(path, record):
    return path.is_file() and path.stat().st_size == record["bytes"] and sha(path) == record["sha256"]


def copy_verified(source, destination, record):
    if destination.exists():
        if matches(destination, record):
            return "already_present"
        raise ValueError(f"Refusing to overwrite mismatched file: {record['path']}")
    if not matches(source, record):
        raise ValueError(f"Source missing or hash mismatch: {record['path']}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".gait3d-copy-", dir=destination.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as out, source.open("rb") as stream:
            shutil.copyfileobj(stream, out)
        if not matches(temporary, record):
            raise ValueError("Source changed while being copied")
        os.link(temporary, destination)  # Exclusive creation: never clobber another writer.
    finally:
        temporary.unlink(missing_ok=True)
    return "copied"


def fetch_partition(data_root, record):
    destination = safe_path(data_root, record["path"])
    if destination.exists():
        if not matches(destination, record):
            raise ValueError("Existing official partition differs; refusing overwrite")
        return
    with urlopen(PARTITION_URL, timeout=30) as response:
        body = response.read(record["bytes"] + 1)
    if len(body) != record["bytes"] or hashlib.sha256(body).hexdigest() != record["sha256"]:
        raise ValueError("Public partition hash/size mismatch")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
        source = Path(folder) / "partition.json"
        source.write_bytes(body)
        copy_verified(source, destination, record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "check", "restore", "fetch-partition"))
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--source-data-root", type=Path, help="Authorized extracted/mounted copy containing raw/, isaac/, v2d/; no URLs")
    parser.add_argument("--authorized-internal-copy", action="store_true", help="Confirm your copy is permitted by the release agreements; this does not grant authorization")
    parser.add_argument("--report", type=Path, default=ROOT / "reports/gait3d_team50_delivery.json")
    parser.add_argument("--selection", type=Path, default=ROOT / "configs/datasets/gait3d_team50.json")
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=list(GROUPS))
    args = parser.parse_args()
    root = args.data_root.resolve()
    if args.action == "audit":
        report = audit(root, args.selection)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"samples": report["sample_count"], "status": report["inventory_status_counts"], "totals": report["totals"]}, indent=2))
        return
    report = json.loads(args.report.read_text())
    if args.action == "fetch-partition":
        fetch_partition(root, report["partition"])
        print("PASS: public official partition restored with pinned SHA256")
        return
    if args.action == "restore" and (not args.authorized_internal_copy or not args.source_data_root):
        parser.error("restore requires --source-data-root and --authorized-internal-copy; no dataset rights are granted by this tool")
    results = Counter()
    missing = []
    for record in records(report, args.groups):
        destination = safe_path(root, record["path"])
        if args.action == "restore":
            source = safe_path(args.source_data_root.resolve(), record["path"])
            results[copy_verified(source, destination, record)] += 1
        elif matches(destination, record):
            results["verified"] += 1
        else:
            missing.append(record["path"])
    print(json.dumps({"status": "PASS" if not missing else "MISSING_OR_MISMATCHED", "counts": dict(results), "missing_or_mismatched": missing}, indent=2))
    if missing:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
