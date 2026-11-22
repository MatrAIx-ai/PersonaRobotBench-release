#!/usr/bin/env python3
"""Acquire explicitly bounded 10 or 100 Gait3D-Parsing PKLs without deserializing.

The optional2D files have no verified original-frame correspondence. Their
array order must never be used to align them to3D source filename indices.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path, PurePosixPath
import zlib

from gait3d_authorized_acquire import (ROOT, CENTRAL, LOCAL, MAX_RANGE,
                                     RangeArchive, central_location,
                                     decode_member, member_at, save, sha, authorization_file, validate_selection)


def selected_members(central, sample_ids, sample_limit=10):
    if sample_limit not in (10, 100) or len(sample_ids) != sample_limit or len(set(sample_ids)) != sample_limit:
        raise ValueError("Require the explicitly bounded 10 or 100 selected sample IDs")
    allowed = {tuple(s.split("-")): s for s in sample_ids}
    selected = {s: [] for s in sample_ids}
    cursor = 0
    while cursor < len(central):
        values = CENTRAL.unpack_from(central, cursor)
        if values[0] != b"PK\x01\x02":
            raise ValueError("Invalid parsing ZIP central entry")
        entry = member_at(central, cursor + CENTRAL.size)
        name = PurePosixPath(entry["name"])
        if name.is_absolute() or ".." in name.parts:
            raise ValueError("Unsafe ZIP member path")
        if name.suffix.lower() == ".pkl":
            for start in range(len(name.parts) - 3):
                sid = allowed.get(tuple(name.parts[start:start + 3]))
                if sid is not None:
                    selected[sid].append(entry)
                    break
        cursor += CENTRAL.size + values[10] + values[11] + values[12]
    if cursor != len(central) or any(len(entries) != 1 for entries in selected.values()):
        raise ValueError("Expected exactly one original parsing PKL for each selected sequence")
    return {sid: entries[0] for sid, entries in selected.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--sample-limit", type=int, choices=(10, 100), default=10)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--audit-dir", type=Path, default=Path("outputs/gait3d_access"))
    parser.add_argument("--catalog-dir", type=Path,
                        help="Private authorized catalog directory; default data/raw/gait3d/authorization, then outputs/gait3d_access")
    args = parser.parse_args()
    root = args.root.resolve()
    audit = (root / args.audit_dir).resolve()
    audit.mkdir(parents=True, exist_ok=True)
    if args.sample_limit == 100 and (not args.selection or audit == root / "outputs/gait3d_access"):
        parser.error("100-sequence acquisition requires --selection and a separate --audit-dir")
    raw = root / "data/raw/gait3d"
    catalog_dir = args.catalog_dir.resolve() if args.catalog_dir else None
    catalog_path = authorization_file(root, "parsing_folder.json", catalog_dir)
    selection_path = root / args.selection if args.selection else audit / "selection.json"
    if not selection_path.is_file():
        parser.error("Run gait3d_authorized_acquire.py --phase index (or all) first to freeze the exact ten sequences")
    frozen = json.loads(selection_path.read_text())
    selection = frozen["samples"]
    partition_path = raw / "partition.json"
    partition = json.loads(partition_path.read_text()) if partition_path.exists() else None
    if args.sample_limit == 100 and (partition is None or frozen.get("partition_sha256") != sha(partition_path)):
        raise ValueError("Frozen selection official-partition SHA256 mismatch")
    validate_selection(selection, args.sample_limit, partition)
    source = next(f for f in json.loads(catalog_path.read_text())["files"]
                  if f["title"] == "Gait3D-parsing-64-64-pkl.zip")
    archive = RangeArchive([source], audit / "parsing_ranges.jsonl")
    tail_path = audit / "parsing_pickle_zip.tail.bin"
    historical_tail = root / "outputs/gait3d_access/parsing_pickle_zip.tail.bin"
    if not tail_path.exists() and historical_tail.exists():
        tail_path = historical_tail
    if not tail_path.exists():
        tail_path.write_bytes(archive.read(archive.starts[-1] - 65557, 65557, "Parsing ZIP end metadata"))
    location = central_location(tail_path.read_bytes())
    if location["disk"] != 0 or location["bytes"] > 64 * 1024 * 1024:
        raise ValueError("Parsing central directory is not a small single-volume index")
    central = raw / "archive_index/parsing_pkls.central.bin"
    if not central.exists():
        central.parent.mkdir(parents=True, exist_ok=True)
        temp = central.with_suffix(".tmp")
        with temp.open("wb") as stream:
            for offset in range(0, location["bytes"], MAX_RANGE):
                stream.write(archive.read(location["offset"] + offset,
                                         min(MAX_RANGE, location["bytes"] - offset), "Parsing ZIP central metadata"))
        os.replace(temp, central)
    if central.stat().st_size != location["bytes"]:
        raise ValueError("Cached parsing central directory size mismatch")
    if args.sample_limit == 100 and frozen.get("parsing_central_sha256") != sha(central):
        raise ValueError("Frozen parsing central-directory SHA256 mismatch")
    save(central.with_suffix(".json"), {**location, "sha256": sha(central), "source_archive": source["title"]})
    members = selected_members(central.read_bytes(), [s["sample_id"] for s in selection], args.sample_limit)
    results = []
    for sample in selection:
        sid = sample["sample_id"]
        entry = members[sid]
        if args.sample_limit == 100 and sample.get("parsing_member") != entry:
            raise ValueError("Frozen parsing member differs from the verified central directory")
        if entry["bytes"] > 10 * 1024 * 1024:
            raise ValueError("Selected parsing PKL exceeds the bounded10MiB member budget")
        directory = raw / "parsing_selected" / sid
        directory.mkdir(parents=True, exist_ok=True)
        dest = directory / PurePosixPath(entry["name"]).name
        if not dest.exists():
            position = archive.position(entry["disk"], entry["offset"])
            header = LOCAL.unpack(archive.read(position, LOCAL.size, f"{sid}: parsing local header"))
            length = LOCAL.size + header[9] + header[10] + entry["compressed_bytes"]
            data = decode_member(archive.read(position, length, f"{sid}: selected parsing PKL"), 0, entry)
            temp = dest.with_suffix(".pkl.tmp")
            temp.write_bytes(data)
            os.replace(temp, dest)
        data = dest.read_bytes()
        if len(data) != entry["bytes"] or zlib.crc32(data) & 0xffffffff != entry["crc32"]:
            raise ValueError("Existing parsing member size/CRC mismatch")
        record = {"sample_id": sid, "user_id": sample["user_id"], "source_dataset": "Gait3D-Parsing",
                  "status": "DOWNLOADED_VERIFIED_PKL_NOT_DESERIALIZED", "source_partition": sample["source_partition"],
                  "source_archive": source["title"], "source_member": entry["name"],
                  "file": dest.name, "bytes": len(data), "sha256": sha(dest), "crc32": f"{entry['crc32']:08x}",
                  "frame_count": None, "frame_alignment_to_3d": "UNKNOWN_NOT_ASSUMED",
                  "original_frame_indices_available": False, "pickle_deserialized": False,
                  "ordinal_alignment_to_3d_permitted": False, "source_dataset_url": "https://gait3d.github.io/",
                  "license": "Authorized local research data; no public upload or redistribution."}
        index_path = directory / "parsing_index.json"
        if index_path.exists():
            if json.loads(index_path.read_text()) != record:
                raise ValueError("Completed parsing index differs from the frozen selected member")
        else:
            save(index_path, record)
        results.append({**record, "path": str(dest.relative_to(root))})
        print(json.dumps({"sample_id": sid, "bytes": len(data), "path": str(dest)}), flush=True)
    save(audit / "parsing_acquisition.json", {
        "status": "PASS_TEN_SELECTED_PKLS_NO_FRAME_ALIGNMENT_CLAIM" if args.sample_limit == 10 else "PASS_100_SELECTED_PKLS_NO_FRAME_ALIGNMENT_CLAIM", "samples": results,
        "sample_count": len(results), "pkl_bytes": sum(r["bytes"] for r in results),
        "central_directory_bytes": central.stat().st_size,
        "network_bytes_this_invocation": archive.network_bytes, "requests_this_invocation": archive.requests,
        "range_audit": str(audit / "parsing_ranges.jsonl"), "pickle_deserialized": False,
        "downloaded_full_archive": False, "frame_alignment_to_3d": "UNKNOWN_NOT_ASSUMED"})


if __name__ == "__main__":
    main()
