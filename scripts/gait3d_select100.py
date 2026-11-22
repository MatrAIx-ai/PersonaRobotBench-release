#!/usr/bin/env python3
"""Freeze a bounded 50-user Gait3D expansion using local ZIP indexes only.

Preserves the pilot's ten sequences and official probe/gallery roles. This
script does not download media, deserialize predictions, or edit manifests.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import mmap
from pathlib import Path
import re

from gait3d_authorized_acquire import ROOT, CENTRAL, member_at, collect_members, save, sha, validate_selection
from gait3d_parsing_acquire import selected_members


def scan_pool(index, test_users):
    groups = {}
    expression = rb"3D_SMPLs/(\d{4})/(camid\d+_videoid\d+)/(seq\d+)/human_crop_f(\d+)\.npz"
    with index.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        for match in re.finditer(expression, data):
            uid = match[1].decode()
            if uid not in test_users:
                continue
            entry = member_at(data, match.start())
            if entry["name"].encode() != match.group():
                raise ValueError("Central member name boundary mismatch")
            sid = "-".join(v.decode() for v in match.group(1, 2, 3))
            value = groups.setdefault(sid, {"sample_id": sid, "user_id": uid, "frames": 0,
                                           "npz_bytes": 0, "compressed_npz_bytes": 0})
            value["frames"] += 1
            value["npz_bytes"] += entry["bytes"]
            value["compressed_npz_bytes"] += entry["compressed_bytes"]
    return groups


def parsing_pool(central):
    result, cursor = {}, 0
    while cursor < len(central):
        values = CENTRAL.unpack_from(central, cursor)
        if values[0] != b"PK\x01\x02":
            raise ValueError("Invalid parsing central header")
        entry = member_at(central, cursor + CENTRAL.size)
        match = re.fullmatch(r"Gait3D-parsing-64-64-pkl/(\d{4})/(camid\d+_videoid\d+)/(seq\d+)/[^/]+\.pkl", entry["name"])
        if match:
            sid = "-".join(match.group(1, 2, 3))
            if sid in result:
                raise ValueError("Duplicate parsing sequence")
            result[sid] = entry
        cursor += CENTRAL.size + values[10] + values[11] + values[12]
    if cursor != len(central):
        raise ValueError("Parsing central size mismatch")
    return result


def choose_pairs(pool, partition, preserved, parsing_ids, sample_limit=100):
    """Deterministic metadata-only choice; never rank by recovered behavior."""
    validate_selection(preserved, 10, partition)
    selected = [dict(pool[s["sample_id"]], source_partition=s["source_partition"]) for s in preserved]
    if any(s["sample_id"] not in parsing_ids for s in selected):
        raise ValueError("A preserved sample has no parsing source")
    users = {s["user_id"] for s in selected}
    probes = set(partition["PROBE_SET"])
    recordings = lambda rows, role: {s["sample_id"].split("-")[1] for s in rows if s["source_partition"] == role}
    probe_pool, gallery_pool = recordings(selected, "PROBE_SET"), recordings(selected, "GALLERY_SET")
    probe_frequencies = Counter(s.split("-")[1] for s in probes)
    by_user = defaultdict(list)
    for sample in pool.values():
        by_user[sample["user_id"]].append(sample)
    rejected = Counter()
    for sid in partition["PROBE_SET"]:
        uid, recording, _ = sid.split("-")
        if uid in users:
            continue
        if sid not in pool or sid not in parsing_ids or pool[sid]["frames"] < 4:
            rejected["missing_or_short_probe"] += 1
            continue
        if recording in gallery_pool:
            rejected["probe_recording_in_gallery_pool"] += 1
            continue
        options = [s for s in by_user[uid] if s["sample_id"] not in probes
                   and s["sample_id"].split("-")[1] not in probe_pool | {recording}
                   and s["sample_id"] in parsing_ids and s["frames"] >= 4]
        def priority(sample):
            rec = sample["sample_id"].split("-")[1]
            return (rec.split("_")[0] == recording.split("_")[0], rec not in gallery_pool,
                    probe_frequencies[rec], sample["sample_id"])
        options.sort(key=priority)
        if not options:
            rejected["no_disjoint_gallery"] += 1
            continue
        gallery = options[0]
        selected.extend([dict(pool[sid], source_partition="PROBE_SET"),
                         dict(gallery, source_partition="GALLERY_SET")])
        users.add(uid)
        probe_pool.add(recording)
        gallery_pool.add(gallery["sample_id"].split("-")[1])
        if len(selected) == sample_limit:
            break
    validate_selection(selected, sample_limit, partition)
    return selected, dict(rejected)


def totals(samples):
    return {"sample_count": len(samples), "user_count": len({s["user_id"] for s in samples}),
            "smpl_frames": sum(s["frames"] for s in samples),
            "npz_bytes": sum(s["npz_bytes"] for s in samples),
            "compressed_npz_bytes": sum(s["compressed_npz_bytes"] for s in samples),
            "parsing_pkl_bytes": sum(s["parsing_member"]["bytes"] for s in samples),
            "compressed_parsing_pkl_bytes": sum(s["parsing_member"]["compressed_bytes"] for s in samples),
            "min_sequence_frames": min(s["frames"] for s in samples),
            "max_sequence_frames": max(s["frames"] for s in samples)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--audit-dir", type=Path, default=Path("outputs/gait3d_scale100"))
    parser.add_argument("--preserve-manifest", type=Path, default=Path("manifests/pilot10/gait3d.json"))
    args = parser.parse_args()
    root = args.root.resolve()
    output = root / args.audit_dir
    raw = root / "data/raw/gait3d"
    partition_path = raw / "partition.json"
    partition = json.loads(partition_path.read_text())
    preserved_path = root / args.preserve_manifest
    preserved_records = json.loads(preserved_path.read_text())["samples"]
    preserved = [{"sample_id": s["sample_id"], "user_id": s["user_id"],
                  "source_partition": s["provenance"]["source_partition"]} for s in preserved_records]
    if any(s["provenance"]["annotation_sha256"] != sha(partition_path) for s in preserved_records):
        raise ValueError("Official partition differs from the preserved pilot provenance")
    smpl = raw / "archive_index/smpl.central.bin"
    parsing = raw / "archive_index/parsing_pkls.central.bin"
    for path in (smpl, parsing):
        if sha(path) != json.loads(path.with_suffix(".json").read_text())["sha256"]:
            raise ValueError("Cached central-directory SHA256 mismatch")
    pool = scan_pool(smpl, set(partition["TEST_SET"]))
    parsing_data = parsing.read_bytes()
    parsed = parsing_pool(parsing_data)
    selected, rejected = choose_pairs(pool, partition, preserved, set(parsed))
    members = collect_members(smpl, sorted({s["user_id"] for s in selected}))
    parsing_members = selected_members(parsing_data, [s["sample_id"] for s in selected], 100)
    for sample in selected:
        entries = members[sample["sample_id"]]
        if len(entries) != sample["frames"] or sum(e["bytes"] for e in entries) != sample["npz_bytes"]:
            raise ValueError("Selected central member scan inconsistent")
        sample["entries"] = entries
        sample["parsing_member"] = parsing_members[sample["sample_id"]]
    ids = {s["sample_id"] for s in preserved}
    selection = {"sample_limit": 100, "pilot_phase": "expanded_100",
                 "status": "FROZEN_LOCAL_INDEX_VERIFIED_NO_NEW_MEDIA_YET",
                 "selection_rule": "Preserve all pilot10 IDs/roles. In official probe order, add users with both SMPL and Parsing and >=4 SMPL frames; exclude each complete opposite recording pool. Gallery preference: different camera, existing gallery recording, lower official-probe recording frequency, lexicographic sequence ID. No behavior/quality/identity-score selection.",
                 "preserved_manifest": str(args.preserve_manifest), "preserved_manifest_sha256": sha(preserved_path),
                 "preserved_sample_ids": sorted(ids), "partition_sha256": sha(partition_path),
                 "smpl_central_sha256": sha(smpl), "parsing_central_sha256": sha(parsing),
                 "samples": selected,
                 "probe_recordings": sorted({s["sample_id"].split("-")[1] for s in selected if s["source_partition"] == "PROBE_SET"}),
                 "gallery_recordings": sorted({s["sample_id"].split("-")[1] for s in selected if s["source_partition"] == "GALLERY_SET"}),
                 "scanned_rejections": rejected,
                 "totals100": totals(selected), "incremental90": totals([s for s in selected if s["sample_id"] not in ids])}
    save(output / "selection.json", selection)
    report = {k: v for k, v in selection.items() if k != "samples"}
    report["samples"] = [{k: v for k, v in s.items() if k != "entries"} for s in selected]
    report["cached_index_bytes_reused"] = smpl.stat().st_size + parsing.stat().st_size
    save(output / "candidate100_assessment.json", report)
    print(json.dumps({"status": "PASS", "selection": str(output / "selection.json"),
                      "totals100": selection["totals100"], "incremental90": selection["incremental90"]}, indent=2))


if __name__ == "__main__":
    main()
