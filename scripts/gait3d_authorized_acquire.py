#!/usr/bin/env python3
"""Acquire an explicitly bounded 10 or 100 Gait3D sequences by verified ZIP ranges.

No archive-wide media transfer, pickle loading, model inference or manifest
publication is performed. Drive folder records and downloads stay ignored.
"""
from __future__ import annotations

import argparse
import bisect
from collections import Counter
import hashlib
import json
import mmap
import os
from pathlib import Path
import re
import struct
import time
import zlib

import requests


ROOT = Path(__file__).resolve().parents[1]
CENTRAL = struct.Struct("<4s6H3L5H2L")
LOCAL = struct.Struct("<4s5H3L2H")
MAX_RANGE = 8 * 1024 * 1024
USERS = ("0002", "0007", "0011", "0017", "0028")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(MAX_RANGE), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temp, path)


def authorization_file(root, name, catalog_dir=None):
    """Find private authorization inputs without embedding their Drive IDs."""
    directories = ([catalog_dir] if catalog_dir is not None else
                   [root / "data/raw/gait3d/authorization", root / "outputs/gait3d_access"])
    for directory in directories:
        path = directory / name
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Missing authorized local {name}; place the author-provided folder catalog in "
        "data/raw/gait3d/authorization/ or pass --catalog-dir. Catalogs are intentionally not in Git.")


def probe_seed(root, audit, catalog_dir=None):
    previous_path = audit / "selection.json"
    if previous_path.is_file():
        previous = json.loads(previous_path.read_text())
        if previous.get("previous_metadata_only_samples"):
            return previous["previous_metadata_only_samples"], str(previous_path), True
    try:
        snapshot = authorization_file(root, "previous_metadata_only_manifest.json", catalog_dir)
    except FileNotFoundError:
        snapshot = None
    if snapshot is not None:
        return [s["sample_id"] for s in json.loads(snapshot.read_text())["samples"]], str(snapshot), True
    partition = root / "data/raw/gait3d/partition.json"
    if partition.is_file():
        return json.loads(partition.read_text())["PROBE_SET"][:10], str(partition), True
    manifest_path = root / "manifests/gait3d.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") == "metadata_only":
        return [s["sample_id"] for s in manifest["samples"]], str(manifest_path), True
    # A clean clone contains the accepted manifest, but not the ignored old
    # snapshot. Preserve its explicit probe roles instead of silently taking a
    # same-user gallery row as the probe. Do not label these as the old ten IDs.
    probes = [s["sample_id"] for s in manifest["samples"]
              if s.get("split") == "PROBE_SET"
              or s.get("provenance", {}).get("source_partition") == "PROBE_SET"]
    if not set(USERS).issubset({s.split("-")[0] for s in probes}):
        raise ValueError("Provide the original metadata snapshot or official partition.json to identify all five probes")
    return probes, str(manifest_path), False


class RangeArchive:
    def __init__(self, parts, audit_path, get=requests.get):
        self.parts, self.audit_path, self.get = parts, audit_path, get
        self.starts = [0]
        for part in parts:
            self.starts.append(self.starts[-1] + int(part["size"]))
        self.network_bytes = 0
        self.requests = 0

    def position(self, disk, offset):
        if not 0 <= disk < len(self.parts) or not 0 <= offset < int(self.parts[disk]["size"]):
            raise ValueError("Invalid ZIP disk/offset")
        return self.starts[disk] + offset

    def read(self, start, count, purpose):
        if count < 1 or start < 0 or start + count > self.starts[-1]:
            raise ValueError("Range outside known archive volumes")
        output = bytearray()
        while count:
            disk = bisect.bisect_right(self.starts, start) - 1
            part = self.parts[disk]
            offset = start - self.starts[disk]
            length = min(count, MAX_RANGE, self.starts[disk + 1] - start)
            end = offset + length - 1
            expected = f"bytes {offset}-{end}/{part['size']}"
            request_started = time.time()
            for attempt in range(4):
                with self.get("https://drive.usercontent.google.com/download",
                              params={"id": part["id"], "export": "download", "confirm": "t"},
                              headers={"Range": f"bytes={offset}-{end}", "Accept-Encoding": "identity"},
                              stream=True, timeout=(20, 90)) as response:
                    # Refuse every nonexact response before reading its body.
                    # Temporary server errors may retry this identical range.
                    transient = response.status_code in (429, 500, 502, 503, 504)
                    if transient:
                        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
                        with self.audit_path.with_suffix(".retries.jsonl").open("a") as log:
                            log.write(json.dumps({"archive_part": part["title"], "start": offset, "end": end,
                                                  "status": response.status_code, "body_bytes_read": 0,
                                                  "attempt": attempt + 1, "timestamp": time.time()}) + "\n")
                    if not transient or attempt == 3:
                        if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                            raise RuntimeError(f"Refusing nonexact HTTP206 range for {part['title']}: "
                                               f"{response.status_code}, {response.headers.get('Content-Range')}")
                        body = response.raw.read(length + 1)
                        if len(body) != length:
                            raise RuntimeError("Range body length mismatch")
                        break
                time.sleep(2 ** attempt)
            record = {"archive_part": part["title"], "drive_file_id": part["id"],
                      "start": offset, "end": end, "bytes": length, "status": 206,
                      "content_range": expected, "sha256": hashlib.sha256(body).hexdigest(),
                      "purpose": purpose}
            record.update(timestamp=time.time(), elapsed_seconds=time.time() - request_started)
            self.audit_path.parent.mkdir(parents=True, exist_ok=True)
            with self.audit_path.open("a") as stream:
                stream.write(json.dumps(record) + "\n")
            self.network_bytes += length
            self.requests += 1
            output.extend(body)
            count -= length
            start += length
        return bytes(output)


def central_location(tail):
    end = tail.rfind(b"PK\x05\x06")
    if end < 0:
        raise ValueError("ZIP end record missing")
    values = struct.unpack_from("<4s4H2LH", tail, end)
    if end + 22 + values[-1] != len(tail):
        raise ValueError("ZIP end comment length mismatch")
    zip64 = tail.rfind(b"PK\x06\x06", 0, end)
    if zip64 >= 0:
        z = struct.unpack_from("<4sQ2H2L4Q", tail, zip64)
        return {"disk": z[5], "offset": z[9], "bytes": z[8], "members": z[7]}
    if values[4] == 0xffff or values[5] == 0xffffffff or values[6] == 0xffffffff:
        raise ValueError("ZIP64 end record required")
    return {"disk": values[2], "offset": values[6], "bytes": values[5], "members": values[4]}


def member_at(data, name_start):
    v = CENTRAL.unpack_from(data, name_start - CENTRAL.size)
    if v[0] != b"PK\x01\x02":
        raise ValueError("Invalid central directory signature")
    name = data[name_start:name_start + v[10]].decode("utf-8" if v[3] & 0x800 else "cp437")
    extra = data[name_start + v[10]:name_start + v[10] + v[11]]
    size, compressed, offset, disk = v[9], v[8], v[16], v[13]
    cursor = 0
    while cursor + 4 <= len(extra):
        kind, length = struct.unpack_from("<HH", extra, cursor)
        value = extra[cursor + 4:cursor + 4 + length]
        if len(value) != length:
            raise ValueError("Truncated ZIP extra field")
        cursor += length + 4
        if kind == 1:
            position = 0
            if size == 0xffffffff:
                size = struct.unpack_from("<Q", value, position)[0]; position += 8
            if compressed == 0xffffffff:
                compressed = struct.unpack_from("<Q", value, position)[0]; position += 8
            if offset == 0xffffffff:
                offset = struct.unpack_from("<Q", value, position)[0]; position += 8
            if disk == 0xffff:
                disk = struct.unpack_from("<I", value, position)[0]
    if disk == 0xffff or offset == 0xffffffff or v[3] & 1 or v[4] not in (0, 8):
        raise ValueError("Unsupported ZIP64, encryption or compression")
    return {"name": name, "disk": disk, "offset": offset, "compressed_bytes": compressed,
            "bytes": size, "crc32": v[7], "method": v[4], "flags": v[3]}


def collect_members(index, users, prefix="3D_SMPLs", extension="npz"):
    expression = (re.escape(prefix.encode()) + rb"/(" + b"|".join(re.escape(u.encode()) for u in users)
                  + rb")/(camid\d+_videoid\d+)/(seq\d+)/human_crop_f(\d+)\." + extension.encode())
    groups = {}
    with index.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        for match in re.finditer(expression, data):
            entry = member_at(data, match.start())
            if entry["name"].encode() != match.group():
                raise ValueError("Central member name boundary mismatch")
            sid = "-".join(x.decode() for x in match.group(1, 2, 3))
            entry["frame_index"] = int(match.group(4))
            groups.setdefault(sid, []).append(entry)
    for entries in groups.values():
        entries.sort(key=lambda e: e["frame_index"])
        if len({e["frame_index"] for e in entries}) != len(entries):
            raise ValueError("Duplicate original frame index")
    return groups


def select_ten(groups, old_ids):
    probes = [next(s for s in old_ids if s.split("-")[0] == user) for user in USERS]
    probe_recordings = {s.split("-")[1] for s in probes}
    selected = []
    for user, probe in zip(USERS, probes):
        camera = probe.split("-")[1].split("_")[0]
        options = [s for s in groups if s.startswith(user + "-") and s.split("-")[1] not in probe_recordings]
        options.sort(key=lambda s: (s.split("-")[1].split("_")[0] == camera, s))
        if not options or probe not in groups:
            raise ValueError(f"No disjoint-recording probe/gallery pair for {user}")
        for sid, partition in ((probe, "PROBE_SET"), (options[0], "GALLERY_SET")):
            selected.append({"sample_id": sid, "user_id": user, "source_partition": partition,
                             "frames": len(groups[sid]), "entries": groups[sid]})
    if len(selected) != 10 or len({s["sample_id"] for s in selected}) != 10:
        raise ValueError("Acquisition is limited to exactly ten selected sequences")
    return selected


def decode_member(block, offset, entry):
    values = LOCAL.unpack_from(block, offset)
    if values[0] != b"PK\x03\x04" or values[2] & 1 or values[3] != entry["method"]:
        raise ValueError("Local ZIP header mismatch")
    start = offset + LOCAL.size
    name = block[start:start + values[9]].decode("utf-8" if values[2] & 0x800 else "cp437")
    if name != entry["name"]:
        raise ValueError("Local ZIP name differs from selected member")
    start += values[9] + values[10]
    compressed = block[start:start + entry["compressed_bytes"]]
    if len(compressed) != entry["compressed_bytes"]:
        raise ValueError("Truncated selected ZIP member")
    if entry["method"] == 8:
        inflater = zlib.decompressobj(-15)
        data = inflater.decompress(compressed, entry["bytes"] + 1)
        if not inflater.eof or inflater.unused_data:
            raise ValueError("Invalid deflate member stream")
    else:
        data = compressed
    if len(data) != entry["bytes"] or zlib.crc32(data) & 0xffffffff != entry["crc32"]:
        raise ValueError("Selected member size/CRC mismatch")
    return data


def validate_selection(samples, sample_limit, partition=None):
    """Keep the download bound explicit, including the complete recording pools."""
    if sample_limit not in (10, 100) or len(samples) != sample_limit:
        raise ValueError("Require exactly the explicit 10 or 100 sequence bound")
    ids = [s["sample_id"] for s in samples]
    if len(set(ids)) != sample_limit:
        raise ValueError("Duplicate selected sequence")
    if sorted(Counter(s["user_id"] for s in samples).values()) != [2] * (sample_limit // 2):
        raise ValueError("Require exactly two sequences per selected user")
    pools = {"PROBE_SET": set(), "GALLERY_SET": set()}
    roles = {}
    for sample in samples:
        sid, uid, role = sample["sample_id"], sample["user_id"], sample["source_partition"]
        match = re.fullmatch(r"(\d{4})-(camid\d+_videoid\d+)-(seq\d+)", sid)
        if not match or match[1] != uid or role not in pools:
            raise ValueError("Invalid selected identity/role")
        if partition is not None:
            expected = "PROBE_SET" if sid in partition["PROBE_SET"] else "GALLERY_SET"
            if uid not in partition["TEST_SET"] or role != expected:
                raise ValueError("Selected role differs from the official partition")
        roles.setdefault(uid, set()).add(role)
        pools[role].add(match[2])
    if any(v != set(pools) for v in roles.values()) or pools["PROBE_SET"] & pools["GALLERY_SET"]:
        raise ValueError("Require paired official roles and globally disjoint recording pools")
    return set(ids)


def acquire_sequence(archive, sample, output, whitelist, sample_limit=10):
    sid = sample["sample_id"]
    if sid not in whitelist or sample_limit not in (10, 100) or len(whitelist) != sample_limit:
        raise ValueError("Refusing a sequence outside the explicitly bounded selector")
    directory = output / sid
    frames_dir = directory / "smpl"
    frames_dir.mkdir(parents=True, exist_ok=True)
    entries = sample["entries"]
    expected_prefix = "3D_SMPLs/" + sid.replace("-", "/") + "/"
    for entry in entries:
        if not entry["name"].startswith(expected_prefix) or not re.fullmatch(r"human_crop_f\d+\.npz", Path(entry["name"]).name):
            raise ValueError("Member outside selected source sequence")
    pending = []
    for entry in entries:
        dest = frames_dir / Path(entry["name"]).name
        if dest.exists():
            data = dest.read_bytes()
            if len(data) != entry["bytes"] or zlib.crc32(data) & 0xffffffff != entry["crc32"]:
                raise ValueError(f"Existing source file failed CRC: {dest}")
        else:
            pending.append(entry)
    # Adjacent selected members share one bounded range; only selected entries
    # are extracted. Large gaps or ranges beyond8MiB form separate groups.
    groups = []
    for entry in sorted(pending, key=lambda e: archive.position(e["disk"], e["offset"])):
        position = archive.position(entry["disk"], entry["offset"])
        if groups:
            last = groups[-1][-1]
            last_position = archive.position(last["disk"], last["offset"])
            first = archive.position(groups[-1][0]["disk"], groups[-1][0]["offset"])
            if position - last_position - last["compressed_bytes"] < 4096 and position + entry["compressed_bytes"] + 65536 - first <= MAX_RANGE:
                groups[-1].append(entry)
                continue
        groups.append([entry])
    for group in groups:
        first, last = group[0], group[-1]
        begin = archive.position(first["disk"], first["offset"])
        last_position = archive.position(last["disk"], last["offset"])
        header = LOCAL.unpack(archive.read(last_position, LOCAL.size, f"{sid}: selected final local header"))
        if header[0] != b"PK\x03\x04":
            raise ValueError("Local member signature missing")
        end = last_position + LOCAL.size + header[9] + header[10] + last["compressed_bytes"]
        block = archive.read(begin, end - begin, f"{sid}: selected SMPL member group")
        for entry in group:
            data = decode_member(block, archive.position(entry["disk"], entry["offset"]) - begin, entry)
            dest = frames_dir / Path(entry["name"]).name
            temp = dest.with_suffix(".npz.tmp")
            temp.write_bytes(data)
            os.replace(temp, dest)
    frames = [{"file": "smpl/" + Path(e["name"]).name, "frame_index": e["frame_index"],
               "sha256": sha(frames_dir / Path(e["name"]).name), "bytes": e["bytes"],
               "source_member": e["name"], "crc32": f"{e['crc32']:08x}"} for e in entries]
    index = {"source_dataset": "Gait3D", "sample_id": sid, "user_id": sample["user_id"],
             "source_partition": sample["source_partition"], "action": "walking",
             "action_origin": "dataset_walking_scope", "status": "DOWNLOADED_VERIFIED",
             "expected_frames": sample["frames"], "camera_video_id": sid.split("-")[1],
             "fps": None, "source_capture_timestamps_available": False,
             "frame_indices_are_original_filename_numbers": True,
             "source_archive": "3D_SMPLs_part.zip (13-volume ZIP64)",
             "source_dataset_url": "https://gait3d.github.io/",
             "frames": frames, "frame_count": len(frames),
             "download_validation": "Exact HTTP206/Content-Range; central/local member binding; size/CRC32 and SHA256; no pickle executed by acquisition.",
             "license": "Authorized local research use; original licensed human data remains ignored and is not published."}
    if len(frames) != sample["frames"]:
        raise ValueError("Acquired frame count differs from the central directory")
    index_path = directory / "sequence_index.json"
    if index_path.exists() and json.loads(index_path.read_text()).get("status") == "DOWNLOADED_VERIFIED":
        previous = json.loads(index_path.read_text())
        if (previous.get("sample_id") != sid or previous.get("user_id") != sample["user_id"]
                or previous.get("expected_frames") != len(frames) or previous.get("frames") != frames):
            raise ValueError("Completed local index conflicts with the frozen source selection")
        # Historical manifests bind this file's bytes; never rewrite it.
    else:
        save(index_path, index)
    return {"sample_id": sid, "user_id": sample["user_id"], "frames": len(frames),
            "bytes": sum(f["bytes"] for f in frames), "index_path": str(directory / "sequence_index.json"),
            "index_sha256": sha(directory / "sequence_index.json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--phase", choices=("index", "first", "all"), default="all")
    parser.add_argument("--sample-limit", type=int, choices=(10, 100), default=10)
    parser.add_argument("--selection", type=Path, help="Frozen explicit selection; required for the 100-sequence expansion")
    parser.add_argument("--audit-dir", type=Path, default=Path("outputs/gait3d_access"))
    parser.add_argument("--catalog-dir", type=Path,
                        help="Private authorized catalog directory; default data/raw/gait3d/authorization, then outputs/gait3d_access")
    args = parser.parse_args()
    root = args.root.resolve()
    audit = (root / args.audit_dir).resolve()
    audit.mkdir(parents=True, exist_ok=True)
    raw = root / "data/raw/gait3d"
    catalog_dir = args.catalog_dir.resolve() if args.catalog_dir else None
    catalog_path = authorization_file(root, "gait3d_folder.json", catalog_dir)
    if args.sample_limit == 100 and (not args.selection or audit == root / "outputs/gait3d_access"):
        parser.error("100-sequence acquisition requires --selection and a separate --audit-dir")
    frozen = json.loads((root / args.selection).read_text()) if args.selection else None
    if frozen is not None:
        selected = frozen["samples"]
        partition = json.loads((raw / "partition.json").read_text())
        if frozen.get("partition_sha256") and frozen["partition_sha256"] != sha(raw / "partition.json"):
            raise ValueError("Frozen selection official-partition SHA256 mismatch")
        validate_selection(selected, args.sample_limit, partition)
    else:
        old_ids, seed_path, has_old_snapshot = probe_seed(root, audit, catalog_dir)
    folder = json.loads(catalog_path.read_text())
    catalog = {f["title"]: f for f in folder["files"]}
    parts = [catalog[f"3D_SMPLs_part.z{i:02d}"] for i in range(1, 13)] + [catalog["3D_SMPLs_part.zip"]]
    archive = RangeArchive(parts, audit / "member_ranges.jsonl")
    tail_path = audit / "3D_SMPLs_part.zip.tail.bin"
    historical_tail = root / "outputs/gait3d_access/3D_SMPLs_part.zip.tail.bin"
    if not tail_path.exists() and historical_tail.exists():
        tail_path = historical_tail
    if not tail_path.exists():
        tail_path.write_bytes(archive.read(archive.starts[-1] - 65557, 65557, "ZIP64 end metadata"))
    location = central_location(tail_path.read_bytes())
    if location["bytes"] > 600 * 1024 * 1024:
        raise ValueError("Central directory exceeds the bounded metadata budget")
    index = raw / "archive_index/smpl.central.bin"
    index.parent.mkdir(parents=True, exist_ok=True)
    legacy = audit / "raw_central_directory.bin"
    if not index.exists() and legacy.exists():
        # Verify the already selectively downloaded index against per-range
        # chunk hashes before retaining only one consolidated index copy.
        with legacy.open("rb") as stream:
            for meta in sorted((audit / "raw_central_parts").glob("*.json")):
                record = json.loads(meta.read_text())
                data = stream.read(record["bytes"])
                if hashlib.sha256(data).hexdigest() != record["sha256"]:
                    raise ValueError("Cached central-directory chunk hash mismatch")
        if legacy.stat().st_size != location["bytes"]:
            raise ValueError("Cached central-directory size mismatch")
        os.replace(legacy, index)
    if not index.exists():
        start = archive.position(location["disk"], location["offset"])
        temporary = index.with_suffix(".bin.tmp")
        with temporary.open("wb") as stream:
            for offset in range(0, location["bytes"], MAX_RANGE):
                stream.write(archive.read(start + offset, min(MAX_RANGE, location["bytes"] - offset), "ZIP central metadata"))
        os.replace(temporary, index)
    if index.stat().st_size != location["bytes"]:
        raise ValueError("Central-directory size mismatch")
    save(raw / "archive_index/smpl.central.json", {**location, "sha256": sha(index),
         "archive_parts": [{"name": p["title"], "bytes": int(p["size"])} for p in parts],
         "central_directory_only": True})
    for duplicate in (audit / "raw_central_parts").glob("*.bin"):
        duplicate.unlink()
    if (audit / "raw_cd_prefix.bin").exists():
        (audit / "raw_cd_prefix.bin").unlink()
    if frozen is not None:
        if frozen.get("smpl_central_sha256") != sha(index):
            raise ValueError("Frozen selection central-directory SHA256 mismatch")
        groups = collect_members(index, sorted({s["user_id"] for s in selected}))
        for sample in selected:
            if groups.get(sample["sample_id"]) != sample.get("entries") or sample["frames"] != len(sample["entries"]):
                raise ValueError("Frozen member list differs from the verified central directory")
        selection = frozen
    else:
        groups = collect_members(index, sorted({s.split("-")[0] for s in old_ids}))
        selected = select_ten(groups, old_ids)
        selection = {"selection_rule": "Keep prior metadata-only probes for0002/0007/0011/0017; replace0022 with0028 because0022/0023/0027 offer no different-recording gallery. Exactly5users x2sequences. Gallery recording IDs exclude every selected probe recording ID; prefer a different camera then lexicographic ID.",
                 "previous_metadata_only_samples": old_ids if has_old_snapshot else None,
                 "probe_selection_seed": seed_path, "samples": selected,
                 "probe_recordings": sorted({s["sample_id"].split("-")[1] for s in selected if s["source_partition"] == "PROBE_SET"}),
                 "gallery_recordings": sorted({s["sample_id"].split("-")[1] for s in selected if s["source_partition"] == "GALLERY_SET"}),
                 "available_sequence_frame_counts_for_original_users": {s: len(e) for s, e in sorted(groups.items())}}
    assert not set(selection["probe_recordings"]) & set(selection["gallery_recordings"])
    save(audit / "selection.json", selection)
    if args.phase == "index":
        print(json.dumps({"selected": [s["sample_id"] for s in selected], "index": str(index)}, indent=2))
        return
    whitelist = validate_selection(selected, args.sample_limit)
    results = []
    for sample in selected[:1] if args.phase == "first" else selected:
        result = acquire_sequence(archive, sample, raw / "selected", whitelist, args.sample_limit)
        results.append(result)
        save(audit / "acquisition.json", {"status": "RUNNING", "samples": results,
             "network_bytes_this_invocation": archive.network_bytes, "requests_this_invocation": archive.requests})
        print(json.dumps(result), flush=True)
    save(audit / "acquisition.json", {"status": "PASS_FIRST_SEQUENCE" if args.phase == "first" else ("PASS_TEN_SEQUENCES" if args.sample_limit == 10 else "PASS_100_SEQUENCES"),
         "samples": results, "sample_count": len(results), "source_frame_count": sum(r["frames"] for r in results),
         "raw_npz_bytes": sum(r["bytes"] for r in results),
         "network_bytes_this_invocation": archive.network_bytes, "requests_this_invocation": archive.requests,
         "index_file": str(index), "index_bytes": index.stat().st_size,
         "network_audit": str(audit / "member_ranges.jsonl"),
         "earlier_index_range_audits": str(audit / "raw_central_parts/*.json"),
         "earlier_first_frame_audit": str(audit / "first_npz_download.json"),
         "no_archive_wide_media_download": True, "no_pickle_executed": True,
         "source_capture_fps": None, "public_upload": False})


if __name__ == "__main__":
    main()
