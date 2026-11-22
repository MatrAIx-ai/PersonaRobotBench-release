#!/usr/bin/env python3
"""Promote one fully acquired 100-record candidate after preserving pilot10."""
import _bootstrap
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from persona_robot_bench.datasets.registry import get_dataset


def integrate(root, dataset, candidate):
    root = Path(root).resolve()
    candidate = Path(candidate).resolve()
    ds = get_dataset(dataset, candidate, root).prepare()
    records = ds.manifest["samples"]
    if len(records) != 100 or ds.manifest.get("sample_limit") != 100 or ds.manifest.get("pilot_phase") != "expanded_100":
        raise ValueError("Only an explicit, complete 100-sample expansion can be promoted")
    original = json.loads((root / f"manifests/pilot10/{dataset}.json").read_text())
    current = {r["sample_id"]: r for r in records}
    for row in original["samples"]:
        if current.get(row["sample_id"]) != row:
            raise ValueError(f"Original pilot row was removed or changed: {row['sample_id']}")
    hashes = {}
    def verify(relative, expected):
        path = (root / relative).resolve()
        if not expected:
            raise ValueError("Acquired sources need an explicit expected SHA256")
        if path not in hashes:
            h = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    h.update(block)
            hashes[path] = h.hexdigest()
        if hashes[path] != expected:
            raise ValueError(f"Source SHA256 mismatch: {relative}")
    for row in records:
        files, provenance = row.get("files", {}), row["provenance"]
        if row.get("media_status") not in ("media_verified", "downloaded_verified"):
            raise ValueError("Metadata-only rows cannot count as acquired data")
        if not files or any(not (root / path).is_file() for path in files.values()):
            raise ValueError(f"Missing acquired source for {row['sample_id']}")
        verified = False
        if files.get("video"):
            verify(files["video"], provenance.get("video_sha256", provenance.get("sha256")))
            verified = True
        if files.get("skeleton"):
            verify(files["skeleton"], provenance.get("skeleton_sha256"))
            verified = True
        if provenance.get("xsens"):
            verify(files["motion"], provenance["xsens"]["sha256"])
            verified = True
        for asset in provenance.get("source_files", []):
            if asset.get("local_path") and asset.get("sha256"):
                verify(asset["local_path"], asset["sha256"])
                verified = True
        if files.get("parsing_index"):
            verify(files["parsing_index"], row["metadata"]["human_parsing"]["parsing_index_sha256"])
        if not verified:
            raise ValueError(f"No independently checked acquired file: {row['sample_id']}")
    destination = root / f"manifests/{dataset}.json"
    payload = candidate.read_bytes()
    temporary = destination.with_suffix(".json.pending")
    temporary.write_bytes(payload)
    temporary.replace(destination)
    config = root / f"configs/datasets/{dataset}.json"
    value = json.loads(config.read_text())
    value["pilot_limit"] = 100
    config.write_text(json.dumps(value, indent=2) + "\n")
    report = {"status": "PASS", "dataset": dataset, "samples": 100,
              "users": len(ds.list_users()), "original_rows_unchanged": len(original["samples"]),
              "unique_source_files_hashed": len(hashes), "manifest_sha256": hashlib.sha256(payload).hexdigest(),
              "captured_at_utc": datetime.now(timezone.utc).isoformat(),
              "scope": "Local source acquisition and index promotion, not reconstruction or task success"}
    output = root / f"reports/expansion100_{dataset}_integration.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=("gait3d", "actionsense", "autsl", "wlasl", "arctic", "ntu120", "epic_kitchens"))
    p.add_argument("candidate", type=Path)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = p.parse_args()
    print(json.dumps(integrate(args.root, args.dataset, args.candidate), indent=2))
