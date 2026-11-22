#!/usr/bin/env python3
"""Audit ARCTIC manifest enrichment against an unchanged recorded runner input.

Preserves the original manifest hash. Requires an exact recovered initial JSON
snapshot, compares all original IDs/actions, and checks current source files
against the raw hand/object hashes recorded independently during native loading.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def immutable(path, payload):
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"Refusing to replace an existing manifest snapshot: {path}")
    else:
        path.write_bytes(payload)


def audit(root, run):
    display_run = Path("data") / run.relative_to((root / "data").resolve())
    initial_bytes = (run / "manifest_initial_snapshot.json").read_bytes()
    current_bytes = (root / "manifests/arctic.json").read_bytes()
    initial, current = json.loads(initial_bytes), json.loads(current_bytes)
    summary = json.loads((run / "summary.json").read_text())
    assert digest(initial_bytes) == summary["manifest_sha256"], "Initial snapshot must match originally recorded runner hash"
    immutable(run / "manifest_current_snapshot.json", current_bytes)
    old_by_id = {r["sample_id"]: r for r in initial["samples"]}
    current_ids = [r["sample_id"] for r in current["samples"]]
    assert current_ids == list(old_by_id) == summary["selected_ids"]
    assert len(current_ids) == 10 and len(set(current_ids)) == 10
    checks = []
    for row in current["samples"]:
        sid = row["sample_id"]
        old = old_by_id[sid]
        assert row["user_id"] == old["user_id"]
        assert row["action"] == old["action"]
        assert row["provenance"]["source_subject_id"] == old["provenance"]["source_subject_id"]
        assert row["provenance"]["source_sequence_name"] == old["provenance"]["source_sequence_name"]
        recorded = summary["samples"].get(sid)
        record_sources = {Path(x["path"]).resolve(): x for x in recorded.get("source_files", [])} if recorded else {}
        if recorded:
            assert recorded["sample_id"] == sid and recorded["source_subject_id"] == row["user_id"]
            assert recorded["frames"] == row["provenance"]["timing"]["frame_count"]
        pairs = []
        for field, suffix in (("motion", "mano"), ("articulated_object_motion", "object")):
            path = (root / row["files"][field]).resolve()
            sha = digest(path.read_bytes())
            manifest_source = next(x for x in row["provenance"]["source_files"] if (root / x["local_path"]).resolve() == path)
            assert sha == manifest_source["sha256"]
            assert path.name == sid.split("/")[1] + f".{suffix}.npy"
            assert path.parent.name == row["user_id"]
            if recorded:
                assert path in record_sources and record_sources[path]["sha256"] == sha
            pairs.append({"kind": field, "path": row["files"][field], "sha256": sha,
                          "manifest_provenance_matches_current_raw_bytes": True,
                          "native_runner_recorded_raw_hash_matches": True if recorded else None})
        old_expected = old["provenance"].get("expected_raw_motion")
        if old_expected:
            assert old_expected == f"raw_seqs/{sid}.mano.npy"
        checks.append({"sample_id": sid, "source_subject_id": row["user_id"],
                       "semantic_action_unchanged": row["action"],
                       "original_catalog_sequence_and_subject_unchanged": True,
                       "previous_media_status": old["media_status"], "current_media_status": row["media_status"],
                       "original_catalog_expected_raw_motion": old_expected,
                       "frames": row["provenance"]["timing"]["frame_count"], "source_pair": pairs,
                       "native_runner_source_record_present": recorded is not None})
    recorded_count = sum(c["native_runner_source_record_present"] for c in checks)
    result = {
        "status": "PASS" if recorded_count == 10 else "PARTIAL_WAITING_FOR_RUNNER_RECORDS",
        "audited_utc": datetime.now(timezone.utc).isoformat(),
        "initial_manifest_sha256_preserved": digest(initial_bytes),
        "initial_snapshot": str(display_run / "manifest_initial_snapshot.json"),
        "current_manifest_sha256": digest(current_bytes),
        "current_snapshot": str(display_run / "manifest_current_snapshot.json"),
        "change_reason": "The runner started from the original nine catalog records plus one acquired s7 record while authorized acquisition enriched the manifest with actual local files, hashes, frame counts, explicit released gender evidence and coordinate validation provenance.",
        "identity_and_action_comparison_count": len(checks),
        "current_manifest_raw_pair_hashes_verified": len(checks) * 2,
        "native_runner_source_record_comparison_count": recorded_count,
        "native_runner_source_pair_hash_comparison_count": recorded_count * 2,
        "original_hash_rewritten": False,
        "checks": checks,
        "scope": "Manifest enrichment audit only; simulator status and retarget quality remain separate evidence."}
    (run / "manifest_current_source_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--run", type=Path, default=Path("data/v2d/arctic_authorized_pilot/grounding_run01"))
    args = parser.parse_args()
    root = args.root.resolve()
    run = args.run.resolve() if args.run.is_absolute() else (root / args.run).resolve()
    result = audit(root, run)
    print(json.dumps({key: result[key] for key in ("status", "initial_manifest_sha256_preserved", "current_manifest_sha256",
                                                   "identity_and_action_comparison_count", "current_manifest_raw_pair_hashes_verified",
                                                   "native_runner_source_record_comparison_count")}, indent=2))


if __name__ == "__main__":
    main()
