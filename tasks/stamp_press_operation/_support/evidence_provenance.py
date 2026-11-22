"""Verify original evidence sources and explicitly pinned repository migrations.

An intact historical archive is evidence of its recorded revision. It never
becomes a fresh physical run merely because its traces still pass a scorer.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .runtime import source_manifest


ROOT = Path(__file__).resolve().parents[1]


def validate_source_manifest(captured, root=ROOT):
    """Accept current sources, or the exact separately preserved original archive.

    Historical acceptance requires the complete original manifest, every source
    snapshot, and the complete current source manifest to match a migration
    record. Unknown changes or an incomplete/modified recorded manifest fail.
    """
    root = Path(root)
    current = source_manifest(root)
    if captured == current:
        return {"basis": "current", "current_source_matched": True,
                "source_files": len(current)}
    record = json.loads((root / "records/source_migration.json").read_text())
    if captured != record["captured_manifest"]:
        raise ValueError("identity/provenance mismatch: exact captured source manifest")
    if current != record["current_manifest"]:
        raise ValueError("identity/provenance mismatch: source changed after the migration record")
    if set(record["captured_sources"]) != set(captured):
        raise ValueError("identity/provenance mismatch: incomplete original source snapshots")
    for name, expected in captured.items():
        path = (root / record["captured_sources"][name]["snapshot"]).resolve()
        if not path.is_relative_to(root.resolve() / "records/captured_sources"):
            raise ValueError("identity/provenance mismatch: source snapshot outside archive")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("identity/provenance mismatch: corrupted original source " + name)
    return {"basis": "historical", "current_source_matched": False,
            "original_sources_verified": True, "source_files": len(captured),
            "migration_record": "records/source_migration.json",
            "note": "Original physical archive; current evaluator rescoring is separate from fresh execution."}
