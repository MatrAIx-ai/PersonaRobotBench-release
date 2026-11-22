"""Archived physical results must retain their exact original source identity."""
import copy
import importlib
import json
from pathlib import Path
import shutil
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT.parents[1]), str(ROOT.parent)]
provenance = importlib.import_module("stamp_press_operation._support.evidence_provenance")


@pytest.fixture
def archive(tmp_path, monkeypatch):
    records = tmp_path / "records"
    records.mkdir()
    shutil.copytree(ROOT / "records/captured_sources", records / "captured_sources")
    shutil.copyfile(ROOT / "records/source_migration.json", records / "source_migration.json")
    record = json.loads((records / "source_migration.json").read_text())
    current = copy.deepcopy(record["current_manifest"])
    monkeypatch.setattr(provenance, "source_manifest", lambda root: current)
    return tmp_path, record, current


def test_original_archive_is_explicitly_historical(archive):
    root, record, _ = archive
    result = provenance.validate_source_manifest(record["captured_manifest"], root)
    assert result["basis"] == "historical"
    assert result["original_sources_verified"] is True
    assert result["current_source_matched"] is False


def test_missing_recorded_source_is_rejected(archive):
    root, record, _ = archive
    captured = copy.deepcopy(record["captured_manifest"])
    del captured[next(iter(captured))]
    with pytest.raises(ValueError, match="exact captured source manifest"):
        provenance.validate_source_manifest(captured, root)


def test_corrupt_original_source_is_rejected(archive):
    root, record, _ = archive
    snapshot = next(iter(record["captured_sources"].values()))["snapshot"]
    (root / snapshot).write_text("corrupted archived source")
    with pytest.raises(ValueError, match="corrupted original source"):
        provenance.validate_source_manifest(record["captured_manifest"], root)


def test_unrecorded_current_source_change_is_rejected(archive):
    root, record, current = archive
    current[next(iter(current))] = "0" * 64
    with pytest.raises(ValueError, match="source changed after the migration record"):
        provenance.validate_source_manifest(record["captured_manifest"], root)
