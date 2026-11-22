"""Regression checks for swapped labels and incomplete rollout provenance.

Synthetic metadata exercises the packaging guards; these are not physics tests.
"""
import copy
import hashlib
import importlib
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parents[3]), str(Path(__file__).resolve().parents[2])]


@pytest.fixture(params=["package_evidence", "verify_delivery"])
def helper(request):
    return importlib.import_module(ROOT.name + "." + request.param)


def metadata(helper):
    config = json.loads((ROOT / "config/task.json").read_text())
    personas = json.loads((ROOT / "config/personas.json").read_text())
    initial = {"fixture_world_states": {}, "robot_joint_velocities_rad_s": {},
               "readiness": False, "indicator_diffuse_color_rgb": None}
    return {"task": ROOT.name, "persona": "A", "seed": 0, "policy": "baseline", "success": True,
            "instruction": config["instruction"], "persona_record": personas["A"],
            "source_sha256": importlib.import_module(ROOT.name + "._support.runtime").source_manifest(ROOT),
            "runtime_checks": {key: True for key in helper.RUNTIME_CHECK_KEYS}, "initial_state": initial,
            "artifacts": {key: "synthetic_test_only" for key in ("initial.png", "peak.png", "final.png", "episode.mp4", "portrait_01.png")},
            "initial_state_sha256": hashlib.sha256(json.dumps(initial, sort_keys=True).encode()).hexdigest(),
            "external_readiness_time_s": config.get("readiness_delay_range_s", [None])[0]}


def test_matching_metadata_accepted(helper):
    helper.validate_identity(metadata(helper), "A_seed0_baseline")


def test_swapped_persona_label_rejected(helper):
    with pytest.raises(ValueError, match="identity/provenance"):
        helper.validate_identity(metadata(helper), "B_seed0_baseline")


@pytest.mark.parametrize("key,value", [("task", "wrong_task"), ("seed", 17), ("policy", "none"),
                                      ("runtime_checks", {}), ("runtime_checks", {"exact_physics_clock": True}),
                                      ("source_sha256", {}), ("artifacts", {})])
def test_wrong_identity_or_missing_evidence_rejected(helper, key, value):
    report = metadata(helper)
    report[key] = value
    with pytest.raises(ValueError, match="identity/provenance"):
        helper.validate_identity(report, "A_seed0_baseline")


def test_corrupt_initial_snapshot_rejected(helper):
    report = copy.deepcopy(metadata(helper))
    report["initial_state"]["readiness"] = True
    with pytest.raises(ValueError, match="initial_state_sha256"):
        helper.validate_identity(report, "A_seed0_baseline")
