"""Author a fresh PGS-to-TGS-only scene for a controlled physics diagnostic.

All source, geometry, reset, material, joint, drive and criterion bytes stay
unchanged. This creates a new physical condition and grants no task outcome;
all three controls must be repeated before any policy-readiness gate.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import shutil

import prepare_arctic_g1_candidate as base

VERSION = "arctic.g1_solver_only_variant/1"
BEFORE = b'physxScene:solverType = "PGS"'
AFTER = b'physxScene:solverType = "TGS"'


def solver_only_bytes(parent):
    if parent.count(BEFORE) != 1 or AFTER in parent:
        raise ValueError("Require exactly one authored PGS token and no existing TGS solver token")
    return parent.replace(BEFORE, AFTER, 1)


def preflight(folder):
    folder = Path(folder).resolve(strict=True)
    spec = base.preflight(folder)
    variant = spec.get("solver_only_variant", {})
    if variant.get("schema_version") != VERSION: raise ValueError("Unknown solver-only variant")
    parent = Path(variant["parent_candidate"]["path"])
    if base.artifact(parent) != variant["parent_candidate"] or base.artifact(variant["parent_scene"]["path"]) != variant["parent_scene"]:
        raise ValueError("Frozen parent changed")
    if (folder / spec["scene"]).read_bytes() != solver_only_bytes(Path(variant["parent_scene"]["path"]).read_bytes()):
        raise ValueError("Scene contains a change beyond the single solver token")
    original = json.loads(parent.read_text())
    for key, value in original.items():
        if key not in ("scene_sha256", "preparation_sources") and spec.get(key) != value:
            raise ValueError("Native/source/reset/criterion metadata changed: " + key)
    return spec


def prepare(parent, output):
    from pxr import Usd
    parent = Path(parent).resolve(strict=True); original = base.preflight(parent)
    scene = parent / original["scene"]; source_spec = parent / "g1_candidate.json"
    before_scene, before_spec = base.artifact(scene), base.artifact(source_spec)
    data = solver_only_bytes(scene.read_bytes())
    stage = Usd.Stage.Open(str(scene))
    solver = stage.GetPrimAtPath("/World/Physics").GetAttribute("physxScene:solverType")
    if not solver or solver.Get() != "PGS": raise ValueError("Require the original /World/Physics PGS scene")
    output = Path(output).absolute(); output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, output / "solver_variant_author_snapshot.py")
    (output / original["scene"]).write_bytes(data)
    spec = copy.deepcopy(original); spec["scene_sha256"] = base.digest(output / original["scene"])
    spec["preparation_sources"] = [*spec["preparation_sources"], before_scene, before_spec,
        base.artifact(__file__), base.artifact(output / "solver_variant_author_snapshot.py")]
    spec["solver_only_variant"] = {"schema_version": VERSION, "parent_candidate": before_spec,
        "parent_scene": before_scene, "attribute": "/World/Physics.physxScene:solverType", "before": "PGS", "after": "TGS",
        "scene_bytes_differ_only_by_single_solver_token": True, "geometry_or_source_changed": False,
        "reset_or_native_mass_limits_frames_drives_changed": False, "thresholds_or_sensors_changed": False,
        "iterations_stabilization_and_external_force_flags_unchanged": True,
        "all_three_controls_must_be_repeated": True, "task_outcome": "NOT_EVALUATED"}
    base.save(output / "g1_candidate.json", spec)
    preflight(output)
    fresh = Usd.Stage.Open(str(output / spec["scene"]))
    if fresh.GetPrimAtPath("/World/Physics").GetAttribute("physxScene:solverType").Get() != "TGS":
        raise ValueError("Fresh variant did not compose as TGS")
    if base.artifact(scene) != before_scene or base.artifact(source_spec) != before_spec:
        raise ValueError("Parent changed during isolated authoring")
    report = {"schema_version": VERSION, "number": spec["number"], "status": "CPU_SOLVER_ONLY_VARIANT_NOT_EXECUTED",
        "parent_candidate": before_spec, "parent_scene": before_scene,
        "candidate": base.artifact(output / "g1_candidate.json"), "scene": base.artifact(output / spec["scene"]),
        "sole_physics_change": spec["solver_only_variant"], "runtime_model_calls": 0, "new_simulations": 0,
        "complete_geometry_audit": "REQUIRED_SEPARATE_CPU_AUDIT", "all_three_physical_controls_required": True}
    base.save(output / "solver_variant.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True); parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(); report = prepare(args.parent, args.out)
    print(json.dumps({"number": report["number"], "status": report["status"], "scene": report["scene"]}))


if __name__ == "__main__": main()
