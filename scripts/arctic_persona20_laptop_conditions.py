"""CPU-only own413 prospective cross-part conditions for the reviewed v2 worker."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

PRODUCER = Path("/home/haichao/code/PersonaRobotBench-arctic-laptop-cross-part-v2-producer-20261114")
COMMIT = "d3c0ac0a8e41a1d7eb5e97790c02e838ab6ff335"
sys.path.insert(0, str(PRODUCER / "scripts"))
import arctic_g1_grasp_run as worker
import arctic_persona20_laptop_cross_part as cross
import prepare_arctic_g1_candidate as base
from pxr import Usd, UsdPhysics


def properties(prim):
    return dict(type=prim.GetTypeName(), schemas=list(prim.GetAppliedSchemas()),
        attributes={a.GetName(): (str(a.GetTypeName()), repr(a.Get())) for a in prim.GetAttributes()},
        relationships={r.GetName(): list(map(str, r.GetTargets())) for r in prim.GetRelationships()})


def prepare(source_proof, output):
    cross.require(not output.exists(), "Fresh own-source control conditions required")
    cross.require(subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PRODUCER, text=True).strip() == COMMIT
        and not subprocess.check_output(["git", "status", "--porcelain"], cwd=PRODUCER), "Exact clean reviewed producer required")
    proof = json.loads(source_proof.read_text())
    def check_refs(value):
        if isinstance(value, list):
            for item in value: check_refs(item)
        elif isinstance(value, dict):
            if {"path", "sha256"} <= value.keys():
                actual = base.artifact(value["path"])
                cross.require(actual["sha256"] == value["sha256"] and actual["bytes"] == value.get("bytes", actual["bytes"]),
                              "CPU proof input changed: " + value["path"])
            else:
                for item in value.values(): check_refs(item)
    check_refs(proof)
    cross.require(proof["source_clip_id"] == 413 and proof["status"] == "CPU_READY_AWAITING_NEW_V2_NATIVE_WORKER_MANIFEST",
                  "Exact newly declared own413 prospective geometry proof required")
    candidate = Path(proof["candidate"])
    spec = base.preflight(candidate)
    cross.require(base.artifact(candidate / "g1_candidate.json") == proof["candidate_spec"], "Candidate differs from source proof")
    stage = Usd.Stage.Open(str(candidate / spec["scene"]))
    old = Path("/home/haichao/code/persona_pilot_staging/validation_runs/arctic413_persona20_top_immutable_controls_20261114_run01/candidate")
    original = base.preflight(old)
    prior = Usd.Stage.Open(str(old / original["scene"]))
    obj = lambda s: {str(p.GetPath()): properties(p) for p in s.Traverse() if str(p.GetPath()).startswith("/World/Object")}
    cross.require(spec["source"] == original["source"] and spec["original_checker"] == original["original_checker"]
        and obj(stage) == obj(prior), "Original exact source/object/hinge/checker changed")
    materials = lambda s: {str(p.GetPath()): properties(p) for p in s.Traverse() if p.HasAPI(UsdPhysics.MaterialAPI)}
    cross.require(materials(stage) == materials(prior), "Native material attributes changed")
    limits = lambda s: {str(p.GetPath()): {a.GetName(): repr(a.Get()) for a in p.GetAttributes()
        if any(token in a.GetName() for token in ("lowerLimit", "upperLimit", "maxForce", "stiffness", "damping"))}
        for p in s.Traverse() if any(any(token in a.GetName() for token in
        ("lowerLimit", "upperLimit", "maxForce", "stiffness", "damping")) for a in p.GetAttributes())}
    cross.require(limits(stage) == limits(prior), "Original native joint/drive limits changed")
    initial = json.loads(Path(proof["initial_collision_audit"]["path"]).read_text())
    cross.require(not any(initial[k] for k in ("narrow_phase_positive_overlap_pairs", "boundary_touch_pairs", "ambiguous_pairs", "unsupported_enabled_colliders")),
                  "New own initial geometry is not clear")
    cross.validate_binding(proof["binding"])
    output.mkdir(parents=True)
    refs = []
    for mode in ("positive", "no_action", "wrong_action"):
        motor = None if mode == "no_action" else Path(proof["motor_plans"][mode]["path"])
        job = worker.prepare(candidate, output / mode, mode=mode, motor_plan=motor,
            selected="right_index_elastomer", opposing="right_thumb_elastomer", part="top", cross_part_laptop_v2=True)
        cross.require(cross.binding_from_spec(job["sensors"]) == proof["binding"], "Native frozen v2 sensor identities differ from predeclared CPU binding")
        refs.append(dict(job=str(output / mode)))
    base.save(output / "source_control_conditions.json", refs)
    base.save(output / "reviewed_cpu_closure.json", dict(status="FRESH_OWN413_V2_CONDITIONS_READY_NO_EXECUTION", source=413,
        source_proof=base.artifact(source_proof), producer=str(PRODUCER), producer_commit=COMMIT,
        cross_part_contract=cross.CONTRACT, cross_part_contract_sha256=cross.digest(cross.CONTRACT),
        candidate=base.artifact(candidate / "g1_candidate.json"), original_source_object_prims=len(obj(stage)),
        source_object_material_joint_limit_drive_exact=True, original_checker=spec["original_checker"],
        original_thresholds_changed=False, qualification_inherited=False, historical_outcomes_changed=False,
        new_models=0, new_simulations=0, controls=refs, author=base.artifact(__file__)))
    check_refs(proof)
    print(json.dumps(dict(status="FRESH_OWN413_V2_CONDITIONS_READY_NO_EXECUTION", controls=3, object_prims=len(obj(stage)))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-proof", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(); prepare(a.source_proof.resolve(), a.out.resolve())
