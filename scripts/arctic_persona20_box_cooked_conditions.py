"""Freeze original406 control roles after exact cooked-pad CPU repair."""
import argparse
import json
from pathlib import Path
import sys

FROZEN = Path("/home/haichao/code/PersonaRobotBench-arctic416-immutable-producer-20261113")
sys.path.insert(0, str(FROZEN / "scripts"))
import arctic_g1_grasp_run as worker
import prepare_arctic_g1_candidate as base
from pxr import Usd

S = Path("/home/haichao/code/persona_pilot_staging/validation_runs/arctic_persona20_20261114")


def properties(prim):
    return dict(type=prim.GetTypeName(), attributes={a.GetName(): (str(a.GetTypeName()), repr(a.Get())) for a in prim.GetAttributes()},
                relationships={r.GetName(): list(map(str, r.GetTargets())) for r in prim.GetRelationships()})


def prepare(out):
    assert not out.exists(), "Fresh conditions only"
    candidate = S / "source406_cooked_author_frozen01/candidate"
    cpu = S / "source406_cooked_prepare02"
    approach = S / "source406_cooked_approach01"
    spec = base.preflight(candidate)
    old_path = S / "source406_controls04/candidate"
    previous = base.preflight(old_path)
    assert spec["number"] == previous["number"] == 406
    assert spec["source"] == previous["source"] and spec["original_checker"] == previous["original_checker"]
    old, current = Usd.Stage.Open(str(old_path / previous["scene"])), Usd.Stage.Open(str(candidate / spec["scene"]))
    nonrobot = lambda stage: {str(p.GetPath()): properties(p) for p in stage.Traverse() if not str(p.GetPath()).startswith("/World/Robot")}
    assert nonrobot(old) == nonrobot(current), "Source object/support/material/physics changes forbidden"
    initial = json.loads((cpu / "initial_collision_audit.json").read_text())
    assert not any(initial[key] for key in ("narrow_phase_positive_overlap_pairs", "boundary_touch_pairs", "ambiguous_pairs", "unsupported_enabled_colliders"))
    positive = json.loads((approach / "positive_path.json").read_text())
    wrong = json.loads((cpu / "wrong_action_path.json").read_text())
    assert len(positive["samples"]) == 125 and len(wrong["samples"]) == 25
    assert positive["native_robot_colliders"] == wrong["native_robot_colliders"]
    for proof in (positive, wrong):
        for item in proof["inputs"]: assert base.artifact(item["path"]) == item
        assert not proof["table_or_nonright_hand_intersections"]
    # This is an explicit approach screen, not a new zero-final-contact gate.
    assert all(hit["step"] >= 2 and (hit["step"] > 2 or hit["fraction"] >= .95) for hit in positive["intersections"])
    assert not wrong["intersections"]
    out.mkdir(parents=True)
    refs = []
    for mode in ("positive", "no_action", "wrong_action"):
        motor = None if mode == "no_action" else (approach / "positive_motor_plan.json" if mode == "positive" else cpu / "wrong_action_motor_plan.json")
        worker.prepare(candidate, out / mode, mode=mode, motor_plan=motor,
                       selected="right_middle_elastomer", opposing="right_thumb_elastomer", part="base")
        refs.append(dict(job=str(out / mode)))
    base.save(out / "source_control_conditions.json", refs)
    proof = dict(status="CPU_READY_FRESH_OWN406_COOKED_FACE_THREE_CONTROLS", source=406,
        original_checker=spec["original_checker"], original_numeric_thresholds_changed=False,
        source_arrays_materials_drives_nonrobot_prims_unchanged=True, unchanged_nonrobot_prims=len(nonrobot(current)),
        candidate=base.artifact(candidate / "g1_candidate.json"),
        measured_calibration=base.artifact(S / "source406_cooked_pad_fit02/cpu_fit.json"),
        initial_collision_audit=base.artifact(cpu / "initial_collision_audit.json"),
        positive_path=base.artifact(approach / "positive_path.json"), wrong_path=base.artifact(cpu / "wrong_action_path.json"),
        max_final_input_overlap_m=positive["maximum_input_intersection_radius_m"],
        incidental_contact="Middle skin/backing still meet LID during final acquisition; these real contacts remain separately measured and never count as BASE force. New native P/F/F is mandatory.",
        original_control_roles="Positive outside approach then close; no action; wrong finger closure at outside reset. The original control-role durations are preserved (new positive16s, no_action3s, wrong6s); no matched-horizon claim.",
        source_persona_outcome="NOT_VALIDATED", qualification_inherited=False, model_calls=0, new_simulations=0,
        code=base.artifact(__file__), controls=refs)
    base.save(out / "conditions_proof.json", proof)
    print(json.dumps(dict(status=proof["status"], native_robot_colliders=positive["native_robot_colliders"],
                         max_input_overlap_m=proof["max_final_input_overlap_m"])))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--out", type=Path, required=True)
    prepare(p.parse_args().out.resolve())
