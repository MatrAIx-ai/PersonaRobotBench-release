"""Fit one original406 target pair using measured native-cooked pad faces."""
import argparse
import copy
import gzip
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import arctic_persona_pilot as common
import arctic_g1_kinematics as ik
import arctic_persona20_cooked_pad_features as faces
from arctic_persona20_box_middle import middle_pair_fit
from arctic_persona20_box_hand_screen import screen


def prepare(geometry, previous_fit, cooked_path, episode, out):
    common.require(not out.exists(), "Fresh prospective fit required")
    g = json.loads(geometry.read_text()); previous = json.loads(previous_fit.read_text())
    cooked = json.loads(cooked_path.read_text()); verification = json.loads((episode / "verification.json").read_text())
    common.require(g["number"] == previous["source"] == verification["number"] == 406
        and verification["physical_execution_completed"] and verification["model_calls"] == 0,
        "Original completed zero-model406 prior required")
    common.require(cooked["status"] == "COOKED_GEOMETRY_READBACK_COMPLETED" and cooked["physics_steps"] == 0,
        "Actual native cooking receipt required")
    raw = episode / "trace.jsonl.gz"
    common.require(common.sha(raw) == verification["trace_sha256"], "Original raw contact trace changed")
    job = json.loads(common.verify(verification["job"]).read_text())
    common.require(job["candidate_spec"] == cooked["candidate"], "Cooked and measured native candidate differ")
    for item in previous["inputs"]:
        common.verify(item)
    for key in ("candidate", "scene", "diagnostic_source", "producer_manifest"):
        common.verify(cooked[key])
    candidate = common.verify(g["source_candidate"]).parent
    model, spec = ik.load_candidate(candidate)
    with gzip.open(raw, "rt") as stream:
        frames = [json.loads(line) for line in stream]
    common.require(len(frames) == verification["trace_frames"] and all(f["contact_measurements_valid"] and
        not any(f["object_sleep_states"].values()) for f in frames), "Invalid/sleeping rows cannot be dropped")
    tail = frames[-verification["final_tail_rows"]:]
    old = previous["results"][0]
    features = []
    calibration = []
    for old_feature, key in zip(old["features"], ("selected_contact_patch", "thumb_contact_patch")):
        body = old_feature["body"]
        directions = []
        for row in tail:
            patch = row[key]
            common.require(patch["body_pair"] == [spec["object_bodies"][0], body] and patch["valid"], "Wrong actual frozen contact pair")
            rotation = Rotation.from_quat(row["bodies"][body]["quaternion_wxyz"], scalar_first=True).as_matrix()
            # Raw normals point out of the object; the pad outward normal is opposite.
            directions.extend((-np.asarray(patch["normals"]) @ rotation).tolist())
        direction = np.mean(directions, axis=0)
        collider = next(c for c in cooked["colliders"] if c["body"] == body)
        face = faces.closest_face(collider, direction)
        feature = dict(face, body=body, link=old_feature["link"],
            basis="Actual native-cooked polygon area centroid/outward normal; chosen by closest measured contact-normal direction in original fixed32 engineering-control tail, no force/threshold fitting")
        features.append(feature)
        calibration.append(dict(body=body, raw_normal_samples=len(directions),
            mean_measured_outward_normal_body=(direction / np.linalg.norm(direction)).tolist(),
            old_assumed_normal_body=old_feature["outward_normal_body"],
            old_assumed_to_nearest_cooked_angle_rad=faces.closest_face(collider, old_feature["outward_normal_body"])["observed_normal_angle_rad"],
            chosen_face=face, old_task=verification["strict_task_outcome"], old_physical=verification["physical_quality"]["status"]))
    # One fit only; target pair and hand seed remain the original fixed geometry.
    fit = middle_pair_fit(model, spec, features, old["pair"]["points"], old["pair"]["normals"],
        seed=old["fit"]["hand_joint_targets_rad"], max_nfev=450, position_tolerance_m=.0002, normal_tolerance_rad=.025)
    out.mkdir(parents=True)
    inputs = [common.artifact(p) for p in (geometry, previous_fit, cooked_path, episode / "verification.json", raw,
        Path(__file__), Path(faces.__file__))]
    report = dict(schema="arctic.persona20.middle_thumb_cpu_fit/1", source=406,
        status="CPU_ONLY_NOT_NATIVE_QUALIFIED", selected_contact_link="right_middle_elastomer",
        opposing_contact_link="right_thumb_elastomer", original_native_limits_materials_and_checker_thresholds_unchanged=True,
        source_arrays_changed=False, original_outcomes_unchanged=True,
        change="Only CPU pad feature points/normals now follow actual cooked faces instead of assumed minY/−Y. Native collider/material/drive/source/target pair unchanged. Old preload compensation is not transferable force calibration for a new contact face.",
        calibration=calibration, inputs=inputs, model_calls=0, new_simulations=0,
        results=[dict(pair=copy.deepcopy(old["pair"]), features=features, facet_index=old["facet_index"],
                      underside_facet=old["underside_facet"], fit=fit)])
    common.write(out / "cpu_fit.json", report)
    screen(geometry, out / "cpu_fit.json", out / "whole_hand_input_screen.json")
    for item in inputs: common.verify(item)
    print(json.dumps(dict(output=str(out), success=fit["success"], position_error_m=fit["position_error_max_m"],
        normal_error_rad=fit["normal_error_max_rad"], calibration=calibration)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("geometry", "previous-fit", "cooked", "episode", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    prepare(a.geometry.resolve(), a.previous_fit.resolve(), a.cooked.resolve(), a.episode.resolve(), a.out.resolve())
