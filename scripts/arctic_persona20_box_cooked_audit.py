"""Read-only source406 cooked-face/contact localization, no native replay."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import arctic_persona_pilot as common


def audit(cooked_path, episode, direction_path, out):
    common.require(not out.exists(), "Fresh diagnostic output required")
    cooked = json.loads(cooked_path.read_text())
    verification_path = episode / "verification.json"
    verification = json.loads(verification_path.read_text())
    raw_path = episode / "trace.jsonl.gz"
    direction = json.loads(direction_path.read_text())
    inputs = [common.artifact(p) for p in (cooked_path, verification_path, raw_path, direction_path, Path(__file__))]
    common.require(cooked["status"] == "COOKED_GEOMETRY_READBACK_COMPLETED"
        and cooked["simulation_played"] is False and cooked["physics_steps"] == 0,
        "Actual read-only native-cooked readback required")
    common.require(verification["number"] == direction["source"] == 406
        and verification["physical_execution_completed"] and verification["model_calls"] == 0,
        "Exact original completed zero-model406 control required")
    common.require(common.sha(raw_path) == verification["trace_sha256"], "Original raw trace changed")
    for key in ("candidate", "scene", "diagnostic_source", "producer_manifest"):
        common.verify(cooked[key])
    for item in direction["inputs"]:
        common.verify(item)
    job = json.loads(Path(verification["job"]["path"]).read_text())
    common.require(job["candidate_spec"] == cooked["candidate"], "Cooked geometry belongs to a different candidate")
    with gzip.open(raw_path, "rt") as stream:
        frames = [json.loads(line) for line in stream]
    common.require(len(frames) == verification["trace_frames"] and all(
        f["contact_measurements_valid"] and not any(f["object_sleep_states"].values()) for f in frames),
        "No invalid/sleeping/raw rows may be omitted")
    tail = frames[-verification["final_tail_rows"]:]
    rows = {}
    for body in job["sensors"]["object_bodies"]:
        collider = [c for c in cooked["colliders"] if c["body"] == body]
        common.require(len(collider) == 1 and len(collider[0]["convexes"]) == 1 and collider[0]["valid"],
                       "Exact single native convex required for this source406 diagnostic")
        mesh = np.array(collider[0]["convexes"][0]["vertices_mesh_m"])
        matrix = np.array(collider[0]["mesh_to_body_row_matrix"])
        vertices = (np.c_[mesh, np.ones(len(mesh))] @ matrix)[:, :3]
        rows[body] = ConvexHull(vertices)
    results = {}
    for role, key in (("selected", "selected_contact_patch"), ("opposing", "thumb_contact_patch")):
        contacts = []
        for offset, frame in enumerate(tail):
            patch = frame[key]
            body = patch["body_pair"][0]
            pose = frame["bodies"][body]
            rotation = Rotation.from_quat(pose["quaternion_wxyz"], scalar_first=True).as_matrix()
            points = (np.array(patch["points"]) - pose["position_m"]) @ rotation
            normals = np.array(patch["normals"]) @ rotation
            hull = rows[body]
            for index, (point, normal) in enumerate(zip(points, normals)):
                distances = hull.equations[:, :3] @ point + hull.equations[:, 3]
                angles = np.arccos(np.clip(hull.equations[:, :3] @ normal, -1., 1.))
                nearest = np.argsort(abs(distances))[:5]
                contacts.append(dict(t=frame["t"], tail_row=offset, raw_contact_index=index,
                    raw_separation_m=patch["separations_m"][index],
                    point_object_m=point.tolist(), raw_normal_object=normal.tolist(),
                    closest_cooked_plane_distance_m=float(abs(distances).min()),
                    closest_cooked_normal_angle_rad=float(angles.min()),
                    closest_normal_plane_distance_m=float(distances[angles.argmin()]),
                    nearest_cooked_facets=[dict(index=int(i), signed_plane_distance_m=float(distances[i]),
                        normal_angle_rad=float(angles[i]), plane=hull.equations[i].tolist()) for i in nearest]))
        results[role] = dict(contact_count=len(contacts),
            closest_cooked_plane_distance_range_m=[min(r["closest_cooked_plane_distance_m"] for r in contacts),
                                                    max(r["closest_cooked_plane_distance_m"] for r in contacts)],
            closest_cooked_normal_angle_range_deg=np.degrees([min(r["closest_cooked_normal_angle_rad"] for r in contacts),
                                                             max(r["closest_cooked_normal_angle_rad"] for r in contacts)]).tolist(),
            contacts=contacts)
    for item in inputs:
        common.verify(item)
    result = dict(schema="arctic.persona20.cooked_face_contact_localization/1", source=406,
        status="READ_ONLY_DIAGNOSTIC_ORIGINAL_FAIL_RETAINED", original_task=verification["strict_task_outcome"],
        original_physical=verification["physical_quality"]["status"],
        source_frames=len(frames), final_tail_rows=len(tail), omitted_rows=0,
        methodology="Every actual contact point/normal in the original fixed final tail is transformed by its own measured object pose and compared to the actual native-cooked convex planes. Facet planes and actual contact normals are separately retained; no normal or force is replaced by intended geometry.",
        interpretation="Contacts lie on narrow convex boundaries while measured contact normals differ from every individual object facet. Edge/vertex contact involving both shapes is consistent with the data; this does not by itself prove the SDK contact algorithm or certify any replacement trajectory. The intended input plane survives cooking, so a missing bevel is not the cause.",
        next_cpu_question="Can one bounded contact-location change put the finite native pads inside opposed face interiors while preserving original object/lid/table and native hand collision limits? Increasing preload alone did not repair force opposition.",
        results=results, inputs=inputs, new_models=0, new_simulations=0, raw_arrays_changed=False,
        original_checker_thresholds_changed=False, qualification=False)
    common.write(out, result)
    print(json.dumps(dict(output=str(out),sha256=common.sha(out),
        metrics={k:{x:v for x,v in r.items() if x!='contacts'} for k,r in results.items()})))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cooked", "episode", "direction", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    audit(a.cooked.resolve(), a.episode.resolve(), a.direction.resolve(), a.out.resolve())
