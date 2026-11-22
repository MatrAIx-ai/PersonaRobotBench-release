"""Two bounded CPU face-inset alternatives after measured406 edge contacts.

No preload, native force cap, source array, object collider or task rule is
changed. Fits are engineering geometry only; every trial remains in the report.
"""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
import arctic_persona_pilot as common
import arctic_g1_kinematics as ik
from arctic_persona20_box_middle import middle_pair_fit
from arctic_persona20_box_hand_screen import screen


def search(geometry, previous_fit, cooked_path, out):
    common.require(not out.exists(), "Fresh bounded CPU search required")
    g = json.loads(geometry.read_text())
    previous = json.loads(previous_fit.read_text())
    cooked = json.loads(cooked_path.read_text())
    common.require(g["number"] == previous["source"] == 406 and cooked["physics_steps"] == 0
                   and cooked["status"] == "COOKED_GEOMETRY_READBACK_COMPLETED", "Exact406 read-only cooked geometry required")
    for item in previous["inputs"]:
        common.verify(item)
    candidate = common.verify(g["source_candidate"]).parent
    model, spec = ik.load_candidate(candidate)
    old = previous["results"][0]
    body = spec["object_bodies"][0]
    collider = next(c for c in cooked["colliders"] if c["body"] == body)
    common.require(len(collider["convexes"]) == 1 and collider["valid"], "Exact one cooked BASE hull required")
    mesh = np.array(collider["convexes"][0]["vertices_mesh_m"])
    local = (np.c_[mesh, np.ones(len(mesh))] @ np.array(collider["mesh_to_body_row_matrix"]))[:, :3]
    transform = ik.pose_matrix(**g["measured_body_poses"][body])
    vertices = local @ transform[:3, :3].T + transform[:3, 3]
    hull = ConvexHull(vertices)
    normals = hull.equations[:, :3]
    wanted = np.array(old["pair"]["normals"][0])
    angles = np.arccos(np.clip(normals @ wanted, -1., 1.))
    i = int(angles.argmin())
    common.require(angles[i] < 1e-6, "The intended original bevel is not present in cooked geometry")
    tri = vertices[hull.simplices[i]]
    # Only the declared centroid weight changes. Underside remains the original
    # 8-mm inward hull projection and both pad orientations remain facet-bound.
    results = []
    out.mkdir(parents=True)
    for weight in (.30, .45):
        point = weight * tri.mean(0) + (1 - weight) * tri[np.argmin(tri[:, 2])]
        xy = point[:2].copy()
        xy[0] -= .008
        lower = np.flatnonzero(normals[:, 2] < -.5)
        z = -(hull.equations[lower, 0] * xy[0] + hull.equations[lower, 1] * xy[1] + hull.equations[lower, 3]) / normals[lower, 2]
        j = int(lower[np.argmax(z)])
        under = np.array([xy[0], xy[1], z.max()])
        common.require(np.max(normals @ under + hull.equations[:, 3]) < 1e-7, "Projected underside lies outside original cooked hull")
        pair = {"points": [point.tolist(), under.tolist()], "normals": [normals[i].tolist(), normals[j].tolist()]}
        fit = middle_pair_fit(model, spec, old["features"], pair["points"], pair["normals"],
            seed=old["fit"]["hand_joint_targets_rad"], max_nfev=450, position_tolerance_m=.0002, normal_tolerance_rad=.025)
        results.append(dict(centroid_weight=weight, facet_index=i, underside_facet=j,
            selected_point_shift_from_previous_m=(point - old["pair"]["points"][0]).tolist(),
            pair=pair, features=copy.deepcopy(old["features"]), fit=fit))
    report = dict(schema="arctic.persona20.middle_thumb_cpu_fit/1", source=406,
        status="CPU_ONLY_NOT_NATIVE_QUALIFIED", selected_contact_link="right_middle_elastomer",
        opposing_contact_link="right_thumb_elastomer", source_arrays_changed=False,
        original_native_limits_materials_and_checker_thresholds_unchanged=True,
        search_scope="Exactly two predeclared centroid weights .30/.45, replacing previous .15 edge inset. Native preload is not altered. All fits retained; no simulation/model.",
        inputs=[common.artifact(p) for p in (geometry, previous_fit, cooked_path, Path(__file__))],
        new_simulations=0, model_calls=0, results=results)
    common.write(out / "cpu_fit.json", report)
    screen(geometry, out / "cpu_fit.json", out / "whole_hand_input_screen.json")
    print(json.dumps(dict(output=str(out), results=[dict(weight=r["centroid_weight"], success=r["fit"]["success"],
        shift_m=r["selected_point_shift_from_previous_m"]) for r in results])))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("geometry", "previous-fit", "cooked", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    search(a.geometry.resolve(), a.previous_fit.resolve(), a.cooked.resolve(), a.out.resolve())
