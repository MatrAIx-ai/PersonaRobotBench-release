"""CPU native-hand pad fitting for prospective geometry-authored grasps.

This computes bounded native finger coordinates and a free palm pose. A G1
arm solve, full collision checks and real positive/negative controls are still
required. No force, physical grasp or policy success is inferred from the fit.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

import arctic_g1_kinematics as ik

FINGER_VARIABLES = ("right_thumb_CMC_FE", "right_thumb_CMC_AA", "right_thumb_MCP_FE",
    "right_thumb_MCP_AA", "right_thumb_IP", "right_index_MCP_FE", "right_index_MCP_AA",
    "right_index_PIP", "right_index_DIP")


def native_pad_features(stage, spec, *, selected="right_index_elastomer", opposing="right_thumb_elastomer"):
    import arctic_grasp_physx as native
    links = spec["hand_links"]["right"]
    geometry = native.owned_collision_vertices(stage, stage.GetPrimAtPath("/World/Robot/RightHand"), links.values())
    result = []
    for name in (selected, opposing):
        path = links[name]; points = np.asarray(geometry[path], dtype=float)
        if len(points) < 4 or not np.isfinite(points).all(): raise ValueError("Native scored pad collider geometry missing")
        point = points[points[:, 1] <= points[:, 1].min() + .0002].mean(0)
        result.append({"body": path, "link": name, "point_body_m": point.tolist(),
            "outward_normal_body": [0., -1., 0.], "native_vertices": len(points),
            "basis": "Native elastomer collision support feature at body-local minimumY; physical contact remains unvalidated"})
    return result


def folded_initial(spec):
    q = dict(spec["initial_joint_positions_rad"])
    for finger in ("middle", "ring", "pinky"):
        for joint, value in (("PIP", 1.2), ("DIP", .7)):
            name = "right_" + finger + "_" + joint
            if name in q:
                low, high = spec["joints"][name]["limits_rad"]
                if not low <= value <= high: raise ValueError("Declared unused-finger fold exceeds unchanged native bounds")
                q[name] = value
    return q


def relative_pad(model, q, feature):
    prefix = model.paths[model.palm_body]; path = model.paths[feature["body"]]
    if [r["name"] for r, _ in prefix] != [r["name"] for r, _ in path[:len(prefix)]]:
        raise ValueError("Scored pad is not downstream of the native palm")
    transform = np.eye(4)
    for row, forward in path[len(prefix):]:
        motion = np.eye(4)
        if row["kind"] == "revolute": motion[:3, :3] = Rotation.from_rotvec(ik.AXES[row["axis"]] * q[row["name"]]).as_matrix()
        local = row["frame0"] @ motion @ row["frame1_inverse"]
        transform = transform @ (local if forward else np.linalg.inv(local))
    return (transform[:3, :3] @ np.asarray(feature["point_body_m"]) + transform[:3, 3],
            transform[:3, :3] @ np.asarray(feature["outward_normal_body"]))


def fit_native_pad_pair(model, spec, features, target_points_world, target_object_outward_normals,
                        seed=None, *, position_tolerance_m=.002, normal_tolerance_rad=.10, max_nfev=450):
    points = np.asarray(target_points_world, dtype=float); normals = np.asarray(target_object_outward_normals, dtype=float)
    if points.shape != (2, 3) or normals.shape != (2, 3) or not np.isfinite(points).all() or not np.isfinite(normals).all():
        raise ValueError("Declare two finite source-native surface features")
    if np.max(abs(np.linalg.norm(normals, axis=1) - 1.)) > 1e-5: raise ValueError("Object feature normals must be unit vectors")
    if len(features) != 2: raise ValueError("Declare the fixed scored/opposing native pad pair")
    variables = [n for n in FINGER_VARIABLES if n in spec["joints"]]
    initial = folded_initial(spec)
    if seed is not None:
        for name, value in seed.items():
            if name not in initial: raise ValueError("Unknown native hand seed joint")
            lo, hi = spec["joints"][name]["limits_rad"]
            if not math.isfinite(value) or not lo <= value <= hi: raise ValueError("Hand seed exceeds unchanged native limits")
            initial[name] = value
    lo = np.array([spec["joints"][n]["limits_rad"][0] for n in variables])
    hi = np.array([spec["joints"][n]["limits_rad"][1] for n in variables])
    starts = [np.array([initial[n] for n in variables]), (lo + hi) / 2,
        lo + .3 * (hi - lo), lo + .7 * (hi - lo)]
    best = None
    for start in starts:
        seed_q = {**initial, **dict(zip(variables, start))}
        source_features = [relative_pad(model, seed_q, f) for f in features]
        local_vectors = [source_features[0][0] - source_features[1][0], source_features[0][1], source_features[1][1]]
        target_vectors = [points[0] - points[1], -normals[0], -normals[1]]
        local_vectors = np.array([v / np.linalg.norm(v) for v in local_vectors]); target_vectors = np.array([v / np.linalg.norm(v) for v in target_vectors])
        rotation, _ = Rotation.align_vectors(target_vectors, local_vectors, weights=[1., .5, .5])
        def evaluate(x):
            q = {**initial, **dict(zip(variables, x[3:]))}; r = Rotation.from_rotvec(x[:3]).as_matrix()
            fs = [relative_pad(model, q, f) for f in features]
            local_points = np.asarray([f[0] for f in fs]); local_normals = np.asarray([f[1] for f in fs])
            translation = points.mean(0) - r @ local_points.mean(0)
            return q, r, translation, local_points @ r.T + translation, local_normals @ r.T
        def residual(x):
            _, _, _, p, n = evaluate(x)
            return np.r_[(p - points).ravel(), .025 * (n + normals).ravel(), 1e-5 * (x[3:] - start)]
        fit = least_squares(residual, np.r_[rotation.as_rotvec(), start],
            bounds=(np.r_[[-2*np.pi]*3, lo], np.r_[[2*np.pi]*3, hi]), max_nfev=max_nfev,
            xtol=1e-10, ftol=1e-10, gtol=1e-10)
        q, r, translation, p, n = evaluate(fit.x)
        position_error = float(np.linalg.norm(p - points, axis=1).max())
        angle_error = float(np.arccos(np.clip(np.sum(n * -normals, axis=1), -1., 1.)).max())
        success = position_error <= position_tolerance_m and angle_error <= normal_tolerance_rad
        transform = np.eye(4); transform[:3, :3] = r; transform[:3, 3] = translation
        result = {"success": success, "palm_pose": ik.matrix_pose(transform),
            "hand_joint_targets_rad": {name: q[name] for name, row in spec["joints"].items() if row["group"] == "hand" and name.startswith("right_")},
            "position_error_max_m": position_error, "normal_error_max_rad": angle_error,
            "achieved_points_world_m": p.tolist(), "achieved_pad_outward_normals_world": n.tolist(),
            "object_outward_normal_cosine": float(normals[0] @ normals[1]),
            "pad_normal_cosine": float(n[0] @ n[1]), "point_distance_m": float(np.linalg.norm(points[0] - points[1])),
            "solver_evaluations": fit.nfev, "collision_validated": False, "physical_grasp_validated": False}
        cost = position_error + .025 * angle_error
        if best is None or cost < best[0]: best = (cost, result)
        if success: return result
    return best[1]
