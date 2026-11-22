"""CPU RGB-D grounding for a calibrated upright cylindrical bottle class.

The caller supplies an RGB image, its registered optical-Z depth, camera K/T,
and a bottle box/body pixel selected in that image. This module has no scene,
task, persona, object identity, object pose, or goal-state input.

The explicit class calibration describes a 220 mm bottle: a 170 mm straight
body, then a 30 mm neck and 20 mm cap. The body radius is *estimated* within
bounds. Its flat paper label is not cylindrical, so the fit uses the exposed
upper-body band 55--90 mm below the observed cap top. The grip center is 90 mm
below that observed top. These are relative shape/gripper priors, never fixed
world coordinates. Incomplete, flat, ambiguous or poorly supported observations
raise ValueError; there is no fallback to a catalog or authored pose.

Coordinates follow OpenCV: image x right/y down, optical +Z forward; the 4x4
camera-to-world matrix uses column vectors, with metric translation. Bboxes
are integer [xmin, ymin, xmax, ymax], inclusive, in the submitted RGB image.
"""
from __future__ import annotations

import math

import numpy as np

from scripts.visual_press_controller import deproject_pixel, estimate_surface


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _finite_positive(value, name):
    _require(not isinstance(value, bool) and isinstance(value, (int, float))
             and math.isfinite(value) and value > 0, name + " must be finite and positive")
    return float(value)


def _pixel(value, width, height):
    if isinstance(value, dict):
        _require(set(value) == {"x", "y"}, "target_pixel requires exactly x and y")
        value = [value["x"], value["y"]]
    _require(isinstance(value, (list, tuple)) and len(value) == 2
             and all(type(v) is int for v in value), "target_pixel must contain integer image coordinates")
    x, y = value
    _require(0 <= x < width and 0 <= y < height, "target_pixel is outside the registered image")
    return x, y


def _box(value, width, height):
    _require(isinstance(value, (list, tuple)) and len(value) == 4
             and all(type(v) is int for v in value), "bbox_xyxy must contain four integers")
    x0, y0, x1, y1 = value
    _require(0 <= x0 < x1 < width and 0 <= y0 < y1 < height, "bbox_xyxy is invalid or outside the image")
    _require(x1 - x0 >= 6 and y1 - y0 >= 16, "Bottle box is too small for metric grounding")
    return x0, y0, x1, y1


def _circle_three(points):
    a, b, c = points
    matrix = 2. * np.vstack([b - a, c - a])
    if abs(np.linalg.det(matrix)) < 1e-9:
        return None
    center = np.linalg.solve(matrix, np.array([b @ b - a @ a, c @ c - a @ a]))
    radius = float(np.linalg.norm(a - center))
    return center, radius


def _refine_circle(points, initial=None):
    """Geometric least squares, with no fixed-radius or world-position target."""
    if initial is None:
        # Center the algebraic initialization to keep translated scenes stable.
        offset = points.mean(axis=0)
        local = points - offset
        fit = np.linalg.lstsq(np.column_stack([2 * local, np.ones(len(local))]),
                              np.sum(local ** 2, axis=1), rcond=None)[0]
        radius2 = fit[2] + fit[:2] @ fit[:2]
        _require(radius2 > 0, "Degenerate cylinder radius")
        center, radius = offset + fit[:2], math.sqrt(radius2)
    else:
        center, radius = np.asarray(initial[0]).copy(), float(initial[1])
    for _ in range(10):
        delta = points - center
        distances = np.linalg.norm(delta, axis=1)
        _require(np.all(distances > 1e-8), "Degenerate cylinder point cloud")
        residual = distances - radius
        jacobian = np.column_stack([-delta / distances[:, None], -np.ones(len(points))])
        correction = np.linalg.lstsq(jacobian, residual, rcond=None)[0]
        center -= correction[:2]
        radius -= correction[2]
        if np.linalg.norm(correction) < 1e-10:
            break
    return center, float(radius)


def _arc_span(points, center):
    angles = np.sort(np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0]))
    return float(2 * np.pi - np.max(np.diff(np.r_[angles, angles[0] + 2 * np.pi])))


def fit_upright_circle(points_xy, *, radius_bounds_m=(.022, .044), radial_tolerance_m=.001,
                       minimum_arc_degrees=65., minimum_inlier_fraction=.65):
    """Fit the visible XY arc; reject a label plane or an ill-conditioned sliver.

    This helper accepts points only, making the geometry independently testable.
    Radius bounds express the supported bottle class, not its actual radius.
    """
    points = np.asarray(points_xy, dtype=float)
    _require(points.ndim == 2 and points.shape[1] == 2 and len(points) >= 35
             and np.isfinite(points).all(), "Need at least 35 finite upper-body points")
    _require(len(radius_bounds_m) == 2, "radius_bounds_m requires lower and upper bounds")
    lower, upper = [_finite_positive(v, "radius bound") for v in radius_bounds_m]
    _require(lower < upper, "Radius bounds must be increasing")
    tolerance = _finite_positive(radial_tolerance_m, "radial_tolerance_m")
    if len(points) > 3000:
        points = points[np.linspace(0, len(points) - 1, 3000, dtype=int)]
    # A flat label, even with slight depth noise, cannot establish curvature.
    singular = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
    _require(singular[0] > 1e-7 and singular[1] / singular[0] >= .055,
             "Upper-body cloud is flat or has insufficient visible curvature")
    rng = np.random.default_rng(0)
    best = None
    for _ in range(320):
        candidate = _circle_three(points[rng.choice(len(points), 3, replace=False)])
        if candidate is None:
            continue
        center, radius = candidate
        if not lower <= radius <= upper:
            continue
        distances = np.abs(np.linalg.norm(points - center, axis=1) - radius)
        inliers = distances <= tolerance
        count = int(inliers.sum())
        if count < 35:
            continue
        score = (count, -float(np.mean(distances[inliers] ** 2)))
        if best is None or score > best[0]:
            best = score, center, radius, inliers
    _require(best is not None, "No upright bottle cylinder fits the selected cloud")
    inliers = best[3]
    center, radius = best[1:3]
    for _ in range(3):
        center, radius = _refine_circle(points[inliers], (center, radius))
        inliers = np.abs(np.linalg.norm(points - center, axis=1) - radius) <= tolerance
        _require(int(inliers.sum()) >= 35, "Cylinder refinement lost its supporting samples")
    selected = points[inliers]
    residual = np.linalg.norm(selected - center, axis=1) - radius
    rms = float(np.sqrt(np.mean(residual ** 2)))
    span = _arc_span(selected, center)
    _require(lower <= radius <= upper and float(inliers.mean()) >= minimum_inlier_fraction,
             "Cylinder radius or supporting inlier fraction is outside the supported class")
    _require(math.degrees(span) >= minimum_arc_degrees and rms <= tolerance,
             "Cylinder arc coverage or residual is insufficient")
    # Check sensitivity to point sampling, rather than claiming precision from
    # a small residual on an almost flat arc alone.
    centers, radii = [], []
    for _ in range(16):
        subset = selected[rng.choice(len(selected), max(35, len(selected) // 2), replace=True)]
        c, r = _refine_circle(subset, (center, radius))
        centers.append(c)
        radii.append(r)
    spread = float(np.linalg.norm(np.std(centers, axis=0)))
    _require(spread <= .002, "Cylinder center is unstable under sample resampling")
    return {"center_xy_m": center.tolist(), "radius_m": radius,
            "input_points": len(points), "inlier_points": len(selected),
            "inlier_fraction": float(inliers.mean()), "radial_rms_m": rms,
            "visible_arc_degrees": math.degrees(span), "bootstrap_center_std_m": spread,
            "bootstrap_radius_std_m": float(np.std(radii)),
            "radius_bounds_m": [lower, upper], "radial_tolerance_m": tolerance}


def estimate_bottle(rgb, depth, bbox_xyxy, target_pixel, intrinsics, camera_world_opencv, *,
                    bottle_height_m=.22, body_height_m=.17, grasp_offset_from_center_m=.02,
                    radius_bounds_m=(.022, .044), radial_tolerance_m=.001):
    """Return an image-grounded cylinder axis and calibrated native-grip point.

    The box must contain the whole bottle, including its cap and base; its body
    pixel selects the same surface component. The supplied RGB is used to enforce
    exact registration/dimensions, never to infer semantic object identities.
    """
    rgb, depth = np.asarray(rgb), np.asarray(depth)
    _require(rgb.dtype == np.uint8 and rgb.ndim == 3 and rgb.shape[2] == 3,
             "rgb must be the actual uint8 HxWx3 model image")
    height, width = rgb.shape[:2]
    _require(depth.shape == (height, width) and np.issubdtype(depth.dtype, np.number),
             "Depth must be registered to the exact submitted RGB dimensions")
    x0, y0, x1, y1 = _box(bbox_xyxy, width, height)
    u, v = _pixel(target_pixel, width, height)
    _require(x0 <= u <= x1 and y0 <= v <= y1, "Body pixel is outside the selected bottle box")
    total = _finite_positive(bottle_height_m, "bottle_height_m")
    body = _finite_positive(body_height_m, "body_height_m")
    _require(total > body and isinstance(grasp_offset_from_center_m, (int, float))
             and math.isfinite(grasp_offset_from_center_m), "Invalid calibrated bottle/gripper dimensions")
    seed = deproject_pixel(depth, u, v, intrinsics, camera_world_opencv)
    camera = np.asarray(camera_world_opencv, dtype=float)
    # deproject_pixel has already checked K and the proper rigid camera matrix.
    fx, fy, cx, cy = [float(intrinsics[key]) for key in ("fx", "fy", "cx", "cy")]
    rows, columns = np.mgrid[y0:y1 + 1, x0:x1 + 1]
    z = np.asarray(depth[y0:y1 + 1, x0:x1 + 1], dtype=float)
    valid = np.isfinite(z) & (z > 0)
    optical = np.column_stack([(columns[valid] - cx) * z[valid] / fx,
                               (rows[valid] - cy) * z[valid] / fy, z[valid]])
    points = optical @ camera[:3, :3].T + camera[:3, 3]
    # Remove shelf/background depths that a slightly padded visual box includes.
    radius_limit = float(radius_bounds_m[1])
    selected = (np.linalg.norm(points[:, :2] - seed[:2], axis=1) <= 2.5 * radius_limit)
    selected &= np.abs(points[:, 2] - seed[2]) <= 1.1 * total
    points = points[selected]
    _require(len(points) >= 100, "Bottle crop contains too little connected metric surface evidence")
    top_hint = float(np.quantile(points[:, 2], .995))
    neck_cap = total - body
    band = (points[:, 2] >= top_hint - neck_cap - .040)
    band &= points[:, 2] <= top_hint - neck_cap - .005
    circle = fit_upright_circle(points[band, :2], radius_bounds_m=radius_bounds_m,
                               radial_tolerance_m=radial_tolerance_m)
    axis = np.asarray(circle["center_xy_m"])
    radius = circle["radius_m"]
    radial = np.linalg.norm(points[:, :2] - axis, axis=1)
    cylinder_points = points[radial <= radius + .003]
    _require(len(cylinder_points) >= 100, "Fitted cylinder lacks full-height supporting evidence")
    top_hint = float(np.quantile(cylinder_points[:, 2], .995))
    cap_points = cylinder_points[np.abs(cylinder_points[:, 2] - top_hint) <= .002]
    _require(len(cap_points) >= 8, "Bottle cap top is not sufficiently observed")
    top = float(np.median(cap_points[:, 2]))
    bottom_observed = float(np.quantile(cylinder_points[:, 2], .005))
    observed_height = top - bottom_observed
    _require(abs(observed_height - total) <= .018,
             "Bottle is cropped/occluded or does not match the calibrated full-height class")
    base, center_z = top - total, top - total / 2.
    grasp_z = center_z + float(grasp_offset_from_center_m)
    _require(base + .015 <= seed[2] <= top - neck_cap + .005
             and abs(float(np.linalg.norm(seed[:2] - axis)) - radius) <= .012,
             "Selected body pixel is inconsistent with the fitted bottle")
    _require(base + .025 < grasp_z < top - neck_cap - .005, "Calibrated grip is outside the straight bottle body")
    return {
        "bbox_xyxy": [x0, y0, x1, y1], "target_pixel": {"x": u, "y": v},
        "selected_surface_point_world_m": seed.tolist(),
        "center_world_m": [*axis.tolist(), center_z], "radius_m": radius,
        "base_z_m": base, "top_z_m": top, "observed_bottom_z_m": bottom_observed,
        "observed_height_m": observed_height, "grasp_point_world_m": [*axis.tolist(), grasp_z],
        "upright_axis_world": [0., 0., 1.], "circle_fit": circle,
        "point_counts": {"crop_valid": int(valid.sum()), "local_cloud": len(points),
                         "upper_body_band": int(band.sum()), "cap_top": len(cap_points)},
        "class_calibration": {"bottle_height_m": total, "body_height_m": body,
                              "grasp_offset_from_center_m": float(grasp_offset_from_center_m),
                              "unlabelled_body_band_below_cap_m": [neck_cap + .005, neck_cap + .040]},
        "height_source": "observed_cap_top; base and grip offset use disclosed relative class dimensions",
        "source": "actual_registered_optical_depth_and_model_selected_box; no scene or object lookup",
    }


def estimate_place_surface(depth, target_pixel, intrinsics, camera_world_opencv, *, patch_radius=7):
    """Ground an image-selected, approximately horizontal supporting pad surface."""
    values = np.asarray(depth)
    _require(values.ndim == 2, "Placement depth must be HxW")
    u, v = _pixel(target_pixel, values.shape[1], values.shape[0])
    surface = estimate_surface(values, u, v, intrinsics, camera_world_opencv,
                               patch_radius=patch_radius, plane_tolerance_m=.0015)
    normal = np.asarray(surface["inward_normal_world"])
    if normal[2] < 0:
        normal = -normal
    _require(normal[2] >= .97, "Selected placement region is not a sufficiently horizontal support")
    return {"target_pixel": {"x": u, "y": v}, "point_world_m": surface["point_world_m"],
            "support_normal_world": normal.tolist(), "plane_fit": surface,
            "source": "model_selected_pixel_and_measured_depth_plane; no authored receiving pose"}


def estimate_place_region(rgb, depth, target_pixel, intrinsics, camera_world_opencv, *,
                          history=(), object_radius_m, clearance_m=.006):
    """Choose a supported interior point of an image-identified colored pad.

    The selected pixel identifies the visible surface, not a bottle-center
    command. Current and earlier registered RGB-D images contribute matching
    color/plane components only when their measured points overlap. We assume
    this identified support is locally convex, and use the convex hull of those
    *observed* points. We do not infer hidden rectangle edges or a catalog center.

    The maximum-inscribed-circle center is accepted only if the bottle footprint
    plus clearance fits the hull AND has dense measured support underneath it.
    Thus an unobserved hole inside a hull is not automatically safe to place on.
    History entries contain rgb, depth, intrinsics, camera_world_opencv; an
    optional decision_index is retained solely as provenance. Extra entry keys
    never enter the geometry calculation.
    """
    from scipy.ndimage import label
    from scipy.optimize import linprog
    from scipy.spatial import ConvexHull, cKDTree

    radius = _finite_positive(object_radius_m, "object_radius_m")
    clearance = _finite_positive(clearance_m, "clearance_m")
    current_rgb, current_depth = np.asarray(rgb), np.asarray(depth)
    _require(current_rgb.dtype == np.uint8 and current_rgb.ndim == 3 and current_rgb.shape[2] == 3
             and current_depth.shape == current_rgb.shape[:2], "Current RGB and optical depth must be registered")
    u, v = _pixel(target_pixel, current_rgb.shape[1], current_rgb.shape[0])
    selected = estimate_place_surface(current_depth, {"x": u, "y": v}, intrinsics, camera_world_opencv)
    origin, normal = np.asarray(selected["point_world_m"]), np.asarray(selected["support_normal_world"])
    seed_color = current_rgb[v, u].astype(float)
    _require(seed_color.max() >= 30 and (seed_color.max() - seed_color.min()) / seed_color.max() >= .15,
             "The support-region seed needs a clearly colored surface, not a dark or neutral occluder")
    seed_chroma = seed_color / np.linalg.norm(seed_color)
    axis_u = np.array([1., 0., 0.]) - normal * normal[0]
    axis_u /= np.linalg.norm(axis_u)
    basis = np.column_stack([axis_u, np.cross(normal, axis_u)])
    _require(isinstance(history, (list, tuple)), "history must be a sequence of earlier RGB-D observations")
    frames = [{"rgb": current_rgb, "depth": current_depth, "intrinsics": intrinsics,
               "camera_world_opencv": camera_world_opencv, "history_index": None, "decision_index": None}]
    for index, entry in enumerate(history):
        _require(isinstance(entry, dict) and {"rgb", "depth", "intrinsics", "camera_world_opencv"} <= set(entry),
                 "Each historical observation needs registered RGB-D and camera calibration")
        frames.append({key: entry[key] for key in ("rgb", "depth", "intrinsics", "camera_world_opencv")}
                      | {"history_index": index, "decision_index": entry.get("decision_index")})
    components, seed_component = [], None
    for frame_index, frame in enumerate(frames):
        colors, values = np.asarray(frame["rgb"]), np.asarray(frame["depth"])
        _require(colors.dtype == np.uint8 and colors.ndim == 3 and colors.shape[2] == 3
                 and values.shape == colors.shape[:2], "Historical RGB-D dimensions do not match")
        # Reuse the public camera validation without relying on any task frame.
        valid_depth = np.isfinite(values) & (values > 0)
        _require(valid_depth.any(), "Historical depth contains no metric samples")
        first_y, first_x = np.argwhere(valid_depth)[0]
        deproject_pixel(values, int(first_x), int(first_y), frame["intrinsics"], frame["camera_world_opencv"])
        k, transform = frame["intrinsics"], np.asarray(frame["camera_world_opencv"])
        magnitude = np.linalg.norm(colors.astype(float), axis=-1)
        chroma = colors.astype(float) / np.maximum(magnitude[:, :, None], 1.)
        mask = valid_depth & (magnitude > 30) & (np.linalg.norm(chroma - seed_chroma, axis=-1) <= .12)
        ys, xs = np.nonzero(mask)
        z = values[ys, xs]
        optical = np.column_stack([(xs - k["cx"]) * z / k["fx"], (ys - k["cy"]) * z / k["fy"], z])
        world = optical @ transform[:3, :3].T + transform[:3, 3]
        planar = np.abs((world - origin) @ normal) <= .001
        mask[ys[~planar], xs[~planar]] = False
        labels, count = label(mask, structure=np.ones((3, 3)))
        plane_points = (world - origin) @ basis
        point_labels = labels[ys, xs]
        for component in range(1, count + 1):
            cloud = plane_points[point_labels == component]
            if len(cloud) < 25:
                continue
            record = {"points": cloud, "tree": cKDTree(cloud), "frame_index": frame_index,
                      "history_index": frame["history_index"], "decision_index": frame["decision_index"]}
            components.append(record)
            if frame_index == 0 and labels[v, u] == component:
                seed_component = len(components) - 1
    _require(seed_component is not None, "Selected pixel has no sufficiently observed colored support component")
    # A component from another frame must overlap measured support already
    # associated with the seed. Same-colored, disconnected surfaces are excluded.
    included = {seed_component}
    for _ in range(len(components)):
        added = set()
        for index, component in enumerate(components):
            if index in included:
                continue
            for neighbor in included:
                if component["frame_index"] == components[neighbor]["frame_index"]:
                    continue
                distances = components[neighbor]["tree"].query(component["points"], k=1)[0]
                if np.count_nonzero(distances <= .006) >= 10:
                    added.add(index)
                    break
        if not added:
            break
        included.update(added)
    cloud = np.vstack([components[index]["points"] for index in sorted(included)])
    _require(len(cloud) >= 100, "Too little observed support to establish an interior")
    hull = ConvexHull(cloud)
    inequalities = np.column_stack([hull.equations[:, :2], np.ones(len(hull.equations))])
    solution = linprog([0., 0., -1.], A_ub=inequalities, b_ub=-hull.equations[:, 2],
                       bounds=[(None, None), (None, None), (0., None)], method="highs")
    _require(solution.success, "Cannot establish an interior circle in the observed support hull")
    center, inscribed_radius = solution.x[:2], float(solution.x[2])
    footprint = radius + clearance
    _require(inscribed_radius >= footprint + .002,
             "Observed support does not contain the bottle footprint plus clearance")
    # Verify that the actual intended footprint is observed, rather than merely
    # filling an unseen gap through the convexity assumption.
    grid = np.arange(-footprint, footprint + .002, .003)
    x, y = np.meshgrid(grid, grid)
    disk = np.column_stack([x.ravel(), y.ravel()])
    disk = disk[np.linalg.norm(disk, axis=1) <= footprint]
    distances = cKDTree(cloud).query(disk + center, k=1)[0]
    coverage = float(np.mean(distances <= .005))
    _require(coverage >= .98 and float(distances.max()) <= .0075,
             "The proposed footprint crosses an unobserved support gap or occlusion")
    world_center = origin + basis @ center
    vertices = origin + cloud[hull.vertices] @ basis.T
    used_frames = []
    for index in sorted({components[i]["frame_index"] for i in included}):
        records = [components[i] for i in included if components[i]["frame_index"] == index]
        used_frames.append({"kind": "current" if index == 0 else "historical",
                            "history_index": frames[index]["history_index"],
                            "decision_index": frames[index]["decision_index"],
                            "components": len(records), "points": sum(len(r["points"]) for r in records)})
    return {
        "target_pixel": {"x": u, "y": v}, "point_world_m": world_center.tolist(),
        "selected_surface_point_world_m": selected["point_world_m"],
        "support_normal_world": normal.tolist(), "plane_fit": selected["plane_fit"],
        "region": {"kind": "convex_hull_of_observed_matching_planar_surface",
                   "full_rectangle_or_hidden_boundary_inferred": False,
                   "convex_support_assumption": True, "vertices_world_m": vertices.tolist(),
                   "observed_bounds_world_m": {"min": vertices.min(axis=0).tolist(), "max": vertices.max(axis=0).tolist()},
                   "observed_hull_area_m2": float(hull.volume),
                   "maximum_inscribed_radius_m": inscribed_radius,
                   "object_radius_m": radius, "clearance_m": clearance,
                   "remaining_boundary_margin_m": inscribed_radius - footprint,
                   "footprint_observed_fraction": coverage, "footprint_sample_count": len(disk),
                   "maximum_footprint_distance_to_observation_m": float(distances.max())},
        "segmentation": {"selected_rgb": seed_color.tolist(), "normalized_rgb_distance_limit": .12,
                         "plane_distance_tolerance_m": .001, "cross_view_overlap_distance_m": .006,
                         "components_considered": len(components), "components_used": len(included),
                         "observed_points": len(cloud)},
        "source_frames": used_frames,
        "source": "model_pixel_identifies_colored_support; current_and_prior_actual_RGBD_define_observed_safe_interior; no task bounds or catalog center",
    }
