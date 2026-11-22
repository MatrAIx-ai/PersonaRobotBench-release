"""CPU-only source-native laptop edge-grasp authoring.

The source laptop stays at its exact first-frame pose and hinge coordinate.
An explicitly named fresh static support may expose its real BASE bevel and
underside. Native pad fitting, complete initial collision screening, and real
positive/negative physical controls are distinct gates.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import shutil

import numpy as np
from scipy.spatial import ConvexHull

import prepare_arctic_g1_candidate as base

VERSION = "arctic.g1_laptop_edge_grasp_author/1"


def ray_interval(equations, point, direction):
    """Closed ray/convex-hull interval; no assumed thickness or clearance."""
    equations = np.asarray(equations, dtype=float)
    point, direction = np.asarray(point, dtype=float), np.asarray(direction, dtype=float)
    if equations.ndim != 2 or equations.shape[1] != 4 or point.shape != (3,) or direction.shape != (3,):
        raise ValueError("Use finite three-dimensional hull, point and ray")
    if not np.isfinite(equations).all() or not np.isfinite(point).all() or not np.isfinite(direction).all() or np.linalg.norm(direction) == 0:
        raise ValueError("Use finite nonzero ray geometry")
    low, high = -math.inf, math.inf
    for row in equations:
        value, slope = float(row[:3] @ point + row[3]), float(row[:3] @ direction)
        if abs(slope) < 1e-12:
            if value > 1e-9: return None
        elif slope > 0: high = min(high, -value / slope)
        else: low = max(low, -value / slope)
    return None if low > high + 1e-9 else (low, high)


def native_skin_feature(vertices, outward_normal, *, band_m=.0001):
    """An actual native collider support patch, including rounded pad edges."""
    vertices, normal = np.asarray(vertices, dtype=float), np.asarray(outward_normal, dtype=float)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 4 or normal.shape != (3,):
        raise ValueError("Native collider vertices and a three-vector are required")
    if not np.isfinite(vertices).all() or not np.isfinite(normal).all() or abs(np.linalg.norm(normal) - 1.) > 1e-6:
        raise ValueError("Use finite native geometry and a unit skin normal")
    if not math.isfinite(band_m) or not 0 < band_m <= .0002: raise ValueError("Bound the native support-patch band")
    distances = vertices @ normal
    selected = vertices[distances >= distances.max() - band_m]
    return {"point_body_m": selected.mean(0).tolist(), "outward_normal_body": normal.tolist(),
            "support_vertex_count": len(selected), "native_vertices": len(vertices), "support_band_m": band_m,
            "basis": "Actual unchanged native collider support vertices; no authored pad geometry"}


def exposed_bevel_pairs(base_vertices, top_vertices):
    """Enumerate real BASE upper bevel/underside features clear of the TOP ray.

    Full finite hand-collider clearance must still be checked after fitting.
    This point/ray test alone cannot establish a feasible grasp.
    """
    base_vertices, top_vertices = np.asarray(base_vertices, dtype=float), np.asarray(top_vertices, dtype=float)
    if not np.isfinite(base_vertices).all() or not np.isfinite(top_vertices).all(): raise ValueError("Nonfinite native vertices")
    hull, top = ConvexHull(base_vertices), ConvexHull(top_vertices)
    rows = []
    for index, (simplex, plane) in enumerate(zip(hull.simplices, hull.equations)):
        normal = plane[:3]
        if normal[2] <= .5 or np.linalg.norm(normal[:2]) < .35: continue
        point = base_vertices[simplex].mean(0)
        if np.max(top.equations[:, :3] @ point + top.equations[:, 3]) < 1e-6: continue
        blocked = ray_interval(top.equations, point + .0002 * normal, normal)
        if blocked is not None and blocked[1] > 0 and blocked[0] < .06: continue
        interval = ray_interval(hull.equations, point, -normal)
        if interval is None: continue
        width = interval[1]
        if not .005 < width < .045: continue
        opposing_point = point - width * normal
        opposing_normal = hull.equations[np.argmax(hull.equations[:, :3] @ opposing_point + hull.equations[:, 3]), :3]
        cosine = float(normal @ opposing_normal)
        if cosine > -.55: continue
        rows.append({"facet_index": index, "points_world_m": [point.tolist(), opposing_point.tolist()],
                     "object_outward_normals_world": [normal.tolist(), opposing_normal.tolist()],
                     "native_aperture_m": float(width), "normal_cosine": cosine,
                     "finite_hand_footprint_checked": False, "physical_grasp_validated": False})
    return rows


def support_geometry(old_low, old_high, base_vertices, combined_com, upper_point, upper_normal,
                     *, overhang_m=.04, clearance_m=.001, minimum_com_margin_m=.03):
    low, high = np.asarray(old_low, dtype=float).copy(), np.asarray(old_high, dtype=float).copy()
    vertices, com = np.asarray(base_vertices, dtype=float), np.asarray(combined_com, dtype=float)
    point, normal = np.asarray(upper_point, dtype=float), np.asarray(upper_normal, dtype=float)
    if any(x.shape != (3,) for x in (low, high, com, point, normal)) or vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("Use native three-dimensional support geometry")
    if not all(np.isfinite(x).all() for x in (low, high, vertices, com, point, normal)) or np.any(high <= low):
        raise ValueError("Invalid native support geometry")
    if not .02 <= overhang_m <= .06 or not .0005 <= clearance_m <= .003 or not .02 <= minimum_com_margin_m <= .06:
        raise ValueError("Declare bounded edge exposure and support margins")
    axis = int(np.argmax(abs(normal[:2]))); sign = 1 if normal[axis] > 0 else -1
    cut = float(point[axis] - sign * overhang_m)
    if sign < 0: low[axis] = cut
    else: high[axis] = cut
    thickness = float(high[2] - low[2])
    high[2] = float(vertices[:, 2].min() - clearance_m); low[2] = high[2] - thickness
    margins = np.r_[com[:2] - low[:2], high[:2] - com[:2]]
    if np.any(high <= low) or margins.min() < minimum_com_margin_m:
        raise ValueError("Shortened support must retain the actual mass-weighted source COM inside its polygon")
    if high[2] >= vertices[:, 2].min(): raise ValueError("Support may not intersect the source object")
    return {"low_m": low.tolist(), "high_m": high.tolist(), "center_m": ((low + high)/2).tolist(),
            "dimensions_m": (high - low).tolist(), "edge_axis": "XY"[axis], "edge_sign": sign,
            "source_combined_com_world_m": com.tolist(), "com_polygon_margins_m": margins.tolist(),
            "minimum_com_margin_m": float(margins.min()), "source_initial_object_clearance_m": clearance_m,
            "edge_exposure_from_feature_m": overhang_m, "runtime_object_or_support_commands": False}


def inspect_native(candidate):
    from pxr import Usd, UsdGeom, UsdPhysics
    import arctic_grasp_physx as native
    folder = Path(candidate).resolve(strict=True); spec = base.preflight(folder)
    checker = json.loads(Path(spec["original_checker"]["path"]).read_text())
    if spec["number"] not in (413, 418, 432, 447) or checker["task_rules"]["require_lift"] is not False or set(checker["target_rules"]) != {"_unassigned"}:
        raise ValueError("Require the original unassigned, non-lifting laptop-grasp task")
    stage = Usd.Stage.Open(str(folder / spec["scene"])); cache = UsdGeom.XformCache()
    geometry = native.owned_collision_vertices(stage, stage.GetPrimAtPath("/World/Object"), spec["object_bodies"])
    vertices, poses, mass_rows = {}, {}, []
    for path in spec["object_bodies"]:
        prim = stage.GetPrimAtPath(path); transform = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=float).T
        vertices[path] = np.asarray(geometry[path]) @ transform[:3, :3].T + transform[:3, 3]
        poses[path] = transform.tolist(); api = UsdPhysics.MassAPI(prim)
        mass, com = float(api.GetMassAttr().Get()), np.asarray(api.GetCenterOfMassAttr().Get(), dtype=float)
        if not math.isfinite(mass) or mass <= 0 or not np.isfinite(com).all(): raise ValueError("Require native mass and COM")
        mass_rows.append((mass, transform[:3, :3] @ com + transform[:3, 3]))
    bottom, top = spec["object_bodies"]
    if not bottom.endswith("/bottom") or not top.endswith("/bottom/top"): raise ValueError("Unexpected source laptop body graph")
    combined = sum(m * p for m, p in mass_rows)/sum(m for m, _ in mass_rows)
    table = stage.GetPrimAtPath(spec["support_body"])
    if not table.IsA(UsdGeom.Cube) or UsdPhysics.RigidBodyAPI(table).GetKinematicEnabledAttr().Get() is not True:
        raise ValueError("Require the original authored static cube support")
    corners = np.array([[x,y,z] for x in (-.5,.5) for y in (-.5,.5) for z in (-.5,.5)]) * UsdGeom.Cube(table).GetSizeAttr().Get()
    t = np.asarray(cache.GetLocalToWorldTransform(table), dtype=float).T
    if np.max(abs(t[:3,:3] - np.diag(np.diag(t[:3,:3])))) > 1e-8: raise ValueError("Require axis-aligned support")
    corners = corners @ t[:3,:3].T + t[:3,3]
    return spec, vertices, {"source_object_world_transforms": poses, "source_combined_com_world_m": combined.tolist(),
        "table_low_m": corners.min(0).tolist(), "table_high_m": corners.max(0).tolist(),
        "original_checker": spec["original_checker"], "source_arrays_changed": False,
        "bevel_pairs": exposed_bevel_pairs(vertices[bottom], vertices[top]), "runtime_model_calls": 0, "new_simulations": 0}


def author_support(parent, output, pair):
    from pxr import Gf, Usd, UsdGeom, UsdUtils
    parent = Path(parent).resolve(strict=True); original, vertices, native = inspect_native(parent)
    upper_index = int(np.argmax(np.asarray(pair["object_outward_normals_world"])[:,2]))
    support = support_geometry(native["table_low_m"], native["table_high_m"], vertices[original["object_bodies"][0]],
        native["source_combined_com_world_m"], pair["points_world_m"][upper_index], pair["object_outward_normals_world"][upper_index])
    output = Path(output).absolute(); output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(parent / original["scene"], output / original["scene"])
    shutil.copyfile(original["generator_snapshot"]["path"], output / "generator_snapshot.py")
    shutil.copyfile(__file__, output / "laptop_author_snapshot.py")
    stage = Usd.Stage.Open(str(output / original["scene"])); cube = UsdGeom.Cube(stage.GetPrimAtPath(original["support_body"]))
    matrix = np.eye(4); matrix[:3,:3] = np.diag(support["dimensions_m"])/float(cube.GetSizeAttr().Get()); matrix[:3,3] = support["center_m"]
    UsdGeom.Xformable(cube.GetPrim()).MakeMatrixXform().Set(Gf.Matrix4d(matrix.T.tolist())); stage.GetRootLayer().Save()
    cache = UsdGeom.XformCache()
    for path, expected in native["source_object_world_transforms"].items():
        actual = np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path)), dtype=float).T
        if not np.array_equal(actual, expected): raise ValueError("Source object transform changed while authoring support")
    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(output / original["scene"]))
    deps = {str(Path(layer.realPath).resolve()) for layer in layers if layer.realPath} | {str(Path(p).resolve()) for p in assets}
    deps.discard(str(output / original["scene"]))
    if unresolved or deps != {r["path"] for r in original["asset_dependencies"]}: raise ValueError("Native asset dependencies changed")
    spec = copy.deepcopy(original); spec["scene_sha256"] = base.digest(output / spec["scene"])
    spec["generator_snapshot"] = base.artifact(output / "generator_snapshot.py")
    spec["preparation_sources"] += [base.artifact(parent / "g1_candidate.json"), base.artifact(parent / original["scene"]),
        base.artifact(__file__), base.artifact(output / "laptop_author_snapshot.py")]
    spec["laptop_edge_fixture"] = {"schema_version": VERSION, "support": support,
        "parent_candidate": base.artifact(parent / "g1_candidate.json"), "prospective_native_surface_features": pair,
        "source_object_pose_hinge_meshes_masses_limits_unchanged": True, "source_arrays_changed": False,
        "original_checker_thresholds_changed": False, "all_three_physical_controls_required": True,
        "task_outcome": "NOT_EVALUATED", "source_persona_outcome": "NOT_EVALUATED"}
    base.save(output / "g1_candidate.json", spec); base.preflight(output)
    return spec


def hand_object_collisions(candidate, model, spec, hand_q, palm_pose):
    """Whole finite native hand shapes against both source laptop parts."""
    from pxr import Usd, UsdGeom, UsdPhysics
    import arctic_g1_kinematics as ik
    import audit_arctic_g1_initial_collisions as audit
    stage = Usd.Stage.Open(str(Path(candidate) / spec["scene"])); cache = UsdGeom.XformCache()
    original_poses = model.poses(spec["initial_joint_positions_rad"])
    poses = model.poses({**spec["initial_joint_positions_rad"], **hand_q})
    change = ik.pose_matrix(**palm_pose) @ np.linalg.inv(poses[model.palm_body])
    _, colliders, _, unsupported, _ = audit.inventory(candidate)
    if unsupported: raise ValueError("Unsupported enabled native collider")
    scene = [row for row in colliders if row["role"] == "object"]
    overlaps, tested = [], 0
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        path = str(prim.GetPath())
        if not path.startswith("/World/Robot/RightHand/") or not prim.HasAPI(UsdPhysics.CollisionAPI): continue
        if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False: continue
        owner = prim
        while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI): owner = owner.GetParent()
        owner_path = str(owner.GetPath())
        matrix = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=float).T
        matrix = change @ poses[owner_path] @ np.linalg.inv(original_poses[owner_path]) @ matrix
        kind, kwargs = prim.GetTypeName(), {}
        if kind == "Mesh": kwargs["points"] = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
        elif kind == "Sphere": kwargs["radius"] = UsdGeom.Sphere(prim).GetRadiusAttr().Get()
        elif kind == "Cylinder":
            c = UsdGeom.Cylinder(prim); kwargs.update(radius=c.GetRadiusAttr().Get(),height=c.GetHeightAttr().Get(),axis=c.GetAxisAttr().Get())
        elif kind == "Cube": kwargs["size"] = UsdGeom.Cube(prim).GetSizeAttr().Get()
        else: raise ValueError("Unsupported native hand collider: " + kind)
        inner, _, low, high = audit.geometry(kind,matrix,**kwargs); tested += 1
        for other in scene:
            if np.any(np.minimum(high,other["high"]) - np.maximum(low,other["low"]) < 0): continue
            radius = audit.convex_intersection_radius(inner,other["inner"])
            if radius > 1e-7:
                overlaps.append({"hand_collider":path,"hand_body":owner_path,"object_body":other["owner"],
                    "input_intersection_radius_m":radius})
    return {"status":"INPUT_CONVEX_OVERLAP_FOUND" if overlaps else "NO_POSITIVE_VOLUME_HAND_OBJECT_INPUT_OVERLAP",
        "hand_colliders_checked":tested,"object_colliders_checked":len(scene),"positive_overlap_pairs":overlaps,
        "purpose_filter_used":False,"physical_grasp_validated":False}


def transform_halfspaces(equations, rigid):
    equations,rigid=np.asarray(equations,dtype=float),np.asarray(rigid,dtype=float)
    if rigid.shape!=(4,4) or not np.isfinite(rigid).all() or not np.allclose(rigid[:3,:3].T@rigid[:3,:3],np.eye(3),atol=1e-8):
        raise ValueError("Native articulated body transform must be finite and rigid")
    normals=equations[:,:3]@rigid[:3,:3].T
    return np.c_[normals,equations[:,3]-normals@rigid[:3,3]]


def waypoint_collision_gate(candidate, model, q):
    import audit_arctic_g1_initial_collisions as audit
    spec,colliders,_,unsupported,_=audit.inventory(candidate)
    if unsupported: raise ValueError("Unscreened enabled collision geometry")
    original=model.poses(spec["initial_joint_positions_rad"]); desired=model.poses(q)
    robot=[r for r in colliders if r["role"]=="robot"]; scene=[r for r in colliders if r["role"] in ("object","table")]
    overlaps=[]
    for a in robot:
        change=desired[a["owner"]]@np.linalg.inv(original[a["owner"]])
        corners=np.array([[x,y,z] for x in (a["low"][0],a["high"][0]) for y in (a["low"][1],a["high"][1]) for z in (a["low"][2],a["high"][2])])
        corners=corners@change[:3,:3].T+change[:3,3]; low,high=corners.min(0),corners.max(0)
        inner=transform_halfspaces(a["inner"],change)
        for b in scene:
            if np.any(np.minimum(high,b["high"])-np.maximum(low,b["low"])<0): continue
            radius=audit.convex_intersection_radius(inner,b["inner"])
            if radius>1e-7: overlaps.append({"robot_collider":a["path"],"scene_collider":b["path"],"input_intersection_radius_m":radius})
    return {"status":"INPUT_CONVEX_OVERLAP_FOUND" if overlaps else "NO_POSITIVE_VOLUME_ROBOT_SCENE_INPUT_OVERLAP",
        "robot_colliders":len(robot),"scene_colliders":len(scene),"ignored_enabled_geometry_count":len(unsupported),
        "positive_overlap_pairs":overlaps,"scope":"Declared native FK waypoint; no swept path, self-collision, cooked or physical grasp claim"}


def selected_native_pair(base_vertices):
    """An exposed front-right BASE bevel patch, reconstructed from native CAD."""
    vertices = np.asarray(base_vertices,dtype=float); hull = ConvexHull(vertices)
    index, weights = 98, np.array([.01,.98,.01])
    if index >= len(hull.simplices): raise ValueError("The declared native laptop facet is unavailable")
    normal = hull.equations[index,:3]; point = weights @ vertices[hull.simplices[index]]
    if normal[1] >= -.65 or not .65 < normal[2] < .75: raise ValueError("Native laptop facet differs from the prospective recipe")
    interval = ray_interval(hull.equations,point,-normal)
    if interval is None or not .015 < interval[1] < .035: raise ValueError("Native aperture differs from the prospective recipe")
    opposing = point - interval[1]*normal
    lower = hull.equations[np.argmax(hull.equations[:,:3]@opposing+hull.equations[:,3]),:3]
    if normal@lower >= -.55: raise ValueError("Native contact features are insufficiently opposed")
    return {"points_world_m":[point.tolist(),opposing.tolist()],"object_outward_normals_world":[normal.tolist(),lower.tolist()],
        "native_aperture_m":float(interval[1]),"normal_cosine":float(normal@lower),
        "native_base_hull_facet":index,"barycentric_weights":weights.tolist(),
        "finite_hand_footprint_checked":False,"physical_grasp_validated":False}


def compressed_hand_targets(model, spec, features, fitted, pair, *, compression_m=.0007):
    """Bounded native drive targets; actual contact force remains unmeasured."""
    import arctic_native_pad_fit as fit
    from scipy.optimize import least_squares
    import arctic_g1_kinematics as ik
    initial = {**spec["initial_joint_positions_rad"],**fitted["hand_joint_targets_rad"]}
    names = list(fit.FINGER_VARIABLES); low=np.array([model.limits[n][0] for n in names]); high=np.array([model.limits[n][1] for n in names])
    x0=np.array([initial[n] for n in names]); transform=ik.pose_matrix(**fitted["palm_pose"])
    targets=np.asarray(pair["points_world_m"]) - np.asarray(pair["object_outward_normals_world"])*compression_m
    def points(x):
        q={**initial,**dict(zip(names,x))}
        return np.array([transform[:3,:3]@fit.relative_pad(model,q,f)[0]+transform[:3,3] for f in features])
    def residual(x): return np.r_[(points(x)-targets).ravel(),.0003*(x-x0)]
    result=least_squares(residual,x0,bounds=(low,high),max_nfev=300,xtol=1e-11,ftol=1e-11,gtol=1e-11)
    q={**initial,**dict(zip(names,map(float,result.x)))}; model.validate_q(q)
    error=float(np.linalg.norm(points(result.x)-targets,axis=1).max())
    if error>.0001: raise ValueError("Native finger closure did not reach the prospectively declared compression targets")
    return {n:q[n] for n in fitted["hand_joint_targets_rad"]},{"requested_kinematic_compression_m":compression_m,
        "target_point_fit_error_m":error,"native_bounds_unchanged":True,
        "interpretation":"Motor-drive targets toward the real surfaces; runtime nonpenetration, force and slip need actual controls",
        "physical_success":"NOT_EVALUATED"}


def native_motor_plan(steps, spec):
    """Persist the input schema, keeping derived duration in the frozen job."""
    import arctic_g1_grasp_run as physical
    plan={"schema_version":"arctic.g1_joint_motor_plan/1","steps":copy.deepcopy(steps)}
    physical.validate_plan(plan,spec)
    return plan


def prepare(parent, output):
    from pxr import Usd
    from scipy.spatial.transform import Rotation
    import arctic_g1_kinematics as ik
    import arctic_native_pad_fit as fit
    import arctic_grasp_physx as native
    import author_arctic_g1_placement as placement
    import author_arctic_g1_reset_pose as reset
    import audit_arctic_g1_initial_collisions as audit
    import arctic_g1_grasp_run as physical
    parent=Path(parent).resolve(strict=True); spec,vertices,inspection=inspect_native(parent)
    if spec["number"]!=413: raise ValueError("The first prospective CPU recipe is explicitly source-specific to413")
    output=Path(output).absolute(); output.mkdir(parents=True,exist_ok=False)
    model,_=ik.load_candidate(parent); pair=selected_native_pair(vertices[spec["object_bodies"][0]])
    stage=Usd.Stage.Open(str(parent/spec["scene"])); features=fit.native_pad_features(stage,spec)
    local=native.owned_collision_vertices(stage,stage.GetPrimAtPath("/World/Robot/RightHand"),spec["hand_links"]["right"].values())
    direction=[0.,-math.cos(math.radians(15)),-math.sin(math.radians(15))]
    features[0].update(native_skin_feature(local[features[0]["body"]],direction))
    normals=np.asarray(pair["object_outward_normals_world"]); points=np.asarray(pair["points_world_m"])
    fitted=fit.fit_native_pad_pair(model,spec,features,points+normals*.0001,normals,max_nfev=450)
    if not fitted["success"]: raise ValueError("Native skin/aperture fit failed")
    hand_gate=hand_object_collisions(parent,model,spec,fitted["hand_joint_targets_rad"],fitted["palm_pose"])
    if hand_gate["positive_overlap_pairs"]: raise ValueError("The finite hand footprint intersects a source laptop part")
    pair["finite_hand_footprint_checked"]=True
    support_candidate=output/"support_candidate"; author_support(parent,support_candidate,pair)
    new_base=np.eye(4); new_base[:3,:3]=Rotation.from_euler("z",90,degrees=True).as_matrix();new_base[:3,3]=[.05,-.45,.70]
    change=new_base@np.linalg.inv(model.world_from_base)
    wrist=model.forward(spec["initial_joint_positions_rad"],spec["hand_mounts"]["right"]["wrist_body"])
    placement_candidate=output/"placement_candidate"
    placement.author(support_candidate,placement_candidate,neutral_wrist_position_m=(change@wrist)[:3,3].tolist(),yaw_delta_degrees=90.)
    placed,placed_spec=ik.load_candidate(placement_candidate)
    q={**placed_spec["initial_joint_positions_rad"],**fitted["hand_joint_targets_rad"],"waist_pitch_joint":.4}
    waypoints=[]; reset_q=None
    for offset in ([0.,-.08,.06],[0.,-.03,0.],[0.,0.,0.]):
        position=np.asarray(fitted["palm_pose"]["position_m"])+offset
        solved=placed.solve(q,position,fitted["palm_pose"]["orientation_wxyz"],position_tolerance_m=.0002,orientation_tolerance_rad=.003,max_nfev=450,restarts=4)
        waypoints.append(solved)
        if not solved["success"]: raise ValueError("The native whole-G1 arm cannot reach the authored waypoint")
        q.update(solved["joint_targets_rad"])
        if reset_q is None: reset_q=q.copy()
    candidate=output/"candidate"; reset.author(placement_candidate,candidate,joint_targets_rad=reset_q)
    complete=audit.audit(candidate); base.save(output/"complete_initial_collision_audit.json",complete)
    final,final_spec=ik.load_candidate(candidate)
    waypoint_gates=[]
    for solved in waypoints:
        waypoint_gates.append(waypoint_collision_gate(candidate,final,{**final_spec["initial_joint_positions_rad"],**solved["joint_targets_rad"]}))
    closure,closure_record=compressed_hand_targets(final,final_spec,features,fitted,pair)
    steps=[{"joint_targets_rad":waypoints[0]["joint_targets_rad"],"duration_s":2.},
        {"joint_targets_rad":waypoints[1]["joint_targets_rad"],"duration_s":3.},
        {"joint_targets_rad":waypoints[2]["joint_targets_rad"],"duration_s":3.},
        {"joint_targets_rad":closure,"duration_s":3.},
        {"joint_targets_rad":closure,"duration_s":3.}]
    plan=native_motor_plan(steps,final_spec);base.save(output/"positive_motor_plan.json",plan)
    wrong=native_motor_plan([{"joint_targets_rad":{"left_index_MCP_FE":.1},"duration_s":2.}],final_spec)
    base.save(output/"wrong_action_motor_plan.json",wrong)
    physical_jobs=[]
    gates_clear=all(r["status"]=="NO_POSITIVE_VOLUME_ROBOT_SCENE_INPUT_OVERLAP" for r in waypoint_gates)
    if complete["status"]=="NO_POSITIVE_VOLUME_ROBOT_SCENE_INPUT_OVERLAP" and complete["enabled_colliders"]==91 and complete["ignored_enabled_geometry_count"]==0 and gates_clear:
        for mode,motor_plan in (("positive",output/"positive_motor_plan.json"),("no_action",None),("wrong_action",output/"wrong_action_motor_plan.json")):
            folder=output/(mode+"_job")
            physical.prepare(candidate,folder,mode=mode,motor_plan=motor_plan,selected="right_index_elastomer",opposing="right_thumb_elastomer",part="base")
            physical_jobs.append(base.artifact(folder/"job.json"))
    report={"schema_version":VERSION,"number":413,"status":"CPU_PROSPECTIVE_CONTROLS_READY" if physical_jobs else "CPU_INITIAL_COLLISION_GATE_BLOCKED",
        "candidate":base.artifact(candidate/"g1_candidate.json"),"inspection":inspection,"pair":pair,"features":features,
        "pad_fit":fitted,"finite_hand_object_gate":hand_gate,"whole_arm_waypoints":waypoints,"whole_robot_waypoint_collision_gates":waypoint_gates,"closure_geometry":closure_record,
        "complete_initial_collision_audit":base.artifact(output/"complete_initial_collision_audit.json"),
        "physical_jobs":physical_jobs,"original_checker":spec["original_checker"],"all_physical_controls_required":True,
        "task_outcome":"NOT_EVALUATED","physical_quality":"NOT_EVALUATED","source_persona_outcome":"NOT_EVALUATED",
        "new_simulations":0,"runtime_model_calls":0,
        "settled_object_pose":"Initial source pose is exact; CAD-authored prospective targets require actual post-settle physical verification"}
    base.save(output/"laptop_preparation.json",report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("inspect","prepare"))
    parser.add_argument("--candidate", type=Path, required=True); parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mode=="prepare": report=prepare(args.candidate,args.out)
    else:
        _, _, report = inspect_native(args.candidate)
        report.update(schema_version=VERSION, status="CPU_NATIVE_LAPTOP_BEVELS_NOT_PHYSICALLY_VALIDATED")
        base.save(args.out, report)
    print(json.dumps({"status": report["status"]}))


if __name__ == "__main__": main()
