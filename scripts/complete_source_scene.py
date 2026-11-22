#!/usr/bin/env python3
"""Explicit plane-based hypotheses for bounded holes in a source-visible scene.

The frozen observed scene is read-only. This script writes a separate USD layer
with inferred surfaces and source-fitted low-frequency colors, without textures
of occluding people, new furniture, collision shapes or physical-success claims.
No USD import occurs until a build/load function is called (safe before Kit).
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from source_scene_geometry import checked_artifact, triangulate_visible_surface, validate_intrinsics
from source_scene_objects import artifact, fit_tabletop_plane, load_scene_object_evidence


def retained_pixel_coverage(pixels, faces, shape):
    """Conservative raster coverage of the actual retained observed triangles."""
    import cv2
    pixels, faces = np.asarray(pixels), np.asarray(faces)
    if (pixels.ndim != 2 or pixels.shape[1] != 2 or faces.ndim != 2 or faces.shape[1] != 3
            or not np.issubdtype(pixels.dtype, np.integer) or not np.issubdtype(faces.dtype, np.integer)
            or faces.size == 0 or faces.min() < 0 or faces.max() >= len(pixels)
            or np.any(pixels < 0) or np.any(pixels[:, 0] >= shape[1]) or np.any(pixels[:, 1] >= shape[0])):
        raise ValueError('Invalid retained source-pixel triangle topology')
    out = np.zeros(shape, np.uint8)
    for face in faces:
        cv2.fillConvexPoly(out, np.asarray(pixels[face], np.int32), 1)
    return out.astype(bool)


def sampling_margin_masks(table_allowed, floor_allowed, table_footprint, observed_coverage, margin_pixels=4):
    """Explicitly inferred narrow sampling seams, with observed pixels immutable.

    Table ownership is confined to its reviewed visible-surface convex hull.
    Floor may not cross that hull. This is a derived mask hypothesis, not a
    reclassification of source pixels as observed or a recovered photograph.
    """
    import cv2
    arrays = [np.asarray(x) for x in (table_allowed, floor_allowed, table_footprint, observed_coverage)]
    if (any(a.ndim != 2 or a.dtype != np.bool_ or a.shape != arrays[0].shape for a in arrays)
            or isinstance(margin_pixels, bool) or not isinstance(margin_pixels, (int, np.integer))
            or not 1 <= margin_pixels <= 4):
        raise ValueError('Sampling margin requires same-size boolean masks and a declared 1..4 pixel bound')
    table, floor, footprint, observed = arrays
    if np.any(table & floor) or np.any(table & ~footprint) or np.any(floor & footprint):
        raise ValueError('Original reviewed table/floor ownership must be disjoint and respect the tabletop footprint')
    yy, xx = np.mgrid[-margin_pixels:margin_pixels+1, -margin_pixels:margin_pixels+1]
    kernel = (xx*xx+yy*yy <= margin_pixels**2).astype(np.uint8)
    table_new = cv2.dilate(table.astype(np.uint8), kernel).astype(bool) & footprint & ~observed
    floor_new = cv2.dilate(floor.astype(np.uint8), kernel).astype(bool) & ~footprint & ~observed & ~table_new
    return table_new, floor_new, {'kind': 'derived_sampling_margin_not_observation',
        'euclidean_margin_pixels': int(margin_pixels), 'table_priority_within_source_visible_convex_hull': True,
        'observed_overlap_pixels': int(((table_new | floor_new) & observed).sum()),
        'region_overlap_pixels': int((table_new & floor_new).sum()),
        'table_original_allowed_pixels': int(table.sum()), 'floor_original_allowed_pixels': int(floor.sum()),
        'table_added_margin_pixels': int((table_new & ~table).sum()),
        'floor_added_margin_pixels': int((floor_new & ~floor).sum())}


def plane_camera_points(intrinsics, camera_to_world, normal_world, origin_world):
    """Intersect original pixel-center rays with a source-supported world plane."""
    shape = (intrinsics['height'], intrinsics['width'])
    fx, fy, cx, cy = validate_intrinsics(intrinsics, shape)
    rotation, normal, origin = map(lambda x: np.asarray(x, float), (camera_to_world, normal_world, origin_world))
    if (rotation.shape != (3, 3) or not np.isfinite(rotation).all()
            or not np.allclose(rotation.T@rotation, np.eye(3), atol=1e-9)
            or abs(np.linalg.det(rotation)-1) > 1e-9
            or normal.shape != (3,) or origin.shape != (3,)
            or not np.isfinite(normal).all() or not np.isfinite(origin).all()
            or not np.isclose(np.linalg.norm(normal), 1., atol=1e-8)):
        raise ValueError('Plane/camera frame must be a finite proper metric rigid convention')
    yy, xx = np.indices(shape, dtype=float)
    rays = np.stack([(xx+.5-cx)/fx, (yy+.5-cy)/fy, np.ones(shape)], -1)
    denominator = rays@rotation.T@normal
    depth = np.full(shape, np.nan)
    np.divide(np.dot(origin, normal), denominator, out=depth, where=np.abs(denominator) > 1e-8)
    positive = np.isfinite(depth)&(depth > 0)
    points = rays*depth[..., None]; points[~positive] = np.nan
    return points, positive


def select_supported_holes(camera_points, camera_to_world, allowed, observed_coverage,
                           support_world, maximum_extrapolation_m, *, allow_extended_hypothesis=False):
    """Never replace observed pixels, and bound extension from visible support."""
    points = np.asarray(camera_points, float); allowed = np.asarray(allowed, bool)
    covered = np.asarray(observed_coverage, bool); support = np.asarray(support_world, float)
    if (points.shape != (*allowed.shape, 3) or covered.shape != allowed.shape
            or support.ndim != 2 or support.shape[1] != 3 or len(support) < 3
            or not np.isfinite(support).all() or not np.isfinite(maximum_extrapolation_m)
            or not 0 < maximum_extrapolation_m <= (4. if allow_extended_hypothesis else 1.)):
        raise ValueError('Completion requires finite visible support and a declared bounded extension')
    candidate = allowed & ~covered & np.isfinite(points).all(-1) & (points[..., 2] > 0)
    distance = np.full(allowed.shape, np.nan)
    if candidate.any():
        world = points[candidate]@np.asarray(camera_to_world).T
        distance[candidate] = cKDTree(support).query(world)[0]
    selected = candidate & (distance <= maximum_extrapolation_m)
    return selected, distance, {'allowed_pixels': int(allowed.sum()),
        'observed_allowed_pixels_preserved': int((allowed&covered).sum()),
        'unobserved_positive_depth_candidates': int(candidate.sum()),
        'candidate_pixels_exceeding_extrapolation': int((candidate&~selected).sum()),
        'eligible_inferred_pixels': int(selected.sum()), 'maximum_extrapolation_m': maximum_extrapolation_m,
        'farther_than_045m_selected_pixels': int((selected&(distance > .45)).sum()),
        'extended_hypothesis_authorized': bool(allow_extended_hypothesis),
        'maximum_selected_support_distance_m': float(distance[selected].max()) if selected.any() else None}


def fit_surface_colors(rgb, support_pixels, support_world, target_world, plane_transform):
    """Low-frequency color hypothesis; no hidden photograph/wood grain inferred."""
    pixels = np.asarray(support_pixels, int); surface = np.asarray(support_world, float)
    if len(surface) != len(pixels) or len(surface) < 30:
        raise ValueError('Need visible source RGB support for inferred appearance')
    transform = np.asarray(plane_transform, float)
    uv = (surface-transform[:3, 3])@transform[:3, :2]
    target_uv = (np.asarray(target_world)-transform[:3, 3])@transform[:3, :2]
    colors = np.asarray(rgb)[pixels[:, 1], pixels[:, 0], :3].astype(float)/255.
    center = uv.mean(0); scale = np.maximum(uv.std(0), 1e-3)
    X = np.column_stack([np.ones(len(uv)), (uv-center)/scale])
    target_X = np.column_stack([np.ones(len(target_uv)), (target_uv-center)/scale])
    coefficient = np.linalg.lstsq(X, colors, rcond=None)[0]
    for _ in range(8):
        residual = np.linalg.norm(X@coefficient-colors, axis=1)
        weights = np.minimum(1., .08/np.maximum(residual, 1e-12))
        coefficient = np.linalg.lstsq(X*weights[:, None]**.5, colors*weights[:, None]**.5, rcond=None)[0]
    lower, upper = np.percentile(colors, [5, 95], axis=0)
    estimated_srgb = np.clip(target_X@coefficient, lower, upper)
    # USD vertex emissiveColor is linear; source RGB texture is sRGB.
    linear = np.where(estimated_srgb <= .04045, estimated_srgb/12.92, ((estimated_srgb+.055)/1.055)**2.4)
    return linear, {'kind': 'hypothesized_low_frequency_color_from_visible_RGB',
        'model': 'Robust affine color over plane coordinates, clamped to visible support 5th/95th percentiles',
        'hidden_texture_recovered': False, 'uv_center_m': center.tolist(), 'uv_scale_m': scale.tolist(),
        'coefficient_srgb': coefficient.tolist(), 'clamp_srgb_min': lower.tolist(), 'clamp_srgb_max': upper.tolist(),
        'visible_support_pixel_count': len(pixels),
        'source_color_fit_rms_srgb': float(np.sqrt(np.mean((X@coefficient-colors)**2))),
        'material': 'emissive linear vertex colors; not inferred reflectance or relighting'}


def read_reviewed_masks(region, geometry):
    review_path = checked_artifact(region['review_evidence']); review = json.loads(review_path.read_text())
    frame_keys = [k for k in ('local_frame_zero_based', 'local_frame_index') if k in review]
    if (review.get('reviewed') is not True or not review.get('review_note')
            or review.get('source_rgb_sha256') != geometry['source_artifacts']['rgb']['sha256']
            or not frame_keys or any(review[k] != geometry['source_frame']['local_frame_zero_based'] for k in frame_keys)):
        raise ValueError('Completion masks require an explicit exact-frame/source-RGB review')
    for key in ('dataset', 'sample_id', 'user_id'):
        if key in review and review[key] != geometry[key]:
            raise ValueError('Completion mask review identity differs: '+key)
    described = review.get('regions', {}).get(region['name'], review)
    arrays = []
    for key in ('visible_support_mask', 'allowed_completion_mask'):
        path = checked_artifact(region[key])
        if described.get(key) != region[key]:
            raise ValueError('Completion mask differs from its reviewed output: '+key)
        array = np.asarray(Image.open(path))
        if array.shape != (geometry['intrinsics']['height'], geometry['intrinsics']['width']) or not np.isin(array, [0, 255]).all():
            raise ValueError('Completion masks must be binary original-source-size images')
        arrays.append(array != 0)
    return arrays[0], arrays[1]


def _write_completion_usd(path, regions):
    from pxr import Sdf, Usd, UsdGeom, UsdShade, Vt
    stage = Usd.Stage.CreateNew(str(path)); UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, '/SceneCompletion'); stage.SetDefaultPrim(root.GetPrim())
    root.GetPrim().SetCustomDataByKey('provenance_kind', 'authored_hypothesized_completion_not_source_ground_truth')
    for name, mesh, colors in regions:
        primpath = '/SceneCompletion/'+name.title()
        m = UsdGeom.Mesh.Define(stage, primpath)
        m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(mesh['vertices'].astype(np.float32)))
        m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(mesh['faces']), 3, np.int32)))
        m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(mesh['faces'].astype(np.int32).reshape(-1)))
        m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none); m.CreateDoubleSidedAttr(True)
        m.GetPrim().SetCustomDataByKey('semantic_label', name+'_hypothesized_plane_patch')
        m.GetPrim().SetCustomDataByKey('source_observed', False)
        UsdGeom.PrimvarsAPI(m).CreatePrimvar('displayColor', Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex).Set(Vt.Vec3fArray.FromNumpy(colors.astype(np.float32)))
        material = UsdShade.Material.Define(stage, primpath+'/Material')
        reader = UsdShade.Shader.Define(stage, primpath+'/Material/Color')
        reader.CreateIdAttr('UsdPrimvarReader_float3'); reader.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('displayColor')
        reader.CreateOutput('result', Sdf.ValueTypeNames.Float3)
        shader = UsdShade.Shader.Define(stage, primpath+'/Material/Surface'); shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set((0., 0., 0.))
        shader.CreateInput('emissiveColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(reader.ConnectableAPI(), 'result')
        shader.CreateInput('useSpecularWorkflow', Sdf.ValueTypeNames.Int).Set(1)
        shader.CreateInput('specularColor', Sdf.ValueTypeNames.Color3f).Set((0., 0., 0.))
        shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(1.)
        shader.CreateOutput('surface', Sdf.ValueTypeNames.Token)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
        UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(material)
    stage.GetRootLayer().Save()


def build_completion(config_path, output_dir):
    config_path, output_dir = Path(config_path).resolve(), Path(output_dir).resolve()
    if output_dir.exists():
        raise ValueError('Use a fresh hypothesized-completion directory')
    config = json.loads(config_path.read_text())
    geometry_path = checked_artifact(config['source_geometry_evidence'])
    geometry = json.loads(geometry_path.read_text())
    objects = load_scene_object_evidence(checked_artifact(config['source_object_evidence']), geometry_path)
    names = [r['name'] for r in config['regions']]
    if not names or len(set(names)) != len(names) or not set(names) <= {'table', 'floor'}:
        raise ValueError('Only separately reviewed table/floor completion regions are supported')
    points = np.load(checked_artifact(geometry['source_artifacts']['points']), allow_pickle=False)
    rgb = np.asarray(Image.open(checked_artifact(geometry['source_artifacts']['rgb'])))
    foreground = np.asarray(Image.open(checked_artifact(geometry['source_artifacts']['foreground_mask']))) != 0
    rotation = np.asarray(geometry['camera_to_replay_rotation'], float)
    with np.load(checked_artifact(objects['partition']['mapping']), allow_pickle=False) as z:
        ids = np.r_[z['table_face_ids'], z['background_face_ids']]
        coverage = retained_pixel_coverage(z['source_pixels_xy'], z['original_faces'][ids], points.shape[:2])
    arrays = {'observed_pixel_coverage': coverage}; built = []; reports = []; claimed = np.zeros(coverage.shape, bool)
    numeric = np.isfinite(points).all(-1)&(points[..., 2] > 0)
    for region in config['regions']:
        name = region['name']; support_mask, allowed = read_reviewed_masks(region, geometry)
        if np.any(support_mask&foreground):
            raise ValueError('Visible material/plane support may not include excluded people or objects')
        support = support_mask&coverage&numeric
        yy, xx = np.where(support); pixels = np.column_stack([xx, yy])
        visible_world = points[support]@rotation.T
        if len(pixels) < 100:
            raise ValueError('Insufficient retained observed plane/color support')
        # Save every eligible support pixel for independent pointmap/RGB audit.
        if name == 'table':
            plane = objects['table']['plane']; plane_source = 'unchanged bound table plane and its existing holdout gate'
        else:
            plane, _ = fit_tabletop_plane(visible_world, pixels, camera_x_world=rotation[:, 0])
            plane_source = 'new robust plane from reviewed visible floor pixels, with spatial held-out blocks'
        if not plane['passed']:
            raise ValueError(name+' predicted plane holdout gate failed: '+json.dumps(plane['holdout']))
        camera_points, _ = plane_camera_points(geometry['intrinsics'], rotation, plane['normal_world'], plane['origin_world_m'])
        selected, distance, selection = select_supported_holes(camera_points, rotation, allowed, coverage,
            visible_world, region['maximum_extrapolation_m'],
            allow_extended_hypothesis=name == 'floor' and region.get('allow_extended_floor_hypothesis') is True)
        if np.any(claimed&selected):
            raise ValueError('Hypothesized table and floor masks overlap; review surface ownership explicitly')
        claimed |= selected
        mesh = triangulate_visible_surface(camera_points, selected, ~selected, geometry['intrinsics'], rotation,
            step=region.get('sampling_step', 2), relative_depth_edge=.05,
            maximum_edge_length_m=region.get('maximum_edge_length_m', .10))
        colors, appearance = fit_surface_colors(rgb, pixels, visible_world, mesh['vertices'], plane['local_to_world'])
        triangles_coverage = retained_pixel_coverage(mesh['source_pixels_xy'], mesh['faces'], coverage.shape)
        if np.any(triangles_coverage&coverage) or np.any(triangles_coverage&~allowed):
            raise ValueError('Inferred triangle replaces an observed pixel or exceeds reviewed footprint')
        for key, value in {'vertices_world_m': mesh['vertices'], 'faces': mesh['faces'],
            'source_pixels_xy': mesh['source_pixels_xy'], 'colors_linear_rgb': colors,
            'visible_support_pixels_xy': pixels, 'eligible_inferred_pixels': selected,
            'inferred_triangle_coverage': triangles_coverage,
            'distance_to_visible_support_m': distance.astype(np.float32)}.items():
            arrays[name+'_'+key] = value
        reports.append({'name': name, 'prim_path': '/SceneCompletion/'+name.title(),
            'hypothesized': True, 'source_observed': False, 'plane_source': plane_source, 'plane': plane,
            'visible_support_mask': region['visible_support_mask'], 'allowed_completion_mask': region['allowed_completion_mask'],
            'review_evidence': region['review_evidence'], 'selection': selection,
            'geometry': mesh['stats'], 'appearance': appearance,
            'uncertainty': ('HIGH: unverified continuous corridor floor and no-hidden-furniture assumption; visible near-floor fit residual is not an accuracy estimate of distant extrapolation.'
                if selection['extended_hypothesis_authorized'] else 'Unobserved surface continuation; source-plane residual does not measure hidden geometry accuracy.'),
            'inferred_covered_pixels': int(triangles_coverage.sum()), 'observed_overlap_pixels': 0,
            'collision_geometry_created': False, 'hidden_surface_truth_available': False})
        built.append((name, mesh, colors))
    output_dir.mkdir(parents=True)
    usd_path = output_dir/'completion.usda'; _write_completion_usd(usd_path, built)
    npz = output_dir/'completion_mapping.npz'; np.savez_compressed(npz, **arrays)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    figure, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].imshow(rgb); axes[0].set_title('Original source frame (C01 frame 0)')
    axes[1].imshow(rgb)
    legend = []
    for name, color in [('table', (1., .65, 0.)), ('floor', (0., .7, 1.))]:
        if name+'_inferred_triangle_coverage' not in arrays: continue
        overlay = np.zeros((*coverage.shape, 4)); on = arrays[name+'_inferred_triangle_coverage']
        overlay[on] = [*color, .65]; axes[1].imshow(overlay)
        legend.append(Patch(color=color, label=name.title()+' inferred plane patch'))
        if name == 'floor':
            far = on&(arrays['floor_distance_to_visible_support_m'] > .45)
            overlay[:] = 0; overlay[far] = [1., .15, .65, .7]; axes[1].imshow(overlay)
            legend.append(Patch(color=(1., .15, .65), label='Floor >0.45m from visible support: HIGH uncertainty'))
    axes[1].set_title('Hypothesized regions only: not recovered hidden pixels')
    for axis in axes: axis.axis('off')
    figure.legend(handles=legend, loc='lower center', ncol=1, frameon=False)
    figure.subplots_adjust(bottom=.17, wspace=.03)
    overlay_path = output_dir/'completion_regions.png'; figure.savefig(overlay_path, dpi=130); plt.close(figure)
    snapshot = output_dir/'completion_script_snapshot.py'; snapshot.write_bytes(Path(__file__).read_bytes())
    report = {'schema_version': 1, 'status': 'PASS_AUTHORED_SCENE_COMPLETION',
        **{k: geometry[k] for k in ('dataset', 'sample_id', 'user_id', 'semantic_action', 'source_motion_sha256',
            'source_manifest', 'source_manifest_sha256', 'source_video', 'source_video_sha256', 'source_frame',
            'intrinsics', 'camera_to_replay_rotation', 'camera_to_replay_translation', 'units')},
        'config': artifact(config_path), 'code': artifact(snapshot),
        'source_geometry_evidence': config['source_geometry_evidence'], 'source_object_evidence': config['source_object_evidence'],
        'source_assets': {'observed_scene': objects['composed_scene'], 'table': objects['table']['asset'],
            'background': objects['background']['usd'], 'partition': objects['partition']['mapping'],
            **geometry['source_artifacts']},
        'completion_usd': artifact(usd_path), 'completion_mapping': artifact(npz), 'default_prim': '/SceneCompletion',
        'region_diagnostic_figure': artifact(overlay_path),
        'regions': reports, 'observed_source_files_modified': False, 'motion_modified': False,
        'source_camera_unchanged': True, 'completion_kind': 'bounded_source_plane_and_color_hypotheses',
        'inferred_geometry_separate_from_observed': True, 'collision_geometry_created': False,
        'complete_room_reconstructed': False, 'new_objects_or_clutter_invented': False,
        'primary_metric': geometry['primary_metric'], 'physics_evaluated': False,
        'limitations': ['Completion geometry and appearance are hypotheses, not recovered hidden observations or ground truth.',
            'Only bounded reviewed original-camera hole footprints are completed; remaining regions stay unknown. The declared support-distance bound may include high-uncertainty corridor extrapolation.',
            'An extended floor region assumes uninterrupted floor and no hidden furniture/clutter; near-support plane fit residuals do not validate distant inferred geometry.',
            'The low-frequency color fit does not recover hidden floor details, wood grain, objects or source illumination.',
            'Predicted meters, camera convention and surface normals are not calibrated scale, extrinsics or gravity.',
            'No new collider, robot contact, grasp, balance or personalized task success is established.']}
    path = output_dir/'completion_evidence.json'; path.write_text(json.dumps(report, indent=2)+'\n')
    load_completion_evidence(path, geometry_path)
    return report


def load_completion_evidence(path, geometry_path):
    """Full validation; call after Kit startup when used by an Isaac renderer."""
    from pxr import Usd, UsdGeom, UsdPhysics
    path, geometry_path = Path(path).resolve(), Path(geometry_path).resolve()
    report, geometry = json.loads(path.read_text()), json.loads(geometry_path.read_text())
    if report.get('status') != 'PASS_AUTHORED_SCENE_COMPLETION' or report['source_geometry_evidence'] != artifact(geometry_path):
        raise ValueError('Completion is not bound to the exact frozen source geometry')
    for key in ('dataset', 'sample_id', 'user_id', 'semantic_action', 'source_motion_sha256', 'source_frame',
                'intrinsics', 'camera_to_replay_rotation', 'camera_to_replay_translation'):
        if report[key] != geometry[key]:
            raise ValueError('Completion source identity/camera differs: '+key)
    def verify_nested(value):
        if isinstance(value, dict):
            if 'path' in value and 'sha256' in value:
                checked_artifact(value)
            for child in value.values(): verify_nested(child)
        elif isinstance(value, list):
            for child in value: verify_nested(child)
    verify_nested(report)
    load_scene_object_evidence(checked_artifact(report['source_object_evidence']), geometry_path)
    config = json.loads(checked_artifact(report['config']).read_text())
    configured = {r['name']: r for r in config['regions']}
    stage = Usd.Stage.Open(str(checked_artifact(report['completion_usd'])))
    if not stage or str(stage.GetDefaultPrim().GetPath()) != '/SceneCompletion':
        raise ValueError('Invalid separate completion root')
    with np.load(checked_artifact(report['completion_mapping']), allow_pickle=False) as z:
        for region in report['regions']:
            name = region['name']; _, allowed = read_reviewed_masks(configured[name], geometry)
            if (region.get('source_observed') is not False or region.get('hypothesized') is not True
                    or region['prim_path'] != '/SceneCompletion/'+name.title()):
                raise ValueError('Inferred geometry cannot be relabeled as source-observed')
            mesh = UsdGeom.Mesh(stage.GetPrimAtPath(region['prim_path']))
            if not mesh or mesh.GetPrim().GetCustomDataByKey('source_observed') is not False:
                raise ValueError('USD completion mesh must retain inferred provenance')
            p = np.asarray(mesh.GetPointsAttr().Get()); f = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
            if not np.allclose(p, z[name+'_vertices_world_m'], atol=5e-7, rtol=0) or not np.array_equal(f, z[name+'_faces']):
                raise ValueError('USD inferred surface differs from bound geometry')
            covered = retained_pixel_coverage(z[name+'_source_pixels_xy'], f, allowed.shape)
            if np.any(covered&z['observed_pixel_coverage']) or np.any(covered&~allowed):
                raise ValueError('Completion overlaps observed pixels or exceeds reviewed footprint')
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI) or prim.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError('Completion layer must not silently add physical geometry')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--config', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True); a = p.parse_args()
    result = build_completion(a.config, a.output)
    print(json.dumps({'status': result['status'], 'completion_usd': result['completion_usd'],
        'regions': [{k: r[k] for k in ('name', 'selection', 'inferred_covered_pixels')} for r in result['regions']]}, indent=2))


if __name__ == '__main__': main()
