#!/usr/bin/env python3
"""Separate a reviewed visible tabletop from source-bound predicted surfaces.

The visual object contains only original visible triangles. A separately gated
thin box is an authored static support proxy, never recovered hidden furniture.
No physics or task-success claim is made. Run with USD-enabled Python (CPU).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scene_motion_tracks import sha256
from source_scene_geometry import build_source_scene, checked_artifact


PLANE_GATES = {'holdout_p95_m': .025, 'holdout_rms_m': .015,
               'minimum_training_points': 30, 'minimum_holdout_points': 20}


def artifact(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': sha256(path)}


def partition_source_faces(source_pixels_xy, faces, table_mask):
    """Partition original face IDs using every dense pixel in its bounding box.

    Mixed cells are discarded from both objects, not assigned by a vertex vote.
    This conservative rule cannot span an unsampled hole or duplicate a face.
    """
    pixels, faces, mask = np.asarray(source_pixels_xy), np.asarray(faces), np.asarray(table_mask)
    if (pixels.ndim != 2 or pixels.shape[1] != 2 or faces.ndim != 2 or faces.shape[1] != 3
            or mask.ndim != 2 or not np.issubdtype(pixels.dtype, np.integer)
            or not np.issubdtype(faces.dtype, np.integer) or not len(faces)
            or faces.min() < 0 or faces.max() >= len(pixels)):
        raise ValueError('Need original integer source pixels and triangular face indices')
    if np.any(pixels < 0) or np.any(pixels[:, 0] >= mask.shape[1]) or np.any(pixels[:, 1] >= mask.shape[0]):
        raise ValueError('Source pixel lies outside the reviewed mask')
    if not np.isin(mask, [0, 1, 255]).all():
        raise ValueError('Reviewed table mask must be binary')
    xy = pixels[faces]; lo, hi = xy.min(1), xy.max(1)
    integral = np.pad(mask != 0, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    count = (integral[hi[:, 1]+1, hi[:, 0]+1] - integral[lo[:, 1], hi[:, 0]+1]
             - integral[hi[:, 1]+1, lo[:, 0]] + integral[lo[:, 1], lo[:, 0]])
    area = np.prod(hi-lo+1, axis=1)
    return {'table_face_ids': np.flatnonzero(count == area),
            'background_face_ids': np.flatnonzero(count == 0),
            'discarded_face_ids': np.flatnonzero((count > 0) & (count < area))}


def fit_tabletop_plane(vertices, pixels, *, camera_x_world=(1., 0., 0.),
                       block_pixels=32, holdout_modulus=5, gates=None):
    """Fit on spatial training blocks; evaluate untouched held-out blocks.

    Robust IRLS uses training residuals only. Every held-out point contributes
    to the final gate. A passed fit certifies consistency of predicted geometry,
    not measured metric scale, gravity, collision contact or table completeness.
    """
    p, xy = np.asarray(vertices, float), np.asarray(pixels)
    g = dict(PLANE_GATES if gates is None else gates)
    if (p.ndim != 2 or p.shape[1] != 3 or xy.shape != (len(p), 2)
            or not np.isfinite(p).all() or not np.issubdtype(xy.dtype, np.integer)):
        raise ValueError('Need finite source-bound table vertices and integer pixels')
    if (type(block_pixels) is not int or block_pixels <= 0 or type(holdout_modulus) is not int
            or holdout_modulus < 2 or any(not np.isfinite(g[k]) or g[k] <= 0 for k in PLANE_GATES)
            or any(g[k] > PLANE_GATES[k] for k in ('holdout_p95_m', 'holdout_rms_m'))
            or any(g[k] < PLANE_GATES[k] for k in ('minimum_training_points', 'minimum_holdout_points'))):
        raise ValueError('Invalid or relaxed plane validation gates')
    hold = ((xy[:, 0]//block_pixels + 3*(xy[:, 1]//block_pixels)) % holdout_modulus) == 0
    if (~hold).sum() < g['minimum_training_points'] or hold.sum() < g['minimum_holdout_points']:
        raise ValueError('Insufficient independent training/holdout surface points')
    train = p[~hold]
    # Bound CPU fit size deterministically; unused training points remain in
    # diagnostics and all held-out points remain held out.
    fit = train[::max(1, int(np.ceil(len(train)/20000)))]
    weights = np.ones(len(fit))
    for _ in range(12):
        center = np.average(fit, axis=0, weights=weights)
        covariance = ((fit-center)*weights[:, None]).T@(fit-center)/weights.sum()
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        if eigenvalues[1] < 1e-6:
            raise ValueError('Table support points do not span a two-dimensional surface')
        normal = eigenvectors[:, 0]
        residual = np.abs((fit-center)@normal)
        # Fixed 15 mm training robust threshold; no holdout-dependent tuning.
        weights = np.minimum(1., .015/np.maximum(residual, 1e-12))
    if np.dot(normal, -center) < 0:
        normal = -normal
    u = np.asarray(camera_x_world, float)
    if u.shape != (3,) or not np.isfinite(u).all() or np.linalg.norm(u) < 1e-9:
        raise ValueError('Need finite source camera X direction')
    u = u-normal*np.dot(u, normal)
    if np.linalg.norm(u) < 1e-6:
        u = np.eye(3)[np.argmin(abs(normal))]
        u = u-normal*np.dot(u, normal)
    u /= np.linalg.norm(u); v = np.cross(normal, u)
    rotation = np.column_stack([u, v, normal])
    local = (p-center)@rotation
    lower, upper = local[:, :2].min(0), local[:, :2].max(0)
    all_residual = np.abs(local[:, 2])
    def stats(a):
        return {'count': len(a), 'rms_m': float(np.sqrt(np.mean(a*a))),
                'p95_m': float(np.percentile(a, 95)), 'maximum_m': float(a.max())}
    train_stats, hold_stats = stats(all_residual[~hold]), stats(all_residual[hold])
    passed = hold_stats['p95_m'] <= g['holdout_p95_m'] and hold_stats['rms_m'] <= g['holdout_rms_m']
    transform = np.eye(4); transform[:3, :3] = rotation; transform[:3, 3] = center
    corners = np.array([[lower[0], lower[1], 0], [upper[0], lower[1], 0],
                        [upper[0], upper[1], 0], [lower[0], upper[1], 0]])
    witnesses = []
    for c in corners:
        i = int(np.argmin(np.linalg.norm(local-c, axis=1)))
        witnesses.append({'fitted_rectangle_corner_local_m': c.tolist(),
                          'nearest_retained_source_pixel_xy': xy[i].tolist(),
                          'source_point_world_m': p[i].tolist(),
                          'corner_to_source_point_distance_m': float(np.linalg.norm(local[i]-c)),
                          'scope': 'Nearest visible witness, not an observed physical table corner.'})
    return {'status': 'PASS_PREDICTED_PLANE_HOLDOUT' if passed else 'FAIL_PREDICTED_PLANE_HOLDOUT',
            'passed': bool(passed), 'local_to_world': transform.tolist(),
            'normal_world': normal.tolist(), 'origin_world_m': center.tolist(),
            'visible_local_xy_min_m': lower.tolist(), 'visible_local_xy_max_m': upper.tolist(),
            'training': train_stats, 'holdout': hold_stats, 'gates': g,
            'training_fit_subsample_count': len(fit), 'robust_training_threshold_m': .015,
            'training_irls_iterations': 12, 'holdout_block_pixels': block_pixels,
            'holdout_rule': f'(x//block_pixels + 3*(y//block_pixels)) % {holdout_modulus} == 0',
            'normal_sign_rule': 'Faces source camera origin; not measured upward or gravity.',
            'rectangular_corner_evidence': witnesses}, hold


def validate_table_mask(config, geometry_config):
    mask_path = checked_artifact(config['table_mask'])
    info = config['table_mask']
    if (info.get('reviewed') is not True or info.get('white_is_table') is not True
            or not isinstance(info.get('review_note'), str) or not info['review_note'].strip()
            or info.get('source_rgb_sha256') != geometry_config['rgb']['sha256']):
        raise ValueError('Require a reviewed visible-table mask bound to exact source RGB')
    evidence_path = checked_artifact(config['table_mask_evidence'])
    evidence = json.loads(evidence_path.read_text())
    # The reviewed mask descriptor is the explicit binding contract; the
    # evidence file may carry model-specific fields without redefining it.
    if evidence.get('source_rgb_sha256') != geometry_config['rgb']['sha256']:
        raise ValueError('Table mask evidence belongs to another source RGB')
    frame_keys = [key for key in ('local_frame_zero_based', 'local_frame_index') if key in evidence]
    if not frame_keys or any(evidence[key] != geometry_config['local_frame_zero_based'] for key in frame_keys):
        raise ValueError('Table mask evidence belongs to another source frame')
    outputs = [evidence[key] for key in ('table_mask', 'mask') if key in evidence]
    if 'table_mask' in evidence.get('outputs', {}):
        outputs.append(evidence['outputs']['table_mask'])
    if not outputs or any(not isinstance(record, dict) or record.get('sha256') != info['sha256']
            or Path(record.get('path', '')).resolve() != mask_path for record in outputs):
        raise ValueError('Table mask evidence is not bound to the reviewed mask output')
    mask = np.asarray(Image.open(mask_path))
    if mask.ndim != 2 or not np.isin(mask, [0, 255]).all() or not mask.any():
        raise ValueError('Require a nonempty binary visible-table mask')
    return mask, evidence_path


def _texture_material(stage, root_path, texture_path):
    from pxr import Sdf, UsdShade
    mat = UsdShade.Material.Define(stage, root_path+'/Material')
    uv = UsdShade.Shader.Define(stage, root_path+'/Material/UV')
    uv.CreateIdAttr('UsdPrimvarReader_float2')
    uv.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
    uv.CreateOutput('result', Sdf.ValueTypeNames.Float2)
    tex = UsdShade.Shader.Define(stage, root_path+'/Material/Texture')
    tex.CreateIdAttr('UsdUVTexture')
    tex.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(texture_path)))
    tex.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB')
    tex.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(), 'result')
    tex.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)
    shader = UsdShade.Shader.Define(stage, root_path+'/Material/Surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set((0., 0., 0.))
    shader.CreateInput('emissiveColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), 'rgb')
    shader.CreateInput('useSpecularWorkflow', Sdf.ValueTypeNames.Int).Set(1)
    shader.CreateInput('specularColor', Sdf.ValueTypeNames.Color3f).Set((0., 0., 0.))
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(1.)
    shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.)
    shader.CreateOutput('surface', Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    return mat


def write_object_asset(path, root_name, vertices_world, faces, uv, texture_path,
                       local_to_world, *, collider=None):
    """Keep original visual vertices; any box is separately invisible/collidable."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
    transform = np.asarray(local_to_world, float)
    local = (np.asarray(vertices_world)-transform[:3, 3])@transform[:3, :3]
    used = np.unique(faces); remap = np.full(len(local), -1, int); remap[used] = np.arange(len(used))
    stage = Usd.Stage.CreateNew(str(path)); UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    root = UsdGeom.Xform.Define(stage, '/'+root_name); stage.SetDefaultPrim(root.GetPrim())
    root.AddTransformOp().Set(Gf.Matrix4d(transform.T.tolist()))
    root.GetPrim().SetCustomDataByKey('semantic_label', 'tabletop_visible_surface' if root_name == 'Table' else 'remaining_source_background')
    root.GetPrim().SetCustomDataByKey('source_geometry_kind', 'monocular_predicted_visible_surface')
    root.GetPrim().SetCustomDataByKey('complete_furniture', False)
    mesh = UsdGeom.Mesh.Define(stage, '/'+root_name+'/ObservedSurface')
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(local[used].astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(remap[faces].astype(np.int32).reshape(-1)))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none); mesh.CreateDoubleSidedAttr(True)
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(Vt.Vec2fArray.FromNumpy(np.asarray(uv)[used].astype(np.float32)))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(_texture_material(stage, '/'+root_name, texture_path))
    if collider is not None:
        box = UsdGeom.Cube.Define(stage, '/'+root_name+'/EstimatedSupportCollider')
        box.CreateSizeAttr(1.)
        box.AddTranslateOp().Set(Gf.Vec3d(*collider['center_local_m']))
        box.AddScaleOp().Set(Gf.Vec3d(*collider['size_local_m']))
        box.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        box.CreateDisplayColorAttr([(0.9, .35, .05)])
        UsdPhysics.CollisionAPI.Apply(box.GetPrim()).CreateCollisionEnabledAttr(True)
        box.GetPrim().SetCustomDataByKey('geometry_status', 'authored_thin_box_from_predicted_visible_plane')
        box.GetPrim().SetCustomDataByKey('hidden_geometry_assumed', True)
        # No RigidBodyAPI: the support is static, not a teleported dynamic body.
    stage.GetRootLayer().Save()


def build_source_objects(config_path, output_dir):
    from pxr import Usd, UsdGeom
    config_path, output_dir = Path(config_path).resolve(), Path(output_dir).resolve()
    config = json.loads(config_path.read_text())
    source_config_path = checked_artifact(config['geometry_config'])
    source_config = json.loads(source_config_path.read_text())
    mask, mask_evidence = validate_table_mask(config, source_config)
    collider_config = config['collider']
    if set(collider_config)-{'authored_thickness_m', 'holdout_p95_limit_m', 'holdout_rms_limit_m'}:
        raise ValueError('Unsupported collider setting; no ignored geometry/gate parameters')
    thickness = float(collider_config['authored_thickness_m'])
    gates = {**PLANE_GATES,
             'holdout_p95_m': collider_config.get('holdout_p95_limit_m', PLANE_GATES['holdout_p95_m']),
             'holdout_rms_m': collider_config.get('holdout_rms_limit_m', PLANE_GATES['holdout_rms_m'])}
    if not np.isfinite(thickness) or not 0 < thickness <= .10:
        raise ValueError('Require explicit authored hidden thickness in (0, 0.10] predicted meters')
    if output_dir.exists():
        raise ValueError('Use a fresh object extraction directory')
    # Reuse the existing full source-video / frame / points / calibration / mask
    # binding chain without weakening it or changing old exporter behavior.
    base = build_source_scene(source_config_path, output_dir/'source_validation')
    stage = Usd.Stage.Open(base['usd']); surface = UsdGeom.Mesh(stage.GetPrimAtPath('/SourceScene/VisibleSurface'))
    vertices = np.asarray(surface.GetPointsAttr().Get(), float)
    faces = np.asarray(surface.GetFaceVertexIndicesAttr().Get(), int).reshape(-1, 3)
    uv = np.asarray(UsdGeom.PrimvarsAPI(surface).GetPrimvar('st').Get(), float)
    with np.load(output_dir/'source_validation/source_pixel_mapping.npz', allow_pickle=False) as mapping:
        pixels = mapping['source_pixels_xy'].copy()
        if not np.array_equal(mapping['faces'], faces):
            raise ValueError('Validated USD topology differs from its source pixel mapping')
    if mask.shape != tuple(base['geometry']['source_shape_hw']):
        raise ValueError('Table mask dimensions differ from validated original source pixels')
    partition = partition_source_faces(pixels, faces, mask)
    if not len(partition['table_face_ids']) or not len(partition['background_face_ids']):
        raise ValueError('Both table and background must retain visible source faces')
    table_vertices = np.unique(faces[partition['table_face_ids']])
    plane, holdout = fit_tabletop_plane(vertices[table_vertices], pixels[table_vertices],
        camera_x_world=np.asarray(base['camera_to_replay_rotation'])[:, 0], gates=gates)
    transform = np.asarray(plane['local_to_world'])
    collider = None
    if plane['passed']:
        lower, upper = np.asarray(plane['visible_local_xy_min_m']), np.asarray(plane['visible_local_xy_max_m'])
        collider = {'center_local_m': [*((lower+upper)/2), -thickness/2],
                    'size_local_m': [*(upper-lower), thickness]}
    texture = checked_artifact(base['source_artifacts']['rgb'])
    table_usd, background_usd = output_dir/'table.usda', output_dir/'background.usda'
    write_object_asset(table_usd, 'Table', vertices, faces[partition['table_face_ids']], uv, texture, transform, collider=collider)
    write_object_asset(background_usd, 'Background', vertices, faces[partition['background_face_ids']], uv, texture, np.eye(4))
    composite = Usd.Stage.CreateNew(str(output_dir/'source_scene.usda'))
    UsdGeom.SetStageMetersPerUnit(composite, 1.); UsdGeom.SetStageUpAxis(composite, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(composite, '/SourceScene'); composite.SetDefaultPrim(root.GetPrim())
    root.GetPrim().SetCustomDataByKey('environment_kind', 'source_visible_predicted_surface')
    for name, path in [('Table', table_usd), ('Background', background_usd)]:
        composite.DefinePrim('/SourceScene/'+name, 'Xform').GetReferences().AddReference(path.name)
    composite.GetRootLayer().Save()
    partition_path = output_dir/'source_partition.npz'
    np.savez_compressed(partition_path, original_vertices_world_m=vertices, original_faces=faces,
        source_pixels_xy=pixels, original_uv=uv, table_vertex_ids=table_vertices,
        table_plane_holdout=holdout, **partition)
    code_snapshot = output_dir/'object_extraction_script_snapshot.py'
    code_snapshot.write_bytes(Path(__file__).read_bytes())
    object_report = {'schema_version': 1, 'status': 'PASS_VISIBLE_OBJECT_EXTRACTION', 'code': artifact(code_snapshot),
        **{k: base[k] for k in ('dataset', 'sample_id', 'user_id', 'semantic_action', 'source_motion_sha256',
           'source_manifest', 'source_manifest_sha256', 'source_video', 'source_video_sha256', 'source_frame',
           'intrinsics', 'intrinsics_kind', 'camera_to_replay_rotation', 'camera_to_replay_translation', 'units')},
        'config': artifact(config_path), 'source_geometry_evidence': artifact(output_dir/'source_validation/geometry_evidence.json'),
        'source_artifacts': base['source_artifacts'], 'reviewed_table_mask': config['table_mask'],
        'table_mask_evidence': artifact(mask_evidence), 'composed_scene': artifact(output_dir/'source_scene.usda'),
        'objects': [{'object_id': 'source_tabletop_0', 'semantic_label': 'tabletop_visible_surface',
            'semantic_label_kind': 'reviewed model-assisted segmentation, not released dataset annotation',
            'usd': artifact(table_usd), 'asset_default_prim': '/Table', 'scene_prim_path': '/SourceScene/Table',
            'scene_observed_mesh_path': '/SourceScene/Table/ObservedSurface',
            'local_to_world': plane['local_to_world'], 'observed_triangles': len(partition['table_face_ids']),
            'complete_table_reconstructed': False, 'legs_created': False, 'visual_hidden_surfaces_created': False,
            'plane': plane, 'collider': {'status': 'AUTHORED_STATIC_PROXY_ENABLED' if collider else 'NOT_CREATED_FAILED_PLANE_HOLDOUT',
                'scene_prim_path': '/SourceScene/Table/EstimatedSupportCollider' if collider else None,
                'parameters': collider, 'static': True, 'default_visible': False,
                'geometry_kind': 'authored thin cuboid, not recovered hidden table',
                'authored_hidden_thickness_m': thickness, 'xy_extent_margin_m': 0.,
                'unobserved_coverage': 'Rectangular envelope fills occluded/interior and corner regions without source surface evidence; collision support there is an authored assumption.',
                'gravity_calibrated': False, 'optional_diagnostic_gravity_direction_world': (-np.asarray(plane['normal_world'])).tolist(),
                'optional_gravity_scope': 'Authored normal-to-table support test only; not recovered source gravity.'}}],
        'background': {'usd': artifact(background_usd), 'scene_prim_path': '/SourceScene/Background',
                       'scene_observed_mesh_path': '/SourceScene/Background/ObservedSurface',
                       'observed_triangles': len(partition['background_face_ids']), 'local_to_world': np.eye(4).tolist()},
        'partition': {'mapping': artifact(partition_path), 'original_face_count': len(faces),
            **{k: len(v) for k, v in partition.items()}, 'duplicate_face_count': 0,
            'method': 'Every dense pixel in face bounding rectangle belongs exclusively to table or background; mixed boundary faces are discarded.'},
        'physical_interaction_evaluated': False, 'primary_metric': base['primary_metric'],
        'limitations': base['limitations']+[
            'Separate object semantics do not establish a complete or accurately calibrated piece of furniture.',
            'Visual geometry retains original predicted points and source texture; a passed plane fit does not flatten or replace it.',
            'Hidden support-box thickness and rectangular closure are authored assumptions and never shown as observed texture.',
            'No table legs, room completion, contact, stable grasp or task-success claim is generated.']}
    object_report['table'] = {'prim_path': '/SourceScene/Table',
        'observed_surface_prim_path': '/SourceScene/Table/ObservedSurface',
        'collision_prim_path': '/SourceScene/Table/EstimatedSupportCollider' if collider else None,
        'proxy_status': object_report['objects'][0]['collider']['status'],
        'plane': plane, 'local_to_world': plane['local_to_world'],
        'asset': artifact(table_usd), 'collider': object_report['objects'][0]['collider']}
    object_path = output_dir/'object_evidence.json'; object_path.write_text(json.dumps(object_report, indent=2)+'\n')
    report = dict(base)
    report.update(usd=str(output_dir/'source_scene.usda'), usd_sha256=sha256(output_dir/'source_scene.usda'),
        config=str(config_path), config_sha256=sha256(config_path),
        scene_object_evidence=artifact(object_path), scene_object_assets={'table': artifact(table_usd), 'background': artifact(background_usd)},
        pixel_mapping_sha256=None, source_partition=artifact(partition_path), colliders_authored=collider is not None,
        hidden_visual_geometry_filled=False, authored_hidden_collision_geometry=collider is not None,
        object_partition_status='PASS_EXCLUSIVE_SOURCE_FACE_PARTITION')
    report['geometry'] = {**base['geometry'], 'triangles_before_object_boundary_exclusion': len(faces),
        'triangles': len(faces)-len(partition['discarded_face_ids']),
        'triangles_discarded_at_semantic_boundary': len(partition['discarded_face_ids'])}
    report['source_artifacts'] = {**base['source_artifacts'], 'table_mask': config['table_mask'],
        'table_mask_evidence': artifact(mask_evidence), 'object_extraction_config': artifact(config_path)}
    report['limitations'] = object_report['limitations']
    (output_dir/'geometry_evidence.json').write_text(json.dumps(report, indent=2)+'\n')
    return report, object_report


def load_scene_object_evidence(evidence_path, geometry_path):
    """Validate the exact optional object report supplied to a source renderer."""
    from pxr import Usd, UsdGeom, UsdPhysics
    evidence_path, geometry_path = Path(evidence_path).resolve(), Path(geometry_path).resolve()
    geometry, report = json.loads(geometry_path.read_text()), json.loads(evidence_path.read_text())
    if geometry.get('scene_object_evidence') != artifact(evidence_path):
        raise ValueError('Source geometry is not bound to the supplied scene-object evidence')
    if (geometry.get('status') != 'PASS_SOURCE_VISIBLE_GEOMETRY_EXPORT'
            or report.get('status') != 'PASS_VISIBLE_OBJECT_EXTRACTION'):
        raise ValueError('Source/object visible geometry export has not passed')
    for key in ('dataset', 'sample_id', 'user_id', 'semantic_action', 'source_motion_sha256',
                'source_manifest_sha256', 'source_video_sha256', 'source_frame',
                'intrinsics', 'camera_to_replay_rotation', 'camera_to_replay_translation'):
        if geometry.get(key) != report.get(key):
            raise ValueError('Object and scene source binding differs: '+key)
    def verify_nested(value):
        if isinstance(value, dict):
            if 'path' in value and 'sha256' in value:
                checked_artifact(value)
            for child in value.values():
                verify_nested(child)
        elif isinstance(value, list):
            for child in value:
                verify_nested(child)
    verify_nested(report); verify_nested(geometry)
    for key in ('source_manifest', 'source_video'):
        if sha256(report[key]) != report[key+'_sha256']:
            raise ValueError('Object source file changed: '+key)
    if report['composed_scene'] != {'path': str(Path(geometry['usd']).resolve()), 'sha256': geometry['usd_sha256']}:
        raise ValueError('Object scene USD differs from geometry export')
    source_config = json.loads(checked_artifact(json.loads(checked_artifact(report['config']).read_text())['geometry_config']).read_text())
    config = json.loads(checked_artifact(report['config']).read_text())
    mask, _ = validate_table_mask(config, source_config)
    with np.load(checked_artifact(report['partition']['mapping']), allow_pickle=False) as z:
        actual = partition_source_faces(z['source_pixels_xy'], z['original_faces'], mask)
        for key, values in actual.items():
            if not np.array_equal(values, z[key]) or report['partition'][key] != len(values):
                raise ValueError('Object source-face partition disagrees with reviewed mask')
    stage = Usd.Stage.Open(str(checked_artifact(report['composed_scene'])))
    if not stage or str(stage.GetDefaultPrim().GetPath()) != '/SourceScene':
        raise ValueError('Invalid composed scene root')
    table = report['table']
    if (table['prim_path'] != '/SourceScene/Table'
            or table['observed_surface_prim_path'] != '/SourceScene/Table/ObservedSurface'
            or not UsdGeom.Mesh(stage.GetPrimAtPath(table['observed_surface_prim_path']))):
        raise ValueError('Object report does not identify the composed observed table mesh')
    obj = report['objects'][0]
    if table['plane'] != obj['plane'] or table['collider'] != obj['collider'] or table['local_to_world'] != obj['local_to_world']:
        raise ValueError('Table alias disagrees with object transform/plane/collider')
    transform = np.asarray(UsdGeom.Xformable(stage.GetPrimAtPath(table['prim_path'])).ComputeLocalToWorldTransform(0)).T
    if not np.allclose(transform, table['local_to_world'], atol=1e-10, rtol=0):
        raise ValueError('Composed table transform differs from bound estimated plane')
    if table['collision_prim_path'] is not None:
        prim = stage.GetPrimAtPath(table['collision_prim_path'])
        if (table['collision_prim_path'] != '/SourceScene/Table/EstimatedSupportCollider'
                or not table['plane']['passed'] or not prim or prim.HasAPI(UsdPhysics.RigidBodyAPI)
                or not prim.HasAPI(UsdPhysics.CollisionAPI)
                or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not True
                or UsdGeom.Imageable(prim).GetVisibilityAttr().Get() != UsdGeom.Tokens.invisible):
            raise ValueError('Estimated collider is not an explicitly invisible static gated proxy')
    elif stage.GetPrimAtPath('/SourceScene/Table/EstimatedSupportCollider'):
        raise ValueError('Unreported source table collider')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); geometry, objects = build_source_objects(args.config, args.output)
    print(json.dumps({'status': objects['status'], 'usd': geometry['usd'],
        'partition': objects['partition'], 'plane': objects['objects'][0]['plane'],
        'collider_status': objects['objects'][0]['collider']['status']}, indent=2))


if __name__ == '__main__':
    main()
