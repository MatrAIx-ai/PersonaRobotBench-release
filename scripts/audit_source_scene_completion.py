#!/usr/bin/env python3
"""Independent audit of an explicitly inferred, nonphysical completion layer.

Original observed surfaces, frames, identity and physical limitations remain
separate. This checker does not render, simulate, publish, or modify sources.
"""
from __future__ import annotations
import hashlib
import json
import argparse
from pathlib import Path
import numpy as np


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def artifact(path):return {'path':str(Path(path).resolve()),'sha256':sha(path)}
def checked(ref):
    path=Path(ref['path']).resolve(strict=True)
    if not path.is_file() or sha(path)!=ref['sha256']:raise ValueError('Artifact hash mismatch: '+str(path))
    return path


def rasterized_coverage(source_pixels_xy,faces,shape):
    from PIL import Image,ImageDraw
    points=np.asarray(source_pixels_xy);faces=np.asarray(faces)
    if (points.ndim!=2 or points.shape[1]!=2 or not np.array_equal(points,points.astype(np.int64))
            or faces.ndim!=2 or faces.shape[1]!=3 or not np.array_equal(faces,faces.astype(np.int64))
            or len(faces)==0 or faces.min()<0 or faces.max()>=len(points)):
        raise ValueError('Require finite original pixel-index vertices and nonempty triangular topology')
    height,width=shape
    if np.any(points<0) or np.any(points[:,0]>=width) or np.any(points[:,1]>=height):
        raise ValueError('Triangle pixel is outside the bound source frame')
    image=Image.new('1',(width,height));draw=ImageDraw.Draw(image)
    for face in points[faces.astype(int)]:draw.polygon([tuple(int(x) for x in p) for p in face],fill=1)
    return np.asarray(image,bool)


def validate_inferred_region(vertices_world,source_pixels_xy,faces,intrinsics,rotation,translation,
                             allowed_holes,observed_coverage,plane_origin,plane_normal):
    world=np.asarray(vertices_world,float);pixels=np.asarray(source_pixels_xy);r=np.asarray(rotation,float);t=np.asarray(translation,float)
    if world.shape!=(len(pixels),3) or not np.isfinite(world).all():raise ValueError('Invalid inferred vertices')
    if r.shape!=(3,3) or t.shape!=(3,) or not np.allclose(r.T@r,np.eye(3),atol=1e-7) or not np.isclose(np.linalg.det(r),1.):
        raise ValueError('Invalid source camera rigid transform')
    camera=(world-t)@r
    if np.any(camera[:,2]<=0):raise ValueError('Inferred patch lies behind source camera')
    k=intrinsics
    uv=np.c_[camera[:,0]/camera[:,2]*k['fx']+k['cx'],camera[:,1]/camera[:,2]*k['fy']+k['cy']]
    projection=float(np.linalg.norm(uv-(pixels+.5),axis=1).max())
    if projection>.05:raise ValueError('Inferred vertices do not bind to declared source pixel centers')
    allowed=np.asarray(allowed_holes,bool);observed=np.asarray(observed_coverage,bool)
    if allowed.shape!=observed.shape or allowed.ndim!=2:raise ValueError('Coverage masks disagree')
    coverage=rasterized_coverage(pixels,faces,allowed.shape)
    if np.any(coverage&~allowed):raise ValueError('Completion crosses its reviewed allowed hole footprint')
    if np.any(coverage&observed):raise ValueError('Completion overwrites/duplicates observed source coverage')
    normal=np.asarray(plane_normal,float);origin=np.asarray(plane_origin,float)
    if normal.shape!=(3,) or origin.shape!=(3,) or not np.isclose(np.linalg.norm(normal),1.,atol=1e-6):raise ValueError('Invalid support plane')
    error=float(np.abs((world-origin)@normal).max())
    if error>2e-6:raise ValueError('Inferred patch violates declared source-derived plane')
    return {'vertices':len(world),'triangles':len(faces),'rasterized_pixels':int(coverage.sum()),
        'observed_pixel_overlap':0,'outside_allowed_holes':0,'maximum_projection_error_px':projection,
        'maximum_plane_deviation_m':error},coverage


def validate_sampling_margin(name, allowed, original, table_footprint, observed, maximum_pixels):
    from scipy.ndimage import distance_transform_edt
    allowed,original,hull,observed=map(lambda x:np.asarray(x,bool),(allowed,original,table_footprint,observed))
    if any(x.shape!=allowed.shape for x in (original,hull,observed)) or not 0<maximum_pixels<=4:
        raise ValueError('Invalid bounded sampling margin')
    distance=distance_transform_edt(~original)
    added=allowed&~original
    if np.any(allowed&observed) or np.any(distance[allowed]>maximum_pixels):raise ValueError('Margin covers observed pixels or exceeds bound')
    if name=='table' and np.any(allowed&~hull):raise ValueError('Table margin crosses its declared footprint')
    if name=='floor' and np.any(allowed&hull):raise ValueError('Floor margin crosses table ownership')
    return {'added_margin_pixels':int(added.sum()),'maximum_added_margin_px':float(distance[added].max()) if added.any() else 0.}


def audit(evidence_path, output):
    """Check data independently of the completion writer/loader; CPU USD only."""
    from PIL import Image
    from scipy.spatial import cKDTree
    from pxr import Usd, UsdGeom, UsdPhysics
    evidence_path=Path(evidence_path).resolve();output=Path(output).resolve()
    if output.exists():raise ValueError('Use a new audit output directory')
    report=json.loads(evidence_path.read_text())
    refs=[]
    def verify_tree(value):
        if isinstance(value,dict):
            if 'path' in value and 'sha256' in value:
                refs.append(artifact(checked(value)))
            for child in value.values():verify_tree(child)
        elif isinstance(value,list):
            for child in value:verify_tree(child)
    verify_tree(report)
    geometry=json.loads(checked(report['source_geometry_evidence']).read_text())
    objects=json.loads(checked(report['source_object_evidence']).read_text())
    config=json.loads(checked(report['config']).read_text())
    for key in ('dataset','sample_id','user_id','semantic_action','source_motion_sha256',
                'source_manifest','source_manifest_sha256','source_video','source_video_sha256',
                'source_frame','intrinsics','camera_to_replay_rotation','camera_to_replay_translation'):
        if report[key]!=geometry[key] or report[key]!=objects[key]:raise ValueError('Changed source identity/camera: '+key)
    for field in ('source_video','source_manifest'):
        checked({'path':report[field],'sha256':report[field+'_sha256']})
    if (report['status']!='PASS_AUTHORED_SCENE_COMPLETION' or report['physics_evaluated'] is not False
            or report['primary_metric']['status']!='NOT_EVALUATED'
            or report['observed_source_files_modified'] or report['motion_modified']
            or report['collision_geometry_created'] or report['complete_room_reconstructed']):
        raise ValueError('Completion cannot establish observed reconstruction or task/physics success')
    shape=(report['intrinsics']['height'],report['intrinsics']['width'])
    rotation=np.asarray(report['camera_to_replay_rotation']);translation=np.asarray(report['camera_to_replay_translation'])
    points=np.load(checked(report['source_assets']['points']),allow_pickle=False)
    rgb=np.asarray(Image.open(checked(report['source_assets']['rgb'])))[:,:,:3]
    foreground=np.asarray(Image.open(checked(report['source_assets']['foreground_mask'])))!=0
    partition=np.load(checked(report['source_assets']['partition']),allow_pickle=False)
    face_ids=np.r_[partition['table_face_ids'],partition['background_face_ids']]
    if len(set(face_ids.tolist()))!=len(face_ids):raise ValueError('Observed table/background duplication')
    observed=rasterized_coverage(partition['source_pixels_xy'],partition['original_faces'][face_ids],shape)
    z=np.load(checked(report['completion_mapping']),allow_pickle=False)
    if not np.array_equal(observed,z['observed_pixel_coverage']):raise ValueError('Declared observed coverage differs from actual triangles')
    stage=Usd.Stage.Open(str(checked(report['completion_usd'])))
    if not stage or str(stage.GetDefaultPrim().GetPath())!='/SceneCompletion':raise ValueError('Wrong independent completion root')
    if UsdGeom.GetStageMetersPerUnit(stage)!=1. or UsdGeom.GetStageUpAxis(stage)!='Z':raise ValueError('Completion stage convention differs')
    if stage.GetRootLayer().subLayerPaths or any(layer not in (stage.GetRootLayer(),stage.GetSessionLayer()) for layer in stage.GetUsedLayers()):raise ValueError('Unexpected completion asset dependencies')
    if stage.GetDefaultPrim().GetCustomDataByKey('provenance_kind')!='authored_hypothesized_completion_not_source_ground_truth':raise ValueError('Missing inferred provenance')
    expected_meshes={r['prim_path'] for r in report['regions']}
    meshes=set();xcache=UsdGeom.XformCache()
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI) or prim.HasAPI(UsdPhysics.RigidBodyAPI):raise ValueError('Completion introduces physics')
        if prim.HasAuthoredReferences() or prim.HasAuthoredPayloads() or prim.IsA(UsdGeom.Camera):raise ValueError('Completion introduces external objects/cameras')
        if prim.IsA(UsdGeom.Mesh):meshes.add(str(prim.GetPath()))
        for attr in prim.GetAttributes():
            if attr.GetNumTimeSamples():raise ValueError('Static completion contains motion')
    if meshes!=expected_meshes:raise ValueError('Unexpected mesh in inferred layer')
    claimed=np.zeros(shape,bool);region_stats=[]
    configured={r['name']:r for r in config['regions']}
    for region in report['regions']:
        name=region['name'];prefix=name+'_';cfg=configured[name]
        review=json.loads(checked(region['review_evidence']).read_text())
        verify_tree(review)
        if (review.get('reviewed') is not True or not review.get('review_note')
                or review['source_rgb_sha256']!=report['source_assets']['rgb']['sha256']
                or review['local_frame_zero_based']!=report['source_frame']['local_frame_zero_based']):raise ValueError('Masks lack exact-source review')
        for field in ('visible_support_mask','allowed_completion_mask'):
            if region[field]!=review['regions'][name][field] or region[field]!=cfg[field]:raise ValueError('Reviewed mask binding differs')
        support=np.asarray(Image.open(checked(region['visible_support_mask'])));allowed=np.asarray(Image.open(checked(region['allowed_completion_mask'])))
        if any(m.shape!=shape or not np.isin(m,[0,255]).all() for m in (support,allowed)):raise ValueError('Invalid binary mask')
        support=support!=0;allowed=allowed!=0
        margin_stats=None
        if 'derivation' in review:
            original=np.asarray(Image.open(checked(review['regions'][name]['original_allowed_completion_mask'])))!=0
            hull=np.asarray(Image.open(checked(review['table_footprint'])))!=0
            margin_stats=validate_sampling_margin(name,allowed,original,hull,observed,review['derivation']['euclidean_margin_pixels'])
            if margin_stats['added_margin_pixels']!=review['derivation'][name+'_added_margin_pixels']:raise ValueError('Declared margin pixel count differs')
        if np.any(support&foreground):raise ValueError('Appearance/depth support includes excluded actor/object')
        numeric=np.isfinite(points).all(-1)&(points[...,2]>0)
        sy,sx=np.where(support&observed&numeric);support_pixels=np.c_[sx,sy]
        if not np.array_equal(support_pixels,z[prefix+'visible_support_pixels_xy']):raise ValueError('Support pixels differ from retained source observation')
        support_world=points[sy,sx]@rotation.T+translation
        world=z[prefix+'vertices_world_m'];pixels=z[prefix+'source_pixels_xy'];faces=z[prefix+'faces'];plane=region['plane']
        if name=='table' and plane!=objects['table']['plane']:raise ValueError('Existing table plane changed')
        stats,coverage=validate_inferred_region(world,pixels,faces,report['intrinsics'],rotation,translation,allowed,observed,plane['origin_world_m'],plane['normal_world'])
        if np.any(coverage&claimed):raise ValueError('Inferred table/floor duplicate coverage')
        claimed|=coverage
        if not np.array_equal(coverage,z[prefix+'inferred_triangle_coverage']) or int(coverage.sum())!=region['inferred_covered_pixels']:raise ValueError('Reported inferred coverage differs')
        distance=cKDTree(support_world).query(world)[0]
        if distance.max()>cfg['maximum_extrapolation_m']+1e-6:raise ValueError('Inferred vertices exceed explicit extrapolation bound')
        if not np.allclose(distance,z[prefix+'distance_to_visible_support_m'][pixels[:,1],pixels[:,0]],atol=3e-7,rtol=1e-7):raise ValueError('Recorded extrapolation distances differ')
        if cfg['maximum_extrapolation_m']>1. and (name!='floor' or not cfg.get('allow_extended_floor_hypothesis') or 'HIGH' not in region['uncertainty']):raise ValueError('Distant extrapolation lacks explicit uncertainty declaration')
        hold=((sx//plane['holdout_block_pixels']+3*(sy//plane['holdout_block_pixels']))%5)==0
        # Table fit uses sparse retained mesh vertices; its original holdout is
        # already bound unchanged. Floor was fit from this dense visible mask.
        if name=='floor':
            residual=np.abs((support_world-np.asarray(plane['origin_world_m']))@np.asarray(plane['normal_world']))[hold]
            if len(residual)!=plane['holdout']['count'] or not np.isclose(np.sqrt(np.mean(residual**2)),plane['holdout']['rms_m'],atol=1e-10) or not np.isclose(np.percentile(residual,95),plane['holdout']['p95_m'],atol=1e-10):raise ValueError('Floor heldout residuals do not bind to source pointmap')
        appearance=region['appearance'];transform=np.asarray(plane['local_to_world'])
        uv=(world-transform[:3,3])@transform[:3,:2]
        x=np.c_[np.ones(len(world)),(uv-appearance['uv_center_m'])/appearance['uv_scale_m']]
        source_colors=rgb[sy,sx]/255.
        bounds=np.percentile(source_colors,[5,95],axis=0)
        if not np.allclose(bounds,[appearance['clamp_srgb_min'],appearance['clamp_srgb_max']],atol=1e-12):raise ValueError('Appearance uses non-source color range')
        srgb=np.clip(x@np.asarray(appearance['coefficient_srgb']),*bounds)
        linear=np.where(srgb<=.04045,srgb/12.92,((srgb+.055)/1.055)**2.4)
        if not np.allclose(linear,z[prefix+'colors_linear_rgb'],atol=1e-12):raise ValueError('Appearance differs from declared source-color hypothesis')
        mesh=UsdGeom.Mesh(stage.GetPrimAtPath(region['prim_path']));prim=mesh.GetPrim()
        if prim.GetCustomDataByKey('source_observed') is not False or region['source_observed'] or not region['hypothesized']:raise ValueError('Inferred surface mislabeled observed')
        if not np.allclose(np.asarray(xcache.GetLocalToWorldTransform(prim)),np.eye(4),atol=1e-12):raise ValueError('Completion mesh world transform changed')
        if not np.allclose(np.asarray(mesh.GetPointsAttr().Get()),world,atol=5e-7,rtol=0):raise ValueError('USD inferred vertices differ')
        if not np.array_equal(np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1,3),faces) or not np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get())==3):raise ValueError('USD topology differs')
        color=UsdGeom.PrimvarsAPI(prim).GetPrimvar('displayColor')
        if str(color.GetInterpolation())!='vertex' or not np.allclose(np.asarray(color.Get()),linear,atol=5e-8,rtol=0):raise ValueError('USD inferred colors differ')
        stats.update(name=name,visible_support_pixels=len(support_pixels),maximum_vertex_support_distance_m=float(distance.max()),
            allowed_extrapolation_m=cfg['maximum_extrapolation_m'],high_uncertainty_inferred_pixels=int((coverage&(z[prefix+'distance_to_visible_support_m']>.45)).sum()),
            camera_depth_min_m=float(((world-translation)@rotation)[:,2].min()),camera_depth_max_m=float(((world-translation)@rotation)[:,2].max()),
            source_plane_holdout=plane['holdout'],hidden_accuracy_measured=False,source_colors_exclude_foreground=True)
        if margin_stats is not None:stats['sampling_margin_audit']=margin_stats
        region_stats.append(stats)
    # Recheck the frozen source hashes after the entire CPU audit.
    for ref in refs:checked(ref)
    result={'schema_version':1,'status':'PASS_INDEPENDENT_INFERRED_LAYER_BINDING_AND_ISOLATION',
        'overall_scene_status':'PARTIAL','completion_evidence':artifact(evidence_path),
        'dataset':report['dataset'],'sample_id':report['sample_id'],'user_id':report['user_id'],
        'source_identity_camera_and_motion_binding_unchanged':True,'observed_source_hashes_unchanged':True,
        'original_observed_covered_pixels':int(observed.sum()),'added_inferred_pixels':int(claimed.sum()),
        'foreground_mask_pixels':int(foreground.sum()),'foreground_pixels_still_unfilled':int((foreground&~claimed&~observed).sum()),
        'regions':region_stats,'new_colliders_or_physics':False,'new_actor_camera_or_animation':False,
        'table_plane_angle_to_replay_z_deg':float(np.degrees(np.arccos(objects['table']['plane']['normal_world'][2]))),
        'gravity_calibrated':False,'primary_metric':report['primary_metric'],'physics_evaluated':False,
        'limitations':['This audit verifies data binding and separation, not the truth of hidden surfaces.',
            'Floor continuation assumes no hidden furniture and can extrapolate far beyond visible support.',
            'Near-source depth fit errors do not estimate hidden geometry accuracy.',
            'Appearance is source-supported low-frequency color, not recovered hidden texture.',
            'No Isaac runtime, grasp, cutting, balance or task success is established by this CPU audit.']}
    output.mkdir(parents=True);snapshot=output/'audit_script_snapshot.py';snapshot.write_bytes(Path(__file__).read_bytes())
    result['audit_code']=artifact(snapshot)
    (output/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--completion-evidence',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result=audit(args.completion_evidence,args.output)
    print(json.dumps({'status':result['status'],'added_inferred_pixels':result['added_inferred_pixels'],'regions':result['regions']},indent=2))


if __name__=='__main__':main()
