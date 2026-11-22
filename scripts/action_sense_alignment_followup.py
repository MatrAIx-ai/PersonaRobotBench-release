#!/usr/bin/env python3
"""CPU-only diagnosis of the first ActionSense RGB reconstruction's alignment.

No original prediction, retarget, mesh, or replay is changed. An optional single
scale diagnostic is estimated only from visible predicted torso surface rays
and MoGe depth. Neither knife geometry nor a desired contact distance enters
that fit. This is agreement between predictions, not metric calibration.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import trimesh
from v2d.common.datatypes import DepthImage

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / 'data/v2d/rgb_first/S00_split2_label008'
HANDS = {'right': list(range(21, 42)), 'left': list(range(42, 63))}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def stats(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return {'n': int(x.size), **({k: float(v) for k, v in zip(
        ['min', 'p05', 'median', 'p95', 'max'], np.quantile(x, [0, .05, .5, .95, 1]))} if x.size else {})}


def project(points, k):
    h = points @ k.T
    return h[..., :2] / h[..., 2:]


def first_surface_depth(vertices, faces, uv, k):
    """Exact frontmost ray/triangle intersections, with bounded CPU memory.

    Rays have z=1, so their positive intersection parameter is camera z in m.
    This avoids comparing internal joint centers against visible depth surfaces.
    """
    triangle = vertices[faces].astype(np.float64)
    v0, e1, e2 = triangle[:, 0], triangle[:, 1]-triangle[:, 0], triangle[:, 2]-triangle[:, 0]
    neg = -v0
    q = np.cross(neg, e1)
    numerator_t = (e2*q).sum(-1)
    rays = np.column_stack([(uv[:, 0]-k[0, 2])/k[0, 0], (uv[:, 1]-k[1, 2])/k[1, 1], np.ones(len(uv))])
    output = []
    for ray in rays:
        p = np.cross(ray, e2)
        det = (e1*p).sum(-1)
        valid = np.abs(det) > 1e-10
        inv = np.divide(1., det, out=np.zeros_like(det), where=valid)
        u = (neg*p).sum(-1)*inv
        v = (q*ray).sum(-1)*inv
        t = numerator_t*inv
        valid &= (u >= 0) & (v >= 0) & (u+v <= 1) & (t > 0)
        output.append(float(t[valid].min()) if valid.any() else np.nan)
    return np.array(output)


def torso_grid(keypoints):
    # Interior of projected shoulder/hip quadrilateral, excluding limbs/hands.
    # Fixed construction is independent of the knife and any alignment result.
    a, b, c, d = keypoints[[5, 6, 9, 10]]
    return np.array([(1-y)*((1-x)*a+x*b)+y*((1-x)*c+x*d)
                     for y in np.linspace(.2, .8, 7) for x in np.linspace(.2, .8, 7)])


def closest(mesh, points):
    location, distance, _ = trimesh.proximity.closest_point(mesh, points)
    return location, distance


def main(args):
    started = time.perf_counter()
    source = args.source.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    body_dir = source / 'body_clip_run01'
    object_dir = source / 'object_track_run04'
    body_path = body_dir / 'result.json'
    object_path = object_dir / 'tracking_result.json'
    body = json.loads(body_path.read_text())
    obj = json.loads(object_path.read_text())
    moge = json.loads((source / 'moge_clip_run01/result.json').read_text())
    source_hashes = {}
    def bind(path, expected=None):
        path = Path(path).resolve()
        actual = digest(path)
        if expected is not None and actual != expected:
            raise ValueError(f'Changed source artifact: {path}')
        source_hashes[str(path)] = actual
        return path
    for path in [body_path, object_path, source/'moge_clip_run01/result.json',
                 source/'selected_cameras_1.json', Path(__file__)]:
        bind(path)
    (output/'audit_script_snapshot.py').write_bytes(Path(__file__).read_bytes())
    if body['source_video_sha256'] != obj['source_video_sha256'] or body['source_video_sha256'] != moge['source_video_sha256']:
        raise ValueError('Different input videos')
    bind(body['source_video'], body['source_video_sha256'])
    pose_path = bind(object_dir/obj['poses_file'], obj['poses_sha256'])
    mesh_path = bind(object_dir/obj['mesh_file'], obj['mesh_sha256'])
    object_times = np.load(bind(object_dir/obj['timestamps_file'], obj['timestamps_sha256']))
    poses = np.load(pose_path)
    mesh = trimesh.load(mesh_path, force='mesh', process=False)
    original = trimesh.load(bind(source/'object_run03/knife.glb'), force='mesh', process=False)
    transform_path = bind(source/'object_run03/knife_transform.json')
    scale = np.asarray(json.loads(transform_path.read_text())['scale'])
    scale_error = float(np.max(np.abs(original.vertices*scale-mesh.vertices)))
    if scale_error > 1e-7 or not np.array_equal(original.faces, mesh.faces):
        raise ValueError('Tracked mesh is not the original geometry scaled exactly once')
    faces = np.load(bind(body_dir/'faces.npy'))
    indices = np.arange(len(body['frames'])) if args.all_frames else np.unique(np.linspace(0, len(body['frames'])-1, 9).astype(int))
    if len(poses) != len(body['frames']) or len(moge['frames']) != len(poses):
        raise ValueError('Source lengths differ')
    rows, fitting, validation, hands_cache = [], [], [], []
    for index in indices:
        row = body['frames'][int(index)]
        frame_file = bind(body_dir/row['frame_file'], row['sha256'])
        with np.load(frame_file) as f:
            points = f['keypoints_camera_m'].copy()
            k = f['camera_intrinsics'].copy()
            vertices = f['vertices_camera_m'].copy()
            if not np.allclose(f['pred_vertices']+f['pred_cam_t'], vertices, atol=1e-7):
                raise ValueError('Body translation convention mismatch')
            epoch_ns = int(f['source_epoch_seconds'])*10**9+int(f['source_nanoseconds'])
            if int(object_times['source_epoch_ns'][index]) != epoch_ns or int(object_times['source_frame_indices'][index]) != int(f['source_frame_index']):
                raise ValueError('Human/object original frame/time mismatch')
            kps_2d = f['pred_keypoints_2d'].copy()
        camera_path = bind(source/f'moge_clip_run01/intrinsics/{index:06d}.json')
        camera = json.loads(camera_path.read_text())
        expected_k = np.array([[camera['fx'], 0, camera['cx']], [0, camera['fy'], camera['cy']], [0,0,1]])
        if not np.array_equal(k, expected_k.astype(k.dtype)):
            raise ValueError('Human/depth camera K mismatch')
        depth = DepthImage.load(str(bind(source/f'moge_clip_run01/depth/{index:06d}.png'))).depth
        valid = cv2.imread(str(bind(source/f'moge_clip_run01/masks/{index:06d}.png')), 0)>0
        uv = torso_grid(kps_2d)
        # Exclude hands/forearms geometrically without using object pixels.
        for elbow, wrist in [(7,62), (8,41)]:
            arm = kps_2d[[elbow,wrist]]
            ab = arm[1]-arm[0]
            t = np.clip(((uv-arm[0])*ab).sum(-1)/max(float(ab@ab),1e-8),0,1)
            uv = uv[np.linalg.norm(uv-(arm[0]+t[:,None]*ab),axis=1)>35]
        pixels = np.rint(uv).astype(int)
        inside = (pixels[:,0]>=0)&(pixels[:,0]<depth.shape[1])&(pixels[:,1]>=0)&(pixels[:,1]<depth.shape[0])
        pixels = np.unique(pixels[inside], axis=0)
        # Use one ray per actual depth pixel: the profile torso quadrilateral
        # can be narrow, and duplicate pixels are not independent observations.
        uv = pixels.astype(float)
        surface = first_surface_depth(vertices, faces, uv, k)
        measured = depth[pixels[:,1],pixels[:,0]]
        keep = np.isfinite(surface)&np.isfinite(measured)&(surface>0)&(measured>0)&valid[pixels[:,1],pixels[:,0]]
        uv, surface, measured = uv[keep], surface[keep], measured[keep]
        ratios = measured/surface
        # Hold out whole odd-numbered frames, not neighboring torso pixels.
        # Temporal correlation remains; this is prediction-consistency QC only.
        if index % 2 == 0:
            fitting.extend(ratios.tolist())
        else:
            validation.extend(np.column_stack([surface,measured]).tolist())
        details = {'local_frame':int(index), 'source_frame':int(row['source_frame_zero_based']),
                   'source_epoch_ns':epoch_ns, 'fx_pixels':float(k[0,0]),
                   'projection_consistency_max_px':float(np.linalg.norm(project(points,k)-kps_2d,axis=-1).max()),
                   'torso_valid_rays':int(len(ratios)), 'torso_depth_ratio':stats(ratios),
                   'torso_partition':'fit' if index%2==0 else 'heldout',
                   'torso_depth_minus_body_surface_m':stats(measured-surface), 'hands':{}}
        matrix = poses[index]
        cached = {}
        for side, ids in HANDS.items():
            hand = points[ids]
            local = (hand-matrix[:3,3])@matrix[:3,:3]
            loc, dist = closest(mesh,local)
            near = int(dist.argmin())
            loc_camera = loc@matrix[:3,:3].T+matrix[:3,3]
            delta = loc_camera[near]-hand[near]
            details['hands'][side] = {'nearest_joint_index_in_mhr70':int(ids[near]),
                'nearest_joint_surface_distance_m':float(dist[near]),
                'nearest_pair_object_minus_hand_camera_xyz_m':delta.tolist(),
                'nearest_pair_depth_component_fraction':float(abs(delta[2])/max(float(dist[near]),1e-12)),
                'nearest_pair_projection_gap_px':float(np.linalg.norm(project(loc_camera[near:near+1],k)-project(hand[near:near+1],k))),
                'all_hand_joint_depth_range_m':[float(hand[:,2].min()),float(hand[:,2].max())]}
            cached[side] = hand
        knife_mask = cv2.imread(str(bind(source/f'object_run03/masks/{index:06d}.png')),0)>0
        details['knife_visible_mask_depth_m'] = stats(depth[knife_mask & valid])
        details['object_origin_depth_m'] = float(matrix[2,3])
        rows.append(details)
        hands_cache.append((int(index),cached,k,uv,vertices))
        print(json.dumps({'frame':int(index),'torso_rays':len(ratios),'ratio':details['torso_depth_ratio'].get('median')}),flush=True)
    candidate_scale = float(np.median(fitting))
    heldout = np.asarray(validation)
    for row, (index,hands,k,uv,vertices) in zip(rows,hands_cache):
        matrix = poses[index]
        for side,hand in hands.items():
            local = (hand*candidate_scale-matrix[:3,3])@matrix[:3,:3]
            _,dist = closest(mesh,local)
            row['hands'][side]['torso_only_scale_diagnostic_nearest_distance_m'] = float(dist.min())
        if index in set(np.unique(np.linspace(0,len(body['frames'])-1,9).astype(int))):
            capture = cv2.VideoCapture(body['source_video'])
            capture.set(cv2.CAP_PROP_POS_FRAMES,index)
            ok,bgr = capture.read();capture.release()
            if not ok: raise ValueError('Source cannot decode for audit visualization')
            camera_mesh = mesh.vertices@matrix[:3,:3].T+matrix[:3,3]
            obj_uv = project(camera_mesh,k)
            for p in obj_uv[::10]: cv2.circle(bgr,tuple(np.rint(p).astype(int)),1,(0,255,255),-1)
            for side,color in [('right',(0,0,255)),('left',(255,120,0))]:
                for p in project(hands[side],k):cv2.circle(bgr,tuple(np.rint(p).astype(int)),3,color,-1)
            for p in uv: cv2.circle(bgr,tuple(np.rint(p).astype(int)),2,(0,255,0),-1)
            cv2.putText(bgr,f'frame {index}: body joints / knife projection; green torso fit rays',(20,35),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2)
            cv2.imwrite(str(output/f'projection_{index:06d}.jpg'),bgr)
            cv2.imwrite(str(output/f'hands_{index:06d}.jpg'),bgr[340:650,930:1270])
    summary = {'created_utc':datetime.now(timezone.utc).isoformat(),
        'status':'DIAGNOSED_PREDICTION_DISAGREEMENT_NOT_PHYSICAL_ALIGNMENT_VALIDATION',
        'sample_id':body['sample_id'],'user_id':body['user_id'],'action':body['action'],
        'source_frames':len(body['frames']),'audited_frames':len(rows),
        'source_hashes':source_hashes,'audit_source_unchanged':True,'gpu_used':False,
        'checks':{'same_source_video':True,'original_frames_and_nanosecond_times_equal':True,
            'body_and_depth_intrinsics_equal':True,'body_translation_applied_once':True,
            'object_mesh_scale_applied_once_max_error_m':scale_error,
            'camera_fx_pixels':stats([r['fx_pixels']for r in rows]),
            'projection_consistency_max_px':max(r['projection_consistency_max_px']for r in rows)},
        'torso_depth_fit':{'kind':'single camera-origin uniform scale, diagnostic only',
            'scale':candidate_scale,'fit_rays':len(fitting),'fit_ratio_stats':stats(fitting),
            'heldout_rays':len(heldout),'before_heldout_absolute_depth_residual_m':stats(abs(heldout[:,1]-heldout[:,0])),
            'after_heldout_absolute_depth_residual_m':stats(abs(heldout[:,1]-candidate_scale*heldout[:,0])),
            'policy':'fixed inner shoulder-hip quadrilateral grid, exclude forearm lines within35px, unique integer depth pixels; fit on even local frames, hold out all odd local frames; pooled median depth ratio; no knife/contact information used',
            'fit_frame_indices':[r['local_frame']for r in rows if r['torso_partition']=='fit'],
            'heldout_frame_indices':[r['local_frame']for r in rows if r['torso_partition']=='heldout'],
            'is_calibration':False,'applied_to_existing_artifacts':False},
        'hands':{},'frames':rows,'elapsed_seconds':time.perf_counter()-started,
        'limitations':['MoGe and SAM3D are predictions; a shared camera matrix does not resolve independent metric scale.',
            'Torso support locations come from projected model landmarks and need visual review; no independent person mask/calibration.',
            'Torso-fit validation is held-out-frame model agreement, not independent metric accuracy; temporal and spatial correlations remain.',
            'Unsigned hand joint-center to triangle distance does not validate skin contact or cutting.',
            'A global-scale diagnostic may expose underdetermination and must not be selected by contact improvement.',
            'No pose, depth, mesh, retarget or Isaac output changed.']}
    for side in HANDS:
        summary['hands'][side] = {key:stats([r['hands'][side][key]for r in rows]) for key in
            ['nearest_joint_surface_distance_m','nearest_pair_depth_component_fraction',
             'nearest_pair_projection_gap_px','torso_only_scale_diagnostic_nearest_distance_m']}
    (output/'result.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items()if k not in ['frames','source_hashes']},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=DEFAULT)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--all-frames',action='store_true')
    main(parser.parse_args())
