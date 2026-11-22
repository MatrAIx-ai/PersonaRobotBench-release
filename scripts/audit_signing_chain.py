#!/usr/bin/env python3
"""Read-only CPU audit of complete signing video/depth/body/final-MHR/hand chains.

Checks existing bytes and source presentation clocks, never reruns inference or
promotes fitting/rendering to semantic/physical benchmark success.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
from PIL import Image
from signing_artifacts import sha256, verify_signing_source_chain
from source_scene_geometry import decode_v2d_depth, validate_intrinsics

ROOT = Path(__file__).resolve().parents[1]
MHR_HAND = {'right': [41] + [i for s in range(21, 41, 4) for i in range(s+3,s-1,-1)],
            'left': [62] + [i for s in range(42, 62, 4) for i in range(s+3,s-1,-1)]}
UPPER = {'left_shoulder':5,'right_shoulder':6,'left_elbow':7,'right_elbow':8,'left_wrist':62,'right_wrist':41}

def artifact(p):
    p=Path(p).resolve(); return {'path':str(p),'sha256':sha256(p)}

def require_close(a,b,tolerance,label):
    a,b=np.asarray(a),np.asarray(b)
    if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError(f'{label}: shape/nonfinite mismatch')
    error=float(np.max(np.abs(a-b),initial=0))
    if error>tolerance: raise ValueError(f'{label}: error {error} > {tolerance}')
    return error

def validate_frame_clock(values, row):
    mapping={'source_frame_index':'source_frame_zero_based','source_timestamp_ns':'source_timestamp_ns',
             'source_pts':'source_pts','time_base_numerator':'time_base_numerator','time_base_denominator':'time_base_denominator'}
    for key,target in mapping.items():
        if np.asarray(values[key]).shape!=() or int(values[key])!=row[target]:
            raise ValueError(f'Array source clock/index differs: {key}')

def validate_depth(depth,mask,entry):
    if mask.shape!=depth.shape or not np.isin(mask,[0,255]).all(): raise ValueError('Invalid depth mask')
    selected=depth[mask!=0]
    if not len(selected) or not np.isfinite(selected).all() or np.any(selected<=0): raise ValueError('Invalid predicted depth')
    if float(np.mean(mask!=0))!=entry['predicted_valid_fraction']: raise ValueError('Changed predicted valid fraction')
    current=np.percentile(selected,[2,50,98]); expected=np.asarray(entry['predicted_depth_p2_p50_p98_m'])
    if expected.shape!=(3,) or not np.isfinite(expected).all(): raise ValueError('Invalid original depth summary')
    tolerance=np.maximum(1e-6,(np.maximum(current,expected)+1)**2/65535)
    if np.any(np.abs(current-expected)>tolerance): raise ValueError('Depth summary differs beyond inverse-depth quantization')
    return float(np.max(np.abs(current-expected)))

def audit(dataset,sample_id,attempt,root=ROOT):
    manifest=root/'manifests'/f'{dataset}.json'
    matches=[s for s in json.loads(manifest.read_text())['samples'] if s['sample_id']==sample_id]
    if len(matches)!=1: raise ValueError('Sample must be unique in source manifest')
    sample=matches[0]; base=root/'data/v2d/signing100'/dataset/sample_id/attempt
    source,body,hand=base/'source',base/'body',base/'hand'
    chain=verify_signing_source_chain(sample,source,body,hand)
    descriptor=json.loads((source/'selected_cameras_1.json').read_text())
    if sha256(descriptor['source_manifest'])!=descriptor['source_manifest_sha256']: raise ValueError('Prepared source manifest changed')
    if descriptor['source_sample']!=sample: raise ValueError('Prepared released persona/condition row changed')
    view=descriptor['views'][0]; count=chain['original_frame_count']; reconstructed=chain['body_report']; retarget=chain['retarget_report']
    expected_status={'body':'PASS_RGB_BODY_HANDS_ONLY','final':'PASS_EXACT_FINAL_MHR_JOINT_FRAMES','hand':'PASS_POSITION_IK_AND_URDF_FK'}
    final=json.loads((body/'final_mhr/result.json').read_text())
    for key,document in [('body',reconstructed),('final',final),('hand',retarget)]:
        if document['status']!=expected_status[key]: raise ValueError(f'Unexpected {key} status')
    moge_path=source/'moge_clip_run01/result.json'; moge=json.loads(moge_path.read_text())
    if (moge['status']!='PASS_CLIP_DEPTH_AND_INTRINSICS_ONLY' or moge['source_dataset'] not in {'autsl':('autsl','AUTSL'),'wlasl':('wlasl','WLASL')}[dataset]
        or any(moge[k]!=sample[k] for k in ('sample_id','user_id','action'))
        or moge['source_video_sha256']!=view['video_sha256'] or len(moge['frames'])!=count): raise ValueError('MoGe source identity/count mismatch')
    maxima={k:0. for k in ['depth_summary_m','body_projection_px','final_joint_camera_m','final_rotation_orthogonality',
                          'final_rotation_determinant','final_rotation_replay','final_joint_replay_m','source_hand_mapping_m']}
    offscreen={k:[] for k in UPPER}; frames=[]
    with np.load(view['selected_timestamps_file'],allow_pickle=False) as source_times, np.load(hand/retarget['output_file'],allow_pickle=False) as robot:
        for key in ('source_timestamp_ns',): require_close(robot[key],source_times[key],0,'hand source clock')
        require_close(robot['source_frame_indices'],source_times['source_frame_index'],0,'hand source indices')
        require_close(robot['local_frame_indices'],np.arange(count),0,'hand local indices')
        require_close(robot['timestamps_seconds'],(source_times['source_timestamp_ns']-source_times['source_timestamp_ns'][0])/1e9,1e-12,'relative clock')
        rotation=robot['camera_to_replay_rotation']; require_close(rotation.T@rotation,np.eye(3),1e-8,'replay basis')
        if abs(np.linalg.det(rotation)-1)>1e-8: raise ValueError('Reflected replay basis')
        for i,(br,fr,mr) in enumerate(zip(reconstructed['frames'],final['frames'],moge['frames'])):
            if mr['local_frame_zero_based']!=i or mr['original_source_frame_zero_based']!=br['source_frame_zero_based']: raise ValueError('MoGe frame order differs')
            for key in ('source_timestamp_ns','source_pts','time_base_numerator','time_base_denominator'):
                if mr[key]!=br[key]: raise ValueError('MoGe/body original clock differs')
            dp=moge_path.parent/'depth'/f'{i:06d}.png'; mp=moge_path.parent/'masks'/f'{i:06d}.png'; kp=moge_path.parent/'intrinsics'/f'{i:06d}.json'
            intr=json.loads(kp.read_text())
            if intr!=mr['predicted_intrinsics']: raise ValueError('MoGe current intrinsics changed')
            depth=decode_v2d_depth(dp); validate_intrinsics(intr,depth.shape)
            maxima['depth_summary_m']=max(maxima['depth_summary_m'],validate_depth(depth,np.asarray(Image.open(mp)),mr))
            K=np.array([[intr['fx'],0,intr['cx']],[0,intr['fy'],intr['cy']],[0,0,1.]])
            with np.load(body/br['frame_file'],allow_pickle=False) as b, np.load(body/'final_mhr'/fr['final_frame_file'],allow_pickle=False) as f:
                validate_frame_clock(b,br);validate_frame_clock(f,br)
                require_close(b['camera_intrinsics'],K,1e-4,'body actual MoGe K')
                camera=b['keypoints_camera_m']; uv=b['pred_keypoints_2d']
                require_close(camera,b['pred_keypoints_3d']+b['pred_cam_t'],1e-6,'body camera translation')
                projected=camera@K.T; projected=projected[:,:2]/projected[:,2:3]
                maxima['body_projection_px']=max(maxima['body_projection_px'],require_close(projected,uv,.1,'body image projection'))
                for name,index in UPPER.items():
                    u,v=uv[index]
                    if not (0<=u<intr['width'] and 0<=v<intr['height']): offscreen[name].append(i)
                maxima['final_joint_camera_m']=max(maxima['final_joint_camera_m'],require_close(f['final_joint_coords_camera_m'],b['pred_joint_coords']+b['pred_cam_t'],1e-5,'final joint camera convention'))
                require_close(f['mhr_to_camera_basis'],np.diag([1.,-1.,-1.]),1e-8,'MHR basis')
                rots=f['final_joint_global_rots_camera']; identity=np.broadcast_to(np.eye(3),rots.shape)
                maxima['final_rotation_orthogonality']=max(maxima['final_rotation_orthogonality'],require_close(rots.transpose(0,2,1)@rots,identity,1e-4,'final rigid rotations'))
                maxima['final_rotation_determinant']=max(maxima['final_rotation_determinant'],require_close(np.linalg.det(rots),np.ones(len(rots)),1e-4,'final rotation determinants'))
                maxima['final_rotation_replay']=max(maxima['final_rotation_replay'],require_close(robot['final_mhr_global_rotations_replay'][i],rotation@rots,1e-6,'retained final rotations'))
                maxima['final_joint_replay_m']=max(maxima['final_joint_replay_m'],require_close(robot['final_mhr_joint_coords_replay_m'][i],f['final_joint_coords_camera_m']@rotation.T,1e-6,'retained final joints'))
                for side,indices in MHR_HAND.items():
                    maxima['source_hand_mapping_m']=max(maxima['source_hand_mapping_m'],require_close(robot[f'{side}_source_keypoints_m'][i],camera[indices]@rotation.T,1e-6,'source hand anatomical index mapping'))
            frames.append({'local_frame_zero_based':i,'original_source_frame_zero_based':br['source_frame_zero_based'],
                'source_timestamp_ns':br['source_timestamp_ns'],'body_sha256':br['sha256'],'final_mhr_sha256':fr['sha256'],
                'current_depth':artifact(dp),'current_intrinsics':artifact(kp),'current_depth_mask':artifact(mp)})
        hand_diagnostics={}
        for side in ('left','right'):
            q=robot[f'{side}_qpos_xyzw']; errs=robot[f'{side}_task_position_errors_m']
            if q.shape!=(count,29) or not np.isfinite(q).all() or not np.isfinite(errs).all(): raise ValueError('Invalid saved robot motion')
            hand_diagnostics[side]={'reported_solver':retarget['hands'][side],
                'max_adjacent_finger_joint_radians':float(np.max(np.abs(np.diff(q[:,7:],axis=0)))),
                'all_task_position_error_max_m':float(np.max(errs)),
                'frames_at_iteration_limit_recomputed':int(np.count_nonzero(robot[f'{side}_iterations']>=retarget['hands'][side]['max_ik_iterations']))}
    return {'status':'PASS_SOURCE_CHAIN_CURRENT_ARTIFACT_AUDIT','created_utc':datetime.now(timezone.utc).isoformat(),
        'dataset':dataset,'sample_id':sample_id,'user_id':sample['user_id'],'semantic_action':sample['action'],
        'explicit_persona':sample.get('explicit_persona',{}),'condition':sample.get('condition',{}),
        'frame_count':count,'frame_coverage':'all original frames; no drops/resampling',
        'timestamp_clock':descriptor['timestamp_clock'],'checks_max_errors':maxima,
        'upper_keypoints_outside_image_source_offsets':offscreen,
        'visibility_scope':'2D predicted landmark image bounds only; not occlusion confidence or observed ground truth',
        'hand_diagnostics':hand_diagnostics,'frames':frames,
        'evidence':{k:artifact(p) for k,p in {'manifest':manifest,'descriptor':source/'selected_cameras_1.json',
            'source_video':view['video_file'],'source_timestamps':view['selected_timestamps_file'],'moge':moge_path,
            'body':body/'result.json','final_mhr':body/'final_mhr/result.json','retarget':hand/'result.json',
            'robot_motion':hand/retarget['output_file'],'audit_script':__file__}.items()},
        'primary_metric':'NOT_EVALUATED','physics_evaluated':False,
        'limitations':['Current depth/mask hashes are new audit snapshots, not recovered historical run checksums.',
            'MoGe depth/intrinsics and SAM3D anatomy are predictions; no measured camera calibration or occlusion confidence.',
            'Final-MHR saved coordinates/rotations/conventions are checked on CPU; no independent model forward is rerun.',
            'Hand IK is position-only with declared 1.2 wrist-relative scale; low FK error is not semantic signing accuracy.',
            'Iteration limits and adjacent finger changes are reported, not converted into unvalidated style/physics success.',
            'This audit does not reconstruct a room or inspect every rendered video frame.']}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',choices=['autsl','wlasl'],required=True)
    p.add_argument('--sample',required=True);p.add_argument('--attempt',required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists(): raise FileExistsError('Preserve previous audit')
    report=audit(a.dataset,a.sample,a.attempt);a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f: json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps({'status':report['status'],'sample':a.sample,'frames':report['frame_count'],'output':str(a.output)}))
if __name__=='__main__':main()
