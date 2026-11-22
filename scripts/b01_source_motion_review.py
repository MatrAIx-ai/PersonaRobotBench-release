#!/usr/bin/env python3
"""Camera-bound review and robot retargeting of explicit B01 motion estimates."""
from __future__ import annotations
import argparse
from fractions import Fraction
import json
from pathlib import Path
import shutil
import subprocess
import time
from types import SimpleNamespace
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

from b01_source_motion import ROOT, SAMPLE, KEY, artifact, write_json
from actionsense_native_camera import ASSETS, resample_native, fit_hand
from actionsense_repair_motion import verified, DEFAULT_GATES


def acquire(base, camera_dir='camera01'):
    """Reuse the released camera URL/row identity from the shipped source audit."""
    from actionsense_exo_interval import bounded_video_proxy, timestamp_matrix
    out=base/camera_dir
    if out.exists(): raise FileExistsError('Use fresh camera output')
    out.mkdir()
    previous=ROOT/'reports/expansion100_actionsense_exo_stage02.json'
    rows=json.loads(previous.read_text())['rows']
    row=next(r for r in rows if r['sample_id']==SAMPLE)
    sample=next(r for r in json.loads((ROOT/'manifests/actionsense.json').read_text())['samples'] if r['sample_id']==SAMPLE)
    timestamp=ROOT/'data/raw/actionsense/exocentric_timestamps100'/Path(row['source_url']).with_suffix('.txt').name
    delivered=json.loads((ROOT/'reports/internal_data_delivery/actionsense_files.json').read_text())
    files=delivered['files']
    bound=next(r for r in files if r['path']==str(timestamp.relative_to(ROOT)))
    if artifact(timestamp)['sha256']!=bound['sha256']: raise ValueError('Released timestamp hash differs')
    a,ns=timestamp_matrix(timestamp)
    first,last=np.searchsorted(ns.astype(float)/1e9,sample['provenance']['xsens']['source_epoch_range_half_open'])
    if [int(first),int(last)]!=row['source_frame_range_half_open']:raise ValueError('Source epoch/row mismatch')
    if int(ns[first])!=row['selected_first_epoch_ns'] or int(ns[last-1])!=row['selected_last_epoch_ns']:
        raise ValueError('Released source epochs differ')
    clock=out/'camera_timestamps.npz'
    np.savez_compressed(clock,source_camera_epoch_ns=ns[first:last],source_frame_indices=np.arange(first,last))
    result={'sample_id':SAMPLE,'camera':'C01','clock':artifact(clock),
            'historical_source_audit':artifact(previous),'released_timestamps':artifact(timestamp),
            'source_url':row['source_url'],'source_frame_range_half_open':[int(first),int(last)],
            'source_fps':row['source_fps'],'frames':int(last-first),
            'spatial_calibration':'NOT_ESTABLISHED','status':'ACQUIRING'}
    try:
        video=out/'source_C01.mp4'
        with bounded_video_proxy(row['source_url'],128*1024**2,range_chunk_bytes=8*1024**2) as (url,proxy):
            result['http']=proxy
            probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
                '-show_entries','stream=nb_frames,avg_frame_rate,r_frame_rate','-of','json',url],timeout=60))['streams'][0]
            fps=Fraction(probe['avg_frame_rate'])
            if fps!=22 or Fraction(probe['r_frame_rate'])!=fps or int(probe['nb_frames'])!=len(a):
                raise ValueError('Source video count/rate differs from released clock')
            cmd=['ffmpeg','-nostdin','-v','error','-threads','2','-ss',f'{float(Fraction(int(first))/fps):.12f}',
                 '-i',url,'-frames:v',str(last-first),'-an','-vsync','0','-c:v','libx264','-threads','2',
                 '-crf','18','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart','-n',str(video)]
            subprocess.run(cmd,check=True,timeout=180)
        if proxy['errors']:raise RuntimeError(str(proxy['errors']))
        subprocess.run(['ffmpeg','-nostdin','-v','error','-i',str(video),'-f','null','-'],check=True,timeout=60)
        probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames',
             '-show_entries','stream=nb_read_frames,avg_frame_rate','-of','json',str(video)]))['streams'][0]
        if int(probe['nb_read_frames'])!=last-first or Fraction(probe['avg_frame_rate'])!=22:
            raise ValueError('Derived source video count/rate mismatch')
        result.update(status='PASS_EXACT_SOURCE_CAMERA_INTERVAL',video=artifact(video),full_decode_passed=True)
    except Exception as exc:
        result.update(status='FAIL_SOURCE_CAMERA_ACQUISITION',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:write_json(out/'camera.json',result)
    print(result['status'],result['frames'],flush=True)
    return result


def fit(base, camera_dir='camera01'):
    from actionsense_robust_fingers import compare_final
    out=base/'retarget01'
    if out.exists():raise FileExistsError('Use fresh retarget output')
    recovery_path=base/'recovery01/recovery.json'
    recovery=json.loads(recovery_path.read_text())
    if recovery['status']!='PASS_ISOLATED_GAP_CONSISTENCY':raise ValueError('Recovery consistency failed')
    for name in ('original','original_extraction','remote_audit','remote_arrays','derivative','script'):verified(recovery[name])
    camera_path=base/camera_dir/'camera.json';camera=json.loads(camera_path.read_text())
    if camera['status']!='PASS_EXACT_SOURCE_CAMERA_INTERVAL':raise ValueError('Need source-bound video clock')
    with np.load(verified(camera['clock']),allow_pickle=False) as z:
        ns=z['source_camera_epoch_ns'];indices=z['source_frame_indices']
    with np.load(verified(recovery['derivative']),allow_pickle=False) as z:raw={k:z[k].copy() for k in z.files}
    sampled=resample_native(raw,ns)
    times=(ns-ns[0])/1e9
    rotations=[Rotation.from_quat(sampled['orientations_wxyz'][:,i],scalar_first=True) for i in range(63)]
    names=raw['segment_names'].tolist()
    native_t=raw[KEY+'_epoch_s'];query=ns.astype(float)/1e9
    right=np.searchsorted(native_t,query).clip(1,len(native_t)-1)
    mask=raw['orientation_inferred_mask'][right-1]|raw['orientation_inferred_mask'][right]
    arrays={'source_camera_epoch_ns':ns,'source_frame_indices':indices,'timestamps_seconds':times,
            'native_sampled_positions_m':sampled['positions_m'],
            'native_sampled_orientations_wxyz':sampled['orientations_wxyz'],
            'orientation_query_affected_by_inference':mask,'segment_names':raw['segment_names']}
    out.mkdir();shutil.copy2(__file__,out/'retarget_snapshot.py')
    result={'schema':'b01_interpolated_sensor_robot_hands_v1','sample_id':SAMPLE,
            'source_recovery':artifact(recovery_path),'source_camera':artifact(camera_path),
            'coordinate_frame':'released_native_sensor_world','camera_registration':'NOT_ESTABLISHED',
            'original_gate_modified':False,'native_measurements_overwritten':False,
            'frames':len(ns),'inference_affected_camera_frames':int(np.any(mask,axis=1).sum()),
            'continuity_gates':DEFAULT_GATES,'direction_max_gate_deg':60.,
            'hands':{},'urdfs':{},'physics_contact':'NOT_EVALUATED','persona':'NOT_VALIDATED',
            'source_task_success':'NOT_EVALUATED','status':'RUNNING'}
    tick=time.monotonic()
    for side in ('left','right'):
        print('Fitting',side,len(ns),'frames',flush=True)
        urdf=ASSETS/'urdfs/sharpawave'/f'{side}_sharpa_wave.urdf'
        result['urdfs'][side]=artifact(urdf)
        try:
            values,diagnostic=fit_hand(side,names,sampled['positions_m'],rotations,times,urdf)
            arrays.update(values)
            final,error=compare_final(side,arrays,names,sampled['positions_m'],rotations,urdf)
            arrays[side+'_final_direction_errors_deg']=error
            diagnostic['final_direction_check']=final
            diagnostic['final_direction_gate_passed']=bool(error.max()<=60.)
            diagnostic['root_position_deviation_from_native_sensor_m']=diagnostic.pop('root_position_deviation_from_registered_sensor_m')
            result['hands'][side]=diagnostic
            print(side,'max direction error',error.max(),flush=True)
        except (ValueError,RuntimeError) as exc:
            result['hands'][side]={'status':'FAIL_HAND_DIAGNOSTIC','reason':str(exc)}
            print(side,str(exc),flush=True)
        write_json(out/'progress.json',result)
    motion=out/'robot_hands.npz';np.savez_compressed(motion,**arrays)
    good=all(r.get('final_direction_gate_passed') for r in result['hands'].values())
    result.update(status='PASS_RETARGET_DIRECTION_DIAGNOSTIC' if good else 'FAIL_RETARGET_DIAGNOSTIC',
                  motion=artifact(motion),elapsed_seconds=time.monotonic()-tick,
                  source_acceptance='REVIEW_REQUIRED',
                  limitations=['Robot hands are fitted estimates, not measured robot trajectories.',
                               'Six native orientations were explicitly interpolated; affected camera queries carry a validity mask.',
                               'Exact source timing is retained; the rendering camera is not calibrated to C01.',
                               'No source board, tray, cucumber, tool grasp, scene registration or contact success is established.'])
    write_json(out/'retarget.json',result)
    print(result['status'],result['elapsed_seconds'],flush=True)
    return result


def render(base, camera_dir='camera01'):
    from actionsense_repair_motion import hand_fk
    from replay_actionsense_native_vfr import validate_clock
    from replay_v2d_isaac6 import replay_prepared
    path=base/'retarget01/retarget.json';source=json.loads(path.read_text())
    if source['schema']!='b01_interpolated_sensor_robot_hands_v1':raise ValueError('Wrong derived source schema')
    for key in ('source_recovery','source_camera','motion'):verified(source[key])
    with np.load(verified(source['motion']),allow_pickle=False) as z:motion={k:z[k].copy() for k in z.files}
    jitter=validate_clock(motion,source['frames'])
    arrays,urdfs={},{}
    for side in ('left','right'):
        if source['hands'][side]['status']!='DERIVED_ROBOT_DIAGNOSTIC':raise ValueError('No fitted hand to inspect')
        urdf=verified(source['urdfs'][side]);q=motion[side+'_qpos_xyzw'];names=motion[side+'_finger_joint_names'].tolist()
        links,pos,quat=hand_fk(urdf,q,names)
        if links!=motion[side+'_link_names'].tolist() or not np.allclose(pos,motion[side+'_positions_m'],atol=1e-12,rtol=0):
            raise ValueError('Saved hand FK differs')
        if not np.allclose(quat,motion[side+'_quaternions_wxyz'],atol=1e-12,rtol=0):raise ValueError('Saved rotations differ')
        fixed={j.find('child').attrib['link'] for j in ET.parse(urdf).getroot().findall('joint') if j.attrib['type']=='fixed'}
        moving=[n for n in links if n not in fixed];ids=[links.index(n) for n in moving]
        if len(moving)!=23:raise ValueError('Need palm and all 22 physical finger links')
        arrays[side]={'position':q[:,:3].astype(np.float32),'quaternion':q[:,[6,3,4,5]].astype(np.float32),
                      'joints':q[:,7:].astype(np.float32),'joint_names':names,'link_names':moving,
                      'link_positions':pos[:,ids],'link_wxyz':quat[:,ids]}
        urdfs[side]=urdf
    out=base/'isaac_replay01'
    if out.exists():raise FileExistsError('Use fresh replay output')
    report={'schema':'b01_explicit_estimate_isaac_replay_v1','sample_id':SAMPLE,'status':'RUNNING',
            'source_frames':source['frames'],'requested_frames':source['frames'],'source_fps':22.,'frames_written':0,
            'source_files':[artifact(path),source['motion'],source['source_recovery'],source['source_camera']],
            'source_retarget_status':source['status'],'source_motion':source['motion'],'urdfs':source['urdfs'],
            'inference_affected_camera_frames':source['inference_affected_camera_frames'],
            'timing_max_cfr_error_s':jitter,'objects':None,'object_name':None,
            'replay_kind':'VFR_RASTER_INTERMEDIATE_NOT_TEMPORALLY_ACCEPTED','physics_feasibility_evaluated':False,
            'collision_validation':'NOT_EVALUATED_COLLISIONS_DISABLED',
            'camera_registration':'NOT_ESTABLISHED','source_acceptance':'REVIEW_REQUIRED',
            'personalized_task_success':'NOT_EVALUATED','source_task_success':'NOT_EVALUATED',
            'limitations':source['limitations']+['Isaac replay checks rendered state and FK only; gravity/collisions disabled.',
                                                'Intermediate frames require source-clock retiming; CFR compatibility gate remains failed.']}
    replay_prepared(SimpleNamespace(output=out,width=960,height=720),arrays,urdfs,report,ASSETS)


def finalize(base, camera_dir='camera01'):
    from scene_motion_tracks import ActorTrack, MotionTracks
    from finalize_actionsense_vfr import export_animation, verify_retime
    source=json.loads((base/'retarget01/retarget.json').read_text())
    raster_path=base/'isaac_replay01/replay_evidence.json';raster=json.loads(raster_path.read_text())
    if raster['status']!='PASS' or raster['frames_written']!=source['frames']:
        raise ValueError('Incomplete Isaac raster replay')
    with np.load(verified(source['motion']),allow_pickle=False) as z:motion={k:z[k].copy() for k in z.files}
    ns=motion['source_camera_epoch_ns'];actors={}
    for side in ('left','right'):
        actors[side]=ActorTrack(raster['converted_assets'][side],motion[side+'_link_names'].tolist(),
                               motion[side+'_positions_m'],motion[side+'_quaternions_wxyz'],
                               {'urdf':source['urdfs'][side]})
    tracks=MotionTracks(22.,source['frames'],actors,{},motion['source_frame_indices'],motion['timestamps_seconds'])
    robot=verify_retime(base/'robot_video/retime_evidence.json',base/'isaac_replay01/replay.mp4',ns)
    real=verify_retime(base/'source_video/retime_evidence.json',base/camera_dir/'source_C01.mp4',ns)
    out=base/'source_clock_animation.usda'
    if out.exists():raise FileExistsError('Preserve previous final animation')
    _,check=export_animation(out,tracks,ns)
    write_json(base/'finalization.json',{'status':'PASS_DERIVED_MOTION_VIDEO_USD_AND_KINEMATIC_REPLAY',
               'source_acceptance':'REVIEW_REQUIRED','replay':artifact(raster_path),
               'retarget':artifact(base/'retarget01/retarget.json'),
               'robot_video':robot['video'],'source_video':real['video'],
               'maximum_pts_error_ns':max(robot['maximum_pts_error_ns'],real['maximum_pts_error_ns']),
               'animation':artifact(out),'animation_check':check,
               'scene_contact_task_persona':'NOT_VALIDATED'})
    print('PASS_DERIVED_MOTION_VIDEO_USD_AND_KINEMATIC_REPLAY',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['acquire','fit','render','finalize'])
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--camera-dir',default='camera01')
    a=p.parse_args()
    if Path(a.camera_dir).name!=a.camera_dir:p.error('camera-dir must be a directory name')
    globals()[a.stage](a.base.resolve(),a.camera_dir)
