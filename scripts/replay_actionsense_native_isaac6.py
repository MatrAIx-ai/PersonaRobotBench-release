#!/usr/bin/env python3
"""Separate native-sensor AS hand schema -> CPU preparation -> actual Isaac.

Never identifies native hand fits as SAM/MANO outputs and never adds task objects.
The proper camera-to-display axis rotation is explicitly authored for inspection.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from actionsense_repair_motion import artifact, verified, hand_fk, continuity
from actionsense_native_camera import ROOT, ASSETS, REGISTRATION_GATES

SCHEMA = 'actionsense_native_camera_hands_v1'
CAMERA_TO_DISPLAY = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])


def prepare(evidence_path, output):
    evidence_path, output = Path(evidence_path).resolve(), Path(output).resolve()
    if output.exists(): raise FileExistsError('Use a fresh prepared output')
    source = json.loads(evidence_path.read_text())
    if source.get('status') != 'PARTIAL_ESTIMATED_CAMERA_AND_OBJECT_FREE_HANDS' or source.get('dataset') != 'ActionSense':
        raise ValueError('Require explicit native camera/hand diagnostic schema')
    reg = source['native_registration']
    if reg['status'] != 'PASS_ESTIMATED_REGISTRATION_DIAGNOSTIC' or reg['gates'] != REGISTRATION_GATES:
        raise ValueError('Original registration gates must pass without relaxation')
    for ref in source['source_artifacts'] + source['body_prediction_frames']: verified(ref)
    with np.load(verified(source['motion']), allow_pickle=False) as z:
        original = {k:z[k].copy() for k in z.files}
    n=source['frames'];times=original['timestamps_seconds'];ns=original['source_camera_epoch_ns']
    if n<2 or len(times)!=n or not np.array_equal(times,(ns-ns[0])/1e9) or np.any(np.diff(ns)<=0):
        raise ValueError('Need original increasing source camera clock')
    if np.any(np.diff(original['source_frame_indices'])!=1): raise ValueError('No frame skipping accepted')
    # Released PG1 input is CFR22; sensor capture epochs have sub-ms jitter.
    # No pose interpolation to the nominal movie clock is performed here.
    jitter=float(np.max(abs(times-np.arange(n)/22.)))
    if jitter>.001: raise ValueError('Source epoch/CFR disagreement exceeds explicit 1ms limit')
    if any(k.startswith('object_') for k in original): raise ValueError('Objects not supported by native hand replay')
    transform=Rotation.from_matrix(CAMERA_TO_DISPLAY)
    arrays={'source_camera_epoch_ns':ns,'source_frame_indices':original['source_frame_indices'],
            'timestamps_seconds':times,'camera_to_replay_rotation':CAMERA_TO_DISPLAY}
    hand_meta={}
    for side in ('left','right'):
        if source['hands'][side]['status']!='DERIVED_ROBOT_DIAGNOSTIC': raise ValueError('Missing fitted hand: '+side)
        urdf=verified(source['urdfs'][side]);q=original[side+'_qpos_xyzw'].copy();names=original[side+'_finger_joint_names'].tolist()
        links,p,wxyz=hand_fk(urdf,q,names)
        if links!=original[side+'_link_names'].tolist() or not np.allclose(p,original[side+'_positions_m'],atol=1e-12,rtol=0) or not np.allclose(wxyz,original[side+'_quaternions_wxyz'],atol=1e-12,rtol=0):
            raise ValueError('Original native hand FK binding mismatch')
        q[:,:3]=q[:,:3]@CAMERA_TO_DISPLAY.T
        q[:,3:7]=(transform*Rotation.from_quat(q[:,3:7])).as_quat()
        links,p,wxyz=hand_fk(urdf,q,names)
        diag=continuity(q,times)
        if diag['palm_step_deg_max']>15+1e-4 or diag['finger_step_deg_max']>8+1e-4:
            raise ValueError('Native hand continuity gate failed')
        tree=ET.parse(urdf).getroot();fixed={j.find('child').attrib['link'] for j in tree.findall('joint') if j.attrib['type']=='fixed'}
        moving_links=[x for x in links if x not in fixed]
        if len(moving_links)!=23: raise ValueError('Need palm plus original 22 articulated physical links')
        for k,v in [('qpos_xyzw',q),('finger_joint_names',np.asarray(names)),('link_names',np.asarray(links)),
                    ('positions_m',p),('quaternions_wxyz',wxyz),('isaac_fk_link_names',np.asarray(moving_links))]:
            arrays[side+'_'+k]=v
        hand_meta[side]={'urdf':source['urdfs'][side],'all_link_count':len(links),
            'isaac_articulated_link_count':len(moving_links),'continuity':diag}
    output.mkdir(parents=True)
    npz=output/'prepared_hands.npz';np.savez_compressed(npz,**arrays)
    snapshot=output/'prepare_script_snapshot.py';snapshot.write_bytes(Path(__file__).read_bytes())
    preparation={'schema':SCHEMA,'status':'PASS_CPU_NATIVE_HAND_PREPARATION',
        'sample_id':source['sample_id'],'user_id':source['user_id'],'semantic_action':source['action'],
        'source_dataset':'ActionSense','source_evidence':artifact(evidence_path),'motion':artifact(npz),
        'source_motion':source['motion'],'urdfs':source['urdfs'],'hands':hand_meta,
        'source_files':[artifact(evidence_path),source['motion'],artifact(npz),artifact(snapshot)],
        'explicit_persona':source['explicit_persona'],'persona_evidence':source['persona_evidence'],
        'temporary_condition':source['temporary_condition'],'native_registration':reg,
        'source_frames':n,'source_fps':22.,'timestamp_clock':'unix_epoch',
        'timing_validation':{'source_query_clock':'exact camera capture epoch', 'movie_clock':'nominal original C01 22fps',
            'maximum_capture_to_movie_clock_error_s':jitter,'maximum_allowed_s':.001,
            'one_source_camera_frame_per_movie_frame':True,'poses_resampled_to_movie_grid':False},
        'camera_to_replay_rotation':CAMERA_TO_DISPLAY.tolist(),'camera_to_replay_translation_m':[0.,0.,0.],
        'transform_scope':'Authored proper camera-axis display rotation only; independent estimated sensor-to-camera registration remains in source evidence.',
        'assets_path':str(ASSETS),'limitations':source['limitations']+[
            'Only original robot hands are loaded; peeler, cucumber and task interaction are absent.',
            'Rendering uses a neutral inspection view, not the original C01 camera or source environment.',
            'Actor collisions and gravity are disabled by the shared kinematic replay engine.'],
        'script':artifact(snapshot)}
    path=output/'preparation.json';path.write_text(json.dumps(preparation,indent=2)+'\n')
    return path,preparation


def load_prepared(path,end_frame=None):
    path=Path(path).resolve();prepared=json.loads(path.read_text())
    if prepared.get('schema')!=SCHEMA or prepared.get('status')!='PASS_CPU_NATIVE_HAND_PREPARATION':
        raise ValueError('Unexpected native hand preparation schema')
    for ref in prepared['source_files']: verified(ref)
    source=json.loads(verified(prepared['source_evidence']).read_text())
    if source['motion']!=prepared['source_motion']: raise ValueError('Source motion reference mismatch')
    with np.load(verified(prepared['motion']),allow_pickle=False) as z:
        motion={k:z[k].copy() for k in z.files}
    arrays,urdfs={},{}
    for side in ('left','right'):
        urdfs[side]=verified(prepared['urdfs'][side]);q=motion[side+'_qpos_xyzw'];names=motion[side+'_finger_joint_names'].tolist()
        links,p,wxyz=hand_fk(urdfs[side],q,names)
        if links!=motion[side+'_link_names'].tolist() or not np.allclose(p,motion[side+'_positions_m'],atol=1e-12,rtol=0) or not np.allclose(wxyz,motion[side+'_quaternions_wxyz'],atol=1e-12,rtol=0):
            raise ValueError('Prepared native hand FK mismatch')
        checked=motion[side+'_isaac_fk_link_names'].tolist();indices=[links.index(x) for x in checked]
        arrays[side]={'position':q[:,:3].astype(np.float32),'quaternion':q[:,[6,3,4,5]].astype(np.float32),
            'joints':q[:,7:].astype(np.float32),'joint_names':names,'link_names':checked,
            'link_positions':p[:,indices],'link_wxyz':wxyz[:,indices]}
    n=prepared['source_frames'];end=n if end_frame is None else min(end_frame,n)
    if end<2: raise ValueError('At least two frames required')
    report=deepcopy(prepared)
    report.update(status='RUNNING',engine='Isaac Sim 6',replay_kind='kinematic_state_replay',
        robot_embodiment='dual Sharpa Wave floating hands',native_preparation=artifact(path),
        requested_frames=end,frames_written=0,objects=None,object_name=None,
        object_stage='NOT_RECONSTRUCTED_MANIPULATION_OBJECTS',articulated_object=False,
        physics_feasibility_evaluated=False,reconstruction_evaluated=False,personalized_task_success='NOT_EVALUATED',
        source_files=prepared['source_files']+[artifact(path)],resampling_applied=False)
    return arrays,urdfs,report,Path(prepared['assets_path'])


def load_native_camera_replay(path):
    """Load only a completed native-hand Isaac result; preserve its distinct schema."""
    from scene_motion_tracks import ActorTrack,MotionTracks
    path=Path(path).resolve();report=json.loads(path.read_text())
    if (report.get('schema')!=SCHEMA or report.get('status')!='PASS' or not report.get('full_sequence_replayed')
        or report.get('frames_written')!=report.get('source_frames') or sorted(report['expected_actors'])!=['left','right']):
        raise ValueError('Need full accepted native-camera hand replay')
    preparation=verified(report['native_preparation']);_,_,check_report,_=load_prepared(preparation)
    for key in ('sample_id','user_id','semantic_action','source_frames','source_fps','source_motion','motion'):
        if report[key]!=check_report[key]: raise ValueError('Accepted replay source identity mismatch: '+key)
    verified({'path':report['video'],'sha256':report['video_sha256']})
    with np.load(verified(report['motion']),allow_pickle=False) as z:
        motion={k:z[k].copy() for k in z.files}
    actors={}
    for side in ('left','right'):
        usd=Path(report['converted_assets'][side]).resolve()
        if not usd.is_file(): raise ValueError('Missing actual Isaac converted asset')
        urdf=verified(report['urdfs'][side])
        actors[side]=ActorTrack(str(usd),motion[side+'_link_names'].tolist(),motion[side+'_positions_m'],
            motion[side+'_quaternions_wxyz'],{'urdf':str(urdf),'urdf_sha256':report['urdfs'][side]['sha256'],
            'converted_usd_sha256_at_load':artifact(usd)['sha256'],'native_hand_preparation':artifact(preparation)})
    source=json.loads(verified(report['source_evidence']).read_text())
    metadata={'dataset':'actionsense','sample_id':report['sample_id'],'user_id':report['user_id'],
        'semantic_action':report['semantic_action'],'source_replay_evidence':artifact(path),
        'source_replay_evidence_sha256':artifact(path)['sha256'],'source_motion_sha256':report['source_motion']['sha256'],
        'source_artifacts':report['source_files'],'explicit_persona':report['explicit_persona'],
        'persona_evidence':report['persona_evidence'],'temporary_condition':report['temporary_condition'],
        'native_camera_evidence':report['source_evidence'],'native_registration':source['native_registration'],
        'source_format':SCHEMA,'camera_to_replay_rotation':report['camera_to_replay_rotation'],
        'camera_to_replay_translation_m':report['camera_to_replay_translation_m'],
        'accepted_replay':{'path':str(path),'limitations':report['limitations']},
        'limitations':report['limitations'],'object_stage':report['object_stage']}
    return MotionTracks(report['source_fps'],report['source_frames'],actors,metadata,
        motion['source_frame_indices'],motion['timestamps_seconds'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--native-evidence',type=Path)
    source.add_argument('--prepared',type=Path)
    p.add_argument('--prepare-only',action='store_true');p.add_argument('--output',type=Path,required=True)
    p.add_argument('--end-frame',type=int);p.add_argument('--width',type=int,default=960);p.add_argument('--height',type=int,default=720)
    a=p.parse_args()
    if a.native_evidence:
        if not a.prepare_only:p.error('--native-evidence requires --prepare-only; GPU consumes a separately validated --prepared report')
        report_path,report=prepare(a.native_evidence,a.output)
        print(json.dumps({'status':report['status'],'preparation':str(report_path),'frames':report['source_frames']}))
    else:
        if a.prepare_only:p.error('--prepared is the real Isaac replay route')
        if a.output.exists() and any(a.output.iterdir()):p.error('Use a fresh Isaac output directory')
        if min(a.width,a.height)<16 or a.width%2 or a.height%2:p.error('Use even image dimensions >=16')
        from replay_v2d_isaac6 import replay_prepared
        replay_prepared(a,*load_prepared(a.prepared,a.end_frame))
