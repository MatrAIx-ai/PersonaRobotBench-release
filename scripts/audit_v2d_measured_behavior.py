"""Bound post-hoc wrist measurements, never a calibrated persona success rule.

Source MANO roots and G1 wrist-yaw link frames are distinct anatomical adapters.
Native-sample path shares also depend on sample rate, task and failed execution.
This diagnostic exposes that gap; it never edits a handoff, criterion or score.
Actual feature values and participant descriptors stay in a private JSON file.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()).hexdigest()


def file_sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def left_share(values):
    values=np.asarray(values,float)
    if values.shape!=(2,) or not np.isfinite(values).all() or np.any(values<0):raise ValueError('Finite nonnegative left/right paths required')
    return float(values[0]/values.sum()) if values.sum()>0 else None


def measure_wrist_behavior(trace,start_index):
    """Use every recorded task frame; no retiming, denoising or source edits."""
    time=np.asarray(trace['time_s'],float);paths=list(map(str,trace['body_paths']))
    if isinstance(start_index,bool) or not isinstance(start_index,(int,np.integer)) or not 0<=start_index<len(time)-2:raise ValueError('At least3 measured task frames required')
    if time.ndim!=1 or not np.isfinite(time).all() or np.any(np.diff(time)<=0) or np.diff(time).max()>1/240+1e-7:raise ValueError('Complete monotonically increasing240Hz clock required')
    n=len(time);body=np.asarray(trace['body_position_m'],float);quat=np.asarray(trace['body_quaternion_wxyz'],float)
    root=np.asarray(trace['root_position_m'],float);rootq=np.asarray(trace['root_quaternion_wxyz'],float)
    if len(paths)!=len(set(paths)) or body.shape!=(n,len(paths),3) or quat.shape!=(n,len(paths),4) or root.shape!=(n,3) or rootq.shape!=(n,4):raise ValueError('Complete measured body/root poses required')
    if not all(np.isfinite(a).all() for a in (body,quat,root,rootq)):raise ValueError('Nonfinite measured pose')
    if any(np.any(np.abs(np.linalg.norm(q,axis=-1)-1)>1e-3) for q in (quat,rootq)):raise ValueError('Measured orientations must be unit quaternions')
    indices=[]
    for side in ('left','right'):
        path='/World/Robot/'+side+'_wrist_yaw_link'
        if path not in paths:raise ValueError('Missing exact wrist-yaw body: '+path)
        indices.append(paths.index(path))
    cut=slice(start_index,None);root_rotation=Rotation.from_quat(rootq[cut][:,[1,2,3,0]])
    world=[];local=[];rotation=[];endpoints=[]
    for i in indices:
        p=body[cut,i];r=Rotation.from_quat(quat[cut,i][:,[1,2,3,0]])
        relative=root_rotation.inv().apply(p-root[cut])
        world.append(float(np.linalg.norm(np.diff(p,axis=0),axis=-1).sum()))
        local.append(float(np.linalg.norm(np.diff(relative,axis=0),axis=-1).sum()))
        rotation.append(float((r[:-1].inv()*r[1:]).magnitude().sum()))
        endpoints.append(float(np.linalg.norm(p[-1]-p[0])))
    return {'frame_count':len(time)-int(start_index),'task_duration_s':float(time[-1]-time[start_index]),
        'sampling':'All native recorded240Hz task frames; initialization excluded; no interpolation or dropped frames',
        'body_paths':[paths[i] for i in indices],
        'world_translation_path_m':world,'root_relative_translation_path_m':local,
        'world_rotation_path_rad':rotation,'world_endpoint_displacement_m':endpoints,
        'left_world_translation_path_share':left_share(world),
        'left_root_relative_translation_path_share':left_share(local),
        'left_world_rotation_path_share':left_share(rotation),
        'left_endpoint_displacement_share':left_share(endpoints)}


def admitted_descriptors(handoff,private_row,public_row,forbidden_queries):
    binding=handoff['binding'];user=binding['user_id']
    if binding['source_dataset']!='arctic' or private_row['query_id']!=binding['query_id'] or private_row['id']!=public_row['id']:raise ValueError('Foreign source binding')
    allowed={s['support_id']:s['source_record_sha256'] for s in handoff['support']}
    refs={s['support_id']:s for s in public_row['supports']};values=[];seen=set();raw_seen=set()
    if len(refs)!=len(public_row['supports']):raise ValueError('Duplicate admitted audit support')
    for item in private_row['independent_descriptors']:
        sid=item['support_id'];payload={k:v for k,v in item.items() if k!='descriptor_sha256'}
        if sid in seen or sid in forbidden_queries or sid==binding['query_id'] or item['user_id']!=user or sid.split('/')[0]!=user:raise ValueError('Query, duplicate or foreign source support')
        ref=refs.get(sid)
        if not ref or allowed.get(sid)!=ref['source_record_sha256'] or item['raw_motion_sha256']!=ref['raw_motion_sha256'] or canonical_sha(payload)!=item['descriptor_sha256'] or item['descriptor_sha256']!=ref['descriptor_sha256']:raise ValueError('Source descriptor binding/hash changed')
        if item['raw_motion_sha256'] in raw_seen:raise ValueError('Aliased trajectory cannot count as independent support')
        shares=np.asarray(item['left_shares'],float)
        if shares.shape!=(3,) or not np.isfinite(shares).all() or np.any((shares<0)|(shares>1)) or item['left_share_order']!=['native_MANO_translation_path','global_hand_rotation_path','finger_articulation_path']:raise ValueError('Invalid source descriptor semantics')
        seen.add(sid);raw_seen.add(item['raw_motion_sha256']);values.append(item)
    if seen!=set(refs) or len(values)<2:raise ValueError('Complete independently admitted support required')
    return values


def audit(episode,handoff_path,descriptors,audit_path,receipt_path,forbidden_queries,output):
    episode=Path(episode);output=Path(output)
    if output.exists():raise FileExistsError('Fresh diagnostic output required')
    epath=episode/'episode.json';e=json.loads(epath.read_text());trace=episode/'measured_state.npz'
    if e['status'] not in ('MEASURED_POLICY_EPISODE','MODEL_ACTION_REJECTED') or e.get('source_replay') is not False or e.get('original_motion_modified') is not False:raise ValueError('Terminal independent measured policy episode required')
    if file_sha(trace)!=e['trace_sha256'] or file_sha(episode/'asset_scene.usdc')!=e['asset_scene_sha256']:raise ValueError('Episode geometry/trace changed')
    h=json.loads(Path(handoff_path).read_text())
    if h['binding']!=e['source_binding'] or canonical_sha(h)!=e['source_handoff_sha256']:raise ValueError('Source handoff changed')
    producer=json.loads(Path(receipt_path).read_text())
    if file_sha(descriptors)!=producer['private_descriptors_sha256'] or file_sha(audit_path)!=producer['audit_sha256']:raise ValueError('Independent source producer hashes changed')
    private=json.loads(Path(descriptors).read_text());source_audit=json.loads(Path(audit_path).read_text())
    matches=[r for r in private if r['id']==e['id']];refs=[r for r in source_audit['rows'] if r['id']==e['id']]
    if len(matches)!=1 or len(refs)!=1:raise ValueError('Missing or duplicate source row')
    supports=admitted_descriptors(h,matches[0],refs[0],set(forbidden_queries))
    with np.load(trace,allow_pickle=False) as z:measured=measure_wrist_behavior(z,e['start_index'])
    measured['source_supports']=supports
    measured['source_native_translation_left_share_range']=[min(v['left_shares'][0] for v in supports),max(v['left_shares'][0] for v in supports)]
    measured['source_native_rotation_left_share_range']=[min(v['left_shares'][1] for v in supports),max(v['left_shares'][1] for v in supports)]
    output.mkdir(mode=0o700,parents=True,exist_ok=False)
    private_out=output/'measured_behavior.private.json';private_out.write_text(json.dumps(measured,indent=2,allow_nan=False)+'\n')
    result={'schema':'b07_measured_behavior_diagnostic.v1','id':e['id'],'status':'MEASURED_DIAGNOSTIC_AVAILABLE_NOT_CALIBRATED',
        'episode_sha256':file_sha(epath),'trace_sha256':e['trace_sha256'],'executed_scene_sha256':e['asset_scene_sha256'],
        'source_handoff_sha256':e['source_handoff_sha256'],'producer_receipt_sha256':file_sha(receipt_path),
        'source_descriptors_sha256':file_sha(descriptors),'source_audit_sha256':file_sha(audit_path),
        'measured_private_json_sha256':file_sha(private_out),'auditor_sha256':file_sha(__file__),
        'measured_task_frames':measured['frame_count'],'task_duration_s':measured['task_duration_s'],
        'independent_source_records':len(supports),'support_descriptor_hashes':[s['descriptor_sha256'] for s in supports],
        'feature_names':[k for k in measured if k.startswith('left_')],
        'source_motion_modified':False,'new_model_calls':0,'new_physics_steps':0,'existing_scores_changed':False,
        'persona_status':'UNVERIFIED','persona_success':None,'cross_embodiment_correspondence_validated':False,
        'policy_received_new_features':False,'posthoc_after_episode':True,
        'limits':['MANO root and G1 wrist-yaw link frames are explicit distinct anatomical points; correspondence is not calibrated.',
            'Native source versus240Hz measured path length has sampling/task/duration confounds; no automatic consistency threshold is scored.',
            'World motion includes base movement; root-relative measurement is separately retained.',
            'Static zero-motion shares are undefined, not a successful persona match.',
            'Failed task execution cannot establish a personal preference.']}
    (output/'report.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('episode','handoff','descriptors','source-audit','producer-receipt','excluded-queries','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=audit(a.episode,a.handoff,a.descriptors,a.source_audit,a.producer_receipt,json.loads(a.excluded_queries.read_text()),a.output)
    print(json.dumps({'id':r['id'],'status':r['status'],'frames':r['measured_task_frames'],'supports':r['independent_source_records']}))
