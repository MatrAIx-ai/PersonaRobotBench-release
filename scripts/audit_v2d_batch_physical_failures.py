"""Read-only, hash-bound failure chronology across actual policy episodes.

Reports full measured clocks and the frozen contract's limits. This is not a
replacement scorer, causal attribution, source-motion replay or new model run.
Only scalar diagnostics leave the private episode directories.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def event_context(time,actions):
    if time is None:return {'phase':'NOT_OBSERVED','action_index':None}
    if not actions:return {'phase':'NO_EXECUTED_ACTION','action_index':None}
    if time<actions[0]['start_s']:return {'phase':'INITIALIZATION','action_index':None}
    for i in range(len(actions)-1,-1,-1):
        if actions[i]['start_s']<=time<=actions[i]['end_s']+1e-7:
            return {'phase':'EXECUTED_ACTION','action_index':i}
    return {'phase':'BETWEEN_OR_AFTER_ACTIONS','action_index':None}


def chronology(x,*,limits,caps,contract,start_index,actions,names):
    t=np.asarray(x['time_s'],float);q=np.asarray(x['joint_position_rad'],float)
    v=np.asarray(x['joint_velocity_rad_s'],float);limits=np.asarray(limits,float);caps=np.asarray(caps,float)
    root=np.asarray(x['root_position_m'],float);quat=np.asarray(x['root_quaternion_wxyz'],float)
    if (len(t)<2 or not np.isfinite(t).all() or (np.diff(t)<=0).any()
        or q.shape!=(len(t),len(names)) or v.shape!=q.shape or limits.shape!=(len(names),2)
        or caps.shape!=(len(names),) or root.shape!=(len(t),3) or quat.shape!=(len(t),4)
        or not all(np.isfinite(a).all() for a in (q,v,limits,caps,root,quat))
        or (caps<0).any() or (limits[:,0]>limits[:,1]).any()
        or not 0<start_index<len(t) or np.max(abs(np.linalg.norm(quat,axis=1)-1))>.001):
        raise ValueError('Complete ordered finite measurement and physical caps required')
    previous_end=-np.inf
    for a in actions:
        if not np.isfinite([a['start_s'],a['end_s']]).all() or a['start_s']<previous_end-1e-7 or a['end_s']<=a['start_s']:
            raise ValueError('Executed action clock is invalid')
        previous_end=a['end_s']
    tilt=np.arccos(np.clip(Rotation.from_quat(quat[:,[1,2,3,0]]).apply([0,0,1])[:,2],-1,1))
    limit_error=np.maximum(limits[:,0]-q,q-limits[:,1]);speed_error=np.abs(v)-caps
    values={'root_tilt':tilt,'root_drop_from_trace_start':root[0,2]-root[:,2],
            'joint_limit_error':limit_error.max(axis=1),'joint_speed_excess':speed_error.max(axis=1)}
    thresholds={'root_tilt':contract['root_tilt_rad'],'root_drop_from_trace_start':contract['root_drop_m'],
                'joint_limit_error':contract['joint_tolerance_rad'],'joint_speed_excess':1e-6}
    for key,field in [('nonfoot_floor_force','nonfoot_floor_force_N'),('hand_object_depth','loaded_hand_penetration_m'),
                      ('robot_environment_depth','loaded_robot_environment_penetration_m'),('object_environment_depth','loaded_object_environment_penetration_m')]:
        a=np.asarray(x[field],float)
        if a.shape!=(len(t),) or not np.isfinite(a).all():raise ValueError('Missing finite scalar contact measurements')
        values[key]=a;thresholds[key]=contract['contact_N'] if key=='nonfoot_floor_force' else contract['loaded_penetration_m']
    events={}
    for key,a in values.items():
        bad=np.flatnonzero(a>thresholds[key]);task=np.flatnonzero(a[start_index:]>thresholds[key])+start_index
        first=float(t[bad[0]]) if len(bad) else None;first_task=float(t[task[0]]) if len(task) else None
        events[key]={'threshold':float(thresholds[key]),'maximum_all_frames':float(a.max()),
                     'maximum_task_frames':float(a[start_index:].max()),'first_all_frames_s':first,
                     'first_task_frames_s':first_task,**event_context(first,actions)}
        if key in ('joint_limit_error','joint_speed_excess'):
            matrix=limit_error if key=='joint_limit_error' else speed_error
            events[key]['worst_joint']=names[int(np.unravel_index(np.argmax(matrix),matrix.shape)[1])]
    return {'frames':len(t),'task_frames':len(t)-start_index,'start_index':start_index,'task_window_start_s':float(t[start_index]),
            'events':events,'all43_velocity_caps_pass':bool((speed_error<=1e-6).all()),
            'scope':'Full trace chronology and separately reported task suffix. Existing frozen scorer outcomes are not replaced;environment depth is supplemental,not a silently added historical task gate.'}


def audit_one(row):
    root=Path(row['directory']);ep=root/'episode.json';criteria=root/'frozen_contract.json';trace=root/'measured_state.npz'
    if sha(ep)!=row['episode_sha256'] or sha(criteria)!=row['criteria_sha256']:raise ValueError('Inventory identity changed')
    e=json.loads(ep.read_text(encoding='utf-8'));c=json.loads(criteria.read_text(encoding='utf-8'))
    if e['id']!=row['id'] or e['mode']!='external' or e['status'] not in ('MEASURED_POLICY_EPISODE','MODEL_ACTION_REJECTED'):
        raise ValueError('Expected sealed actual policy execution')
    if sha(trace)!=e['trace_sha256'] or sha(root/'asset_scene.usdc')!=e['asset_scene_sha256']:raise ValueError('Measured inputs changed')
    canonical=json.dumps(c,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
    if hashlib.sha256(canonical).hexdigest()!=e['contract_sha256']:raise ValueError('Frozen contract binding changed')
    with np.load(trace,allow_pickle=False) as x:
        if x['joint_names'].tolist()!=e['joint_names']:raise ValueError('Joint order changed')
        result=chronology(x,limits=e['joint_limits_rad'],caps=e['provenance']['joint_max_velocities_rad_s'],
                          contract=c,start_index=e['start_index'],actions=e['actions'],names=e['joint_names'])
    if sha(ep)!=row['episode_sha256'] or sha(trace)!=e['trace_sha256']:raise ValueError('Input changed during audit')
    return {'id':e['id'],'family':e['task_family'],'episode_sha256':sha(ep),'trace_sha256':e['trace_sha256'],
            'criteria_sha256':sha(criteria),'Task':e['task_status'],'Physical':e['physical_quality'],'Persona':e['persona_status'],
            'recorded_physical_checks':e['physical_checks'],'completed_model_turns':e['completed_model_turns'],**result}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inventory',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    data=json.loads(a.inventory.read_text(encoding='utf-8'));ids=[r['id'] for r in data['rows']]
    if sorted(ids)!=list(range(454,501))+[605,606,607]:raise ValueError('Exactly the50 assigned B07 IDs required')
    a.output.mkdir(parents=True,exist_ok=False);rows=[]
    for row in data['rows']:
        value=audit_one(row);rows.append(value)
        (a.output/('clip_'+str(row['id'])+'.json')).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
        print(json.dumps({'id':row['id'],'frames':value['frames']}),flush=True)
    result={'schema':'b07_all50_physical_chronology.v1','ids':len(rows),'measured_frames':sum(r['frames'] for r in rows),
            'inventory_sha256':sha(a.inventory),'auditor_sha256':sha(__file__),'families':dict(Counter(r['family'] for r in rows)),
            'all_clock_velocity_pass_ids':[r['id'] for r in rows if r['all43_velocity_caps_pass']],
            'events_with_exceedance_ids':{k:[r['id'] for r in rows if r['events'][k]['first_all_frames_s'] is not None] for k in rows[0]['events']},
            'records':rows,'new_model_calls':0,'new_physics_steps':0,'existing_scores_changed':False,'original_motion_modified':False,
            'acceptance_inferred':False,'drive_effort':'UNVERIFIED;projected reactions are not isolated motor drive torque'}
    (a.output/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'ids':len(rows),'measured_frames':result['measured_frames']}))


if __name__=='__main__':main()
