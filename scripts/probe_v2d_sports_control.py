"""Explicit opt-in authored sports control; never source motion or an Astra trial.

Only joint-drive targets are applied. The source-bound environment, physical
limits and frozen task contract are reused without changing their thresholds.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import v2d_laptop_episode as core
import v2d_sports_policy_episode as sports
from persona_bridge.astra import atomic_json


def targets_for_phase(initial,names,limits,updates):
    target=np.asarray(initial,float).copy()
    for name,value in updates.items():
        if name not in names:raise ValueError('Unknown joint '+name)
        i=names.index(name)
        if not np.isfinite(value) or not limits[i,0]<=value<=limits[i,1]:raise ValueError('Invalid target '+name)
        if '_ankle_' in name:raise ValueError('Balance feedback owns ankles')
        target[i]=value
    return target


def run(c,plan,report,save,control):
    sports.reset(c);sports.initial_placement_gate(c);c['initial_gate_passed']=True
    initial=c['target'].copy();report['initial_joint_targets_rad']=dict(zip(c['names'],map(float,initial)))
    for phase in plan['phases']:
        duration=float(phase['duration_s'])
        if not .05<=duration<=10 or not np.isfinite(duration):raise ValueError('Invalid phase duration')
        # Plans contain absolute targets, making the idle negative use exactly
        # the same phase clock without accidentally accumulating joint deltas.
        target=targets_for_phase(initial,c['names'],c['limits'],phase['joint_targets_rad']) if control=='launch' else initial.copy()
        steps=int(np.ceil(duration/c['physics_dt']-1e-10));duration=steps*c['physics_dt']
        prior=c['target'].copy()
        rates=np.array([core.command_rate(c,n) for n in c['names']])
        if np.any(abs(target-prior)>duration*rates+1e-8):raise ValueError('Phase exceeds explicit command speed cap')
        start=c['time_s']
        if steps<1:raise ValueError('Phase has no physics steps')
        for k in range(1,steps+1):
            core.advance(c,c['physics_dt'],prior+(target-prior)*(k/steps))
            row=c['trace'][-1]
            if row['root_position_m'][2]<c['trace'][0]['root_position_m'][2]-.1:raise RuntimeError('Stop on root drop')
        row=c['trace'][-1]
        report['phases'].append({'name':phase['name'],'start_s':start,'end_s':c['time_s'],
            'joint_targets_rad':phase['joint_targets_rad'] if control=='launch' else {},
            'object_position_m':row['object_position_m'].tolist(),'object_velocity':row['object_velocity'].tolist(),
            'hand_force_N':row['hand_force_N'].tolist()})
        save()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','handoff','scene','output','shared-lock','plan'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--id',type=int,choices=(605,606,607),required=True)
    p.add_argument('--control',choices=('launch','idle'),required=True)
    p.add_argument('--gpu',type=int,default=1);p.add_argument('--execute-auxiliary',action='store_true')
    p.add_argument('--physics-hz',type=int,choices=(240,480,960),default=240,help='Explicit independent numerical substeps;preserve phase durations,standard ball/hoop and criteria. No source motion loaded.')
    a=p.parse_args()
    if os.name!='posix' or not a.execute_auxiliary:p.error('Explicit Linux auxiliary execution required')
    plan=json.loads(a.plan.read_text())
    if plan.get('schema')!='b07_authored_sports_control.v1' or plan.get('source_motion_loaded') is not False:raise ValueError('Explicit authored plan required')
    c=sports.setup(a.root,a.handoff,a.scene,a.output,a.id)
    c['physics_hz']=a.physics_hz
    report={'status':'QUEUED','owner_pid':os.getpid(),'owner':'Zongtan Li','batch':'B07','id':a.id,'control':a.control,
        'mode':'auxiliary_sports','model_calls':0,'source_replay':False,'original_motion_loaded':False,'original_motion_modified':False,
        'complete_workflow_acceptance':False,'persona_status':'UNVERIFIED','phases':[],
        'source_scene_sha256':c['source_scene_sha256'],'driver_sha256':core.sha(Path(__file__)),
        'contract_sha256':core.json_hash(c['contract']),'plan_sha256':core.sha(a.plan),'source_handoff_sha256':c['source_handoff_sha256'],'physics_hz':a.physics_hz}
    save=lambda:atomic_json(c['out']/'episode.json',report)
    save();(c['out']/'driver_snapshot.py').write_bytes(Path(__file__).read_bytes());(c['out']/'authored_plan.json').write_bytes(a.plan.read_bytes())
    report['dependency_sha256']={}
    for name in ('v2d_sports_policy_episode','v2d_sports_policy_checker','sports_object_scoring','v2d_laptop_episode','v2d_laptop_checker','v2d_laptop_reference','v2d_episode_persona','v2d_profile_handoff'):
        source=Path(__file__).parent/(name+'.py');target=c['out']/('dependency_'+name+'.py');target.write_bytes(source.read_bytes())
        report['dependency_sha256'][name]=core.sha(target)
    import fcntl,subprocess
    with a.shared_lock.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        free=int(subprocess.check_output(['nvidia-smi','-i',str(a.gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
        if free<20000:raise RuntimeError('GPU busy; no concurrent simulator')
        from isaacsim import SimulationApp
        app=SimulationApp(dict(headless=True,renderer='RaytracedLighting',multi_gpu=False,active_gpu=a.gpu,physics_gpu=a.gpu,create_new_stage=False,limit_cpu_threads=6));c['app']=app
        try:
            report['status']='RUNNING_AUXILIARY_CONTROL';save();run(c,plan,report,save,a.control)
            report['status']='MEASURED_AUXILIARY_CONTROL'
        except BaseException:report.update(status='AUXILIARY_CONTROL_STOPPED' if c.get('initial_gate_passed') else 'INITIALIZATION_REJECTED',error=traceback.format_exc())
        finally:
            try:
                if c['trace']:
                    core.replay(c)
                    report.update(trace_sha256=core.sha(c['out']/'measured_state.npz'),asset_scene_sha256=core.sha(c['out']/'asset_scene.usdc'),
                        provenance=c['provenance'],joint_names=c['names'],joint_limits_rad=c['limits'].tolist(),start_index=c.get('start_index',len(c['trace'])))
                    if c.get('initial_gate_passed') and len(c['trace'])-c['start_index']>=3:report['diagnostic_score']=sports.score(c)
                    else:report['diagnostic_score']={'task_status':'NOT_EVALUATED','reason':'Rejected/incomplete initialization'}
                report['source_scene_unchanged']=core.sha(c['scene'])==c['source_scene_sha256']
            except BaseException:report.update(status='ENGINEERING_ERROR',sealing_error=traceback.format_exc())
            save();app.close()
    return 0 if report['status']=='MEASURED_AUXILIARY_CONTROL' else 1


if __name__=='__main__':raise SystemExit(main())
