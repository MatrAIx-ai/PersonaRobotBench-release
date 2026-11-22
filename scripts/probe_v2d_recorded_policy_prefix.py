"""Opt-in auxiliary replay of recorded model commands for scene diagnosis.

No model is called, no source-human motion is loaded, and no original episode
or default policy interface is replaced. A short prefix is not task acceptance.
Use-family diagnostics require a separate opt-in and retain the exact frozen
task contract and checker bytes, including the distinct open-lid laptop task.
"""
import argparse,hashlib,inspect,json,os,sys,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import v2d_laptop_episode as core
from probe_v2d_bimanual_grasp import seal_control
from v2d_arctic_policy_reference import verify_inputs,family_for,GRAB_IDS,IDS
from v2d_laptop_reference import LAPTOP_USE_IDS,verify_reference_inputs
from v2d_arctic_policy_checker import contract_for
from persona_bridge.astra import atomic_json


def validate_prefix(episode,build,count,core_hash,*,allow_use_family=False):
    if type(allow_use_family) is not bool:raise ValueError('Use-family opt-in must be an explicit boolean')
    allowed=set(IDS)|set(LAPTOP_USE_IDS) if allow_use_family else GRAB_IDS
    if episode.get('status')!='MEASURED_POLICY_EPISODE' or episode.get('id') not in allowed:raise ValueError('Sealed actual registered episode required;use-family diagnostics require explicit opt-in')
    if episode.get('source_replay') is not False or episode.get('original_motion_modified') is not False:raise ValueError('Only independent policy commands may be reused')
    if episode['source_scene_sha256'] not in (build.get('parent_scene_sha256'),build.get('output_scene_sha256')):raise ValueError('Scene must match or derive directly from executed fixture')
    recorded_core=episode['dependency_sha256'].get('v2d_laptop_episode')
    if recorded_core is None and episode['id'] in LAPTOP_USE_IDS:recorded_core=episode.get('driver_sha256')
    if recorded_core!=core_hash:raise ValueError('Physical controller must match original episode')
    actions=episode['actions']
    if type(count) is not int or not 1<=count<=min(24,len(actions)):raise ValueError('Invalid prefix length')
    previous=episode['setup_end_time_s'];selected=[]
    for row in actions[:count]:
        if abs(row['start_s']-previous)>1e-6:raise ValueError('Discontinuous recorded actions')
        duration=row['end_s']-row['start_s']
        if abs(duration-episode['horizon_s'])>1e-6:raise ValueError('Recorded duration differs')
        selected.append(row);previous=row['end_s']
    return selected


def recorded_physics_hz(original,clock):
    """Preserve the independent policy simulator clock,not source-human timing."""
    provenance=original.get('provenance',{})
    rate=provenance.get('physics_hz',240)
    if type(rate) is not int or rate not in (240,480,960):raise ValueError('Unsupported recorded policy physics rate')
    if 'physics_dt_s' in provenance:
        dt=provenance['physics_dt_s']
        if isinstance(dt,bool) or not isinstance(dt,(int,float)) or not np.isfinite(dt) or abs(dt-1/rate)>1e-12:raise ValueError('Recorded policy dt/rate disagree')
    t=np.asarray(clock,dtype=float)
    if t.ndim!=1 or len(t)<2 or not np.isfinite(t).all() or not np.allclose(np.diff(t),1/rate,atol=1e-7,rtol=0):raise ValueError('Complete measured policy clock does not match recorded physics rate')
    return rate


def recorded_contract(original,contract):
    """Select the original frozen task semantics; never turn use into grab."""
    import v2d_laptop_checker as laptop
    import v2d_arctic_policy_checker as articulated
    number=original['id']
    if number in LAPTOP_USE_IDS:
        expected=dict(laptop.CONTRACT,clip_id=number);checker=laptop
    elif number in IDS:
        expected=contract_for(number);checker=articulated
    else:raise ValueError('Unregistered task contract')
    canonical=json.dumps(contract,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
    if contract!=expected or hashlib.sha256(canonical).hexdigest()!=original.get('contract_sha256'):
        raise ValueError('Frozen task contract/identity changed')
    if core.sha(checker.__file__)!=original['dependency_sha256'].get(checker.__name__):
        raise ValueError('Original task checker bytes differ')
    if core.sha(laptop.__file__)!=original['dependency_sha256'].get('v2d_laptop_checker'):
        raise ValueError('Original shared physical checker bytes differ')
    return contract,checker.score_trace


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('episode','scene','output','shared-lock'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--count',type=int,default=2);p.add_argument('--gpu',type=int,default=6)
    p.add_argument('--robot-com-gain',type=float,default=0.,help='Independent robot-only COM/IMU ankle adapter; zero preserves the original controller')
    p.add_argument('--imu-feedback-sign',type=float,default=1.,choices=(-1.,0.,1.),help='Opt-in diagnostic: retain,disable or invert ankle IMU feedback; default is unchanged')
    p.add_argument('--hand-support-gate',action='store_true',help='Explicit robot-own-contact ankle feedback gating; scene/object goal states are not used')
    p.add_argument('--hand-damping-ratio',type=float,default=0.,help='Explicit reflected-armature finger damping proxy;0 preserves original damping,positive values0–2 alter only this independent controller')
    p.add_argument('--allow-use-family',action='store_true',help='Explicit diagnostic opt-in for registered ARCTIC use tasks;preserve their original frozen task/physical checker,never substitute grab semantics')
    p.add_argument('--execute-auxiliary',action='store_true');a=p.parse_args()
    if 'checker' not in inspect.signature(seal_control).parameters:raise ValueError('Incompatible auxiliary sealing helper;deploy the matching module before simulator startup')
    if not a.execute_auxiliary or os.name!='posix':p.error('Explicit auxiliary Linux execution required')
    if not np.isfinite(a.robot_com_gain) or not 0<=a.robot_com_gain<=8:p.error('Explicit COM gain must be within0–8')
    if not np.isfinite(a.hand_damping_ratio) or not 0<=a.hand_damping_ratio<=2:p.error('Hand damping proxy must be within0–2')
    scene=a.scene.resolve(strict=True);episode=a.episode.resolve(strict=True);out=a.output.resolve()
    original=json.loads(episode.read_text());build=json.loads((scene.parent/'build.json').read_text())
    number=original['id']
    if core.sha(episode.with_name('measured_state.npz'))!=original['trace_sha256']:raise ValueError('Recorded actual trace changed')
    if core.sha(episode.with_name('asset_scene.usdc'))!=original['asset_scene_sha256']:raise ValueError('Recorded actual scene changed')
    with np.load(episode.with_name('measured_state.npz'),allow_pickle=False) as trace:
        physics_hz=recorded_physics_hz(original,trace['time_s'])
    if number in LAPTOP_USE_IDS:verify_reference_inputs(build)
    else:verify_inputs(build,family_for(number))
    steps=validate_prefix(original,build,a.count,core.sha(core.__file__),allow_use_family=a.allow_use_family)
    contract,checker=recorded_contract(original,json.loads(episode.with_name('frozen_contract.json').read_text()))
    if core.sha(scene)!=build['output_scene_sha256']:raise ValueError('Unbound scene')
    out.mkdir(parents=True,exist_ok=False)
    report={'id':number,'owner':'Zongtan Li','batch':'B07','status':'QUEUED','owner_pid':os.getpid(),
        'control':'recorded_policy_prefix','model_calls':0,'source_replay':False,'original_motion_loaded':False,'original_motion_modified':False,
        'source_scene_sha256':core.sha(scene),'recorded_episode_sha256':core.sha(episode),'recorded_trace_sha256':original['trace_sha256'],
        'driver_sha256':core.sha(__file__),'scope':__doc__,'prefix_count':a.count,'reused_actions':steps,
        'use_family_diagnostic_opt_in':a.allow_use_family,'recorded_task_contract_sha256':original['contract_sha256'],'physics_hz':physics_hz,
        'complete_workflow_acceptance':False,'persona_status':'NOT_EVALUATED','phases':[],'dependency_sha256':{}}
    (out/'driver_snapshot.py').write_bytes(Path(__file__).read_bytes())
    (out/'frozen_contract.json').write_bytes(episode.with_name('frozen_contract.json').read_bytes())
    for name in ('v2d_laptop_episode','probe_v2d_bimanual_grasp','v2d_arctic_policy_checker','v2d_laptop_checker','interaction_geometry','v2d_arctic_policy_reference','v2d_laptop_reference','v2d_profile_handoff','v2d_episode_persona'):
        f=Path(__file__).parent/(name+'.py');target=out/('dependency_'+name+'.py');target.write_bytes(f.read_bytes());report['dependency_sha256'][name]=core.sha(target)
    save=lambda:atomic_json(out/'episode.json',report)
    c={'scene':scene,'out':out,'clip_id':number,'trace':[],'time_s':0.,'contract':contract,'terminated':False,'action_log':[],'physics_hz':physics_hz}
    save()
    import fcntl,subprocess
    with a.shared_lock.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        free=int(subprocess.check_output(['nvidia-smi','-i',str(a.gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
        if free<20000:raise RuntimeError('GPU busy')
        from isaacsim import SimulationApp
        app=SimulationApp(dict(headless=True,renderer='RaytracedLighting',multi_gpu=False,active_gpu=a.gpu,physics_gpu=a.gpu,create_new_stage=False,limit_cpu_threads=6));c['app']=app
        try:
            core.reset(c);core.initial_placement_gate(c);c['initial_gate_passed']=True
            if a.hand_damping_ratio:
                from v2d_hand_drive_adapter import install as install_hand_damping
                report['hand_damping_adapter']=install_hand_damping(c,a.hand_damping_ratio)
                (out/'hand_damping_adapter_snapshot.py').write_bytes(Path(__file__).with_name('v2d_hand_drive_adapter.py').read_bytes())
            if a.robot_com_gain or a.imu_feedback_sign!=1. or a.hand_support_gate:
                from v2d_robot_com_balance import install
                report['controller_adapter'],c['finish_controller_adapter']=install(core,c,a.robot_com_gain,imu_sign=a.imu_feedback_sign,hand_support_gate=a.hand_support_gate)
                (out/'controller_adapter_snapshot.py').write_bytes(Path(__file__).with_name('v2d_robot_com_balance.py').read_bytes())
            report.update(status='RUNNING_AUXILIARY_CONTROL',setup_end_time_s=c['time_s']);save()
            for i,row in enumerate(steps):
                core.act(c,row['action'],row['end_s']-row['start_s'])
                report['phases'].append({'name':'recorded_model_action_'+str(i),'start_s':row['start_s'],'end_s':c['time_s']});save()
            core.terminate(c);report['status']='MEASURED_AUXILIARY_CONTROL'
        except BaseException:report.update(status='AUXILIARY_CONTROL_STOPPED',error=traceback.format_exc())
        finally:
            if c.get('finish_controller_adapter'):
                try:report['controller_adapter']=c['finish_controller_adapter']()
                except BaseException:report.update(status='ENGINEERING_ERROR',controller_adapter_sealing_error=traceback.format_exc())
            report['executed_reused_actions']=c['action_log']
            try:seal_control(c,report,checker=checker)
            except BaseException:report.update(status='ENGINEERING_ERROR',sealing_error=traceback.format_exc())
            try:save()
            finally:app.close()
    return 0 if report['status']=='MEASURED_AUXILIARY_CONTROL' else 1


if __name__=='__main__':raise SystemExit(main())
