"""Finite reset/action/tracking checks of a real articulated policy candidate."""
import argparse,hashlib,json,os,socket,traceback
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--scene',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--finger-closure-deg',type=float,default=0.);p.add_argument('--closure-start',type=float,default=.4);p.add_argument('--closure-end',type=float,default=4.2)
p.add_argument('--closure-side',choices=['left','right','both'],default='left');p.add_argument('--frozen-seconds',type=float,default=0.,help='0: full reference duration; shorter probes are explicitly incomplete controls')
p.add_argument('--source-seconds',type=float,default=0.,help='0: full reference; short smoke probes cannot qualify task success')
p.add_argument('--abort-root-error-m',type=float,default=0.,help='0 disables; a mobile fall may terminate a failed diagnostic early')
p.add_argument('--balance-feedback',action='store_true',help='Explicit derived ankle feedback, bounded8degrees; source archive unchanged')
a=p.parse_args();assert 0<=a.finger_closure_deg<=10.;assert a.frozen_seconds>=0 and a.source_seconds>=0;a.output.mkdir(parents=True,exist_ok=True)
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'multi_gpu':False,'active_gpu':int(os.environ.get('ISAAC_GPU_INDEX','1')),
                  'physics_gpu':int(os.environ.get('ISAAC_GPU_INDEX','1')),'limit_cpu_threads':6,'create_new_stage':False,
                  'extra_args':['--/app/vulkan=true','--/renderer/multiGpu/enabled=false','--/renderer/asyncInit=false']})
result={'host':socket.gethostname(),'status':'FAIL','task_outcome':'NOT_EVALUABLE','scope':'Dynamic joint-actuation diagnostic; no policy-success or unchanged-execution claim'}
result['implementation_sha256']={name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest() for name in ['check_policy_articulation_isaac.py','policy_sim_env.py','policy_object_score.py']}
env=None
try:
    from policy_sim_env import PolicySimEnv
    from policy_object_score import score
    metadata=json.loads((a.scene/'policy_scene.json').read_text());source=Path(metadata['source_motion_path']);before=hashlib.sha256(source.read_bytes()).hexdigest();assert before==metadata['source_sha256']
    with np.load(a.scene/metadata['reference_coordinates'],allow_pickle=False) as z:
        t=z['times'].copy();names=z['joint_names'].tolist();reference=z['joint_positions_rad'].copy()
    end_seconds=min(float(t[-1]),a.source_seconds) if a.source_seconds else float(t[-1])
    with np.load(source,allow_pickle=False) as z:
        original_names=z['joint_names'].tolist();original_q=z['joint_positions_rad'].copy();original_t=z['target_times_seconds'].copy()
        original_pelvis=z['g1_positions_m'][:,z['g1_link_names'].tolist().index('pelvis')].copy()
        original_pelvis_quat=z['g1_quaternions_wxyz'][:,z['g1_link_names'].tolist().index('pelvis')].copy()
    env=PolicySimEnv(a.scene,app,max_seconds=float(t[-1]),evaluate_each_step=False);initials=[];controls=[]
    def root_failed():
        if not a.abort_root_error_m or metadata['fixed_base']:return False
        i=env.robot_paths.index(metadata['pelvis_path']);position=np.asarray(env.frames[-1]['robot_link_positions_m'][i])
        expected=np.asarray([np.interp(env.t,original_t,original_pelvis[:,k]) for k in range(3)])
        return bool(np.linalg.norm(position-expected)>a.abort_root_error_m)
    for repeat in range(2):
        observation,info=env.reset(seed=0);initials.append(observation['object_positions_m'].copy())
        initial_q=observation['joint_positions_rad'].copy()
        frozen_seconds=a.frozen_seconds or end_seconds
        for _ in range(int(np.floor(frozen_seconds/env.control_dt))):
            env.step(env.q0)
            if root_failed():break
        measured=np.asarray([f['joint_positions_rad'] for f in env.frames])
        controls.append({'repeat':repeat,'max_joint_drift_rad':float(np.max(abs(measured-initial_q))),
                         'max_object_displacement_m':float(np.linalg.norm(np.asarray(env.frames[-1]['positions_m'])-initials[-1],axis=1).max()),
                         'duration_s':env.t,'complete_reference_window':env.t>=float(t[-1])-env.control_dt-1e-8,
                         'object_score':score(env.spec,env.object_names,env.frames)})
        (a.output/f'frozen_{repeat}_trace.json').write_text(json.dumps({'joint_names':env.joint_names,'robot_paths':env.robot_paths,'object_names':env.object_names,'object_paths':env.object_paths,'contact_filter_paths':env.filters,'frames':env.frames})+'\n')
    reset_error=float(np.max(abs(initials[0]-initials[1])));assert reset_error<1e-6
    observation,info=env.reset(seed=0);indices=[names.index(n) for n in env.joint_names]
    from scipy.spatial.transform import Rotation,Slerp
    root_reference=Slerp(original_t,Rotation.from_quat(original_pelvis_quat[:,[1,2,3,0]]));previous_root=None;peak_balance_offset=0.
    clipping=0
    while env.t+env.control_dt<=end_seconds+1e-9:
        command=np.asarray([np.interp(env.t+env.control_dt,t,reference[:,j]) for j in indices])
        # Explicit bounded derived finger variant. The original source remains
        # immutable; no base/arm/leg commands are edited by this experiment.
        phase=min(1.,max(0.,(env.t-a.closure_start)/.3),max(0.,(a.closure_end-env.t)/.3))
        for i,name in enumerate(env.joint_names):
            if (a.closure_side=='both' or name.startswith(a.closure_side+'_')) and name.endswith(('_FE','_PIP','_DIP','_IP')):
                command[i]+=np.deg2rad(a.finger_closure_deg)*phase
        if a.balance_feedback:
            assert not metadata['fixed_base'],'Balance feedback requires free physical base'
            j=env.robot_paths.index(metadata['pelvis_path']);frame=env.frames[-1];actual=Rotation.from_quat(np.asarray(frame['robot_link_quaternions_wxyz'][j])[[1,2,3,0]])
            desired=root_reference(min(env.t+env.control_dt,original_t[-1]));angle=actual.inv().apply((desired*actual.inv()).as_rotvec())
            velocity=np.zeros(3) if previous_root is None else actual.inv().apply((actual*previous_root.inv()).as_rotvec()/env.control_dt)
            desired_position=np.asarray([np.interp(env.t+env.control_dt,original_t,original_pelvis[:,k]) for k in range(3)])
            offset_position=actual.inv().apply(desired_position-np.asarray(frame['robot_link_positions_m'][j]));previous_root=actual
            pitch=np.clip(-.6*angle[1]+.08*velocity[1]-.5*offset_position[0],-np.deg2rad(8),np.deg2rad(8))
            roll=np.clip(-.6*angle[0]+.08*velocity[0]+.5*offset_position[1],-np.deg2rad(8),np.deg2rad(8))
            peak_balance_offset=max(peak_balance_offset,float(np.rad2deg(max(abs(pitch),abs(roll)))))
            for side in ['left','right']:
                command[env.joint_names.index(side+'_ankle_pitch_joint')]+=pitch
                command[env.joint_names.index(side+'_ankle_roll_joint')]+=roll
        clipping+=int(np.any(command<env.limits[:,0]) or np.any(command>env.limits[:,1]))
        command=np.clip(command,env.limits[:,0],env.limits[:,1]);env.step(command)
        if len(env.frames)%60==0:print('ROLLOUT_TIME',round(env.t,3),flush=True)
        if root_failed():print('MOBILE_ROOT_TRACKING_ABORT',round(env.t,3),flush=True);break
    trace={'joint_names':env.joint_names,'robot_paths':env.robot_paths,'object_names':env.object_names,'object_paths':env.object_paths,'contact_filter_paths':env.filters,'frames':env.frames}
    (a.output/'source_target_trace.json').write_text(json.dumps(trace)+'\n')
    elapsed=np.asarray([f['t'] for f in env.frames]);actual=np.asarray([f['joint_positions_rad'] for f in env.frames])
    reference_body=np.stack([np.interp(elapsed,original_t,original_q[:,original_names.index(n)]) for n in original_names],axis=1)
    actual_body=actual[:,[env.joint_names.index(n) for n in original_names]]
    upper=[i for i,n in enumerate(original_names) if n.startswith('waist_') or any(v in n for v in ['shoulder','elbow','wrist'])]
    error=np.rad2deg(actual_body[:,upper]-reference_body[:,upper])
    result.update(status='PASS_INTERFACE_CHECK',number=metadata['number'],joint_count=len(env.joint_names),
        scene_sha256=hashlib.sha256((a.scene/metadata['scene']).read_bytes()).hexdigest(),
        action_spec=env.action_spec,control_duration_s=float(elapsed[-1]),reference_duration_s=float(t[-1]),
        duration_ratio=float(elapsed[-1]/t[-1]),upper_body_rmse_deg=float(np.sqrt(np.mean(error**2))),
        full_reference_window=bool(env.t>=float(t[-1])-env.control_dt-1e-8),
        upper_body_within_10deg_percent=float(np.mean(abs(error)<=10)*100),maximum_body_joint_error_deg=float(abs(np.rad2deg(actual_body-reference_body)).max()),
        reset_position_error_m=reset_error,frozen_controls=controls,joint_limit_clip_steps=clipping,
        object_pose_commands_during_episode=0,external_object_forces=0,hand_object_constraints=0,
        source_sha256_before=before,source_sha256_after=hashlib.sha256(source.read_bytes()).hexdigest(),
        root_motion_preserved=False,source_archives_unchanged=True)
    result['object_score']=score(env.spec,env.object_names,env.frames)
    result['task_outcome']=result['object_score']['task_outcome']
    result['bounded_finger_command_offset_max_deg']=a.finger_closure_deg
    result['root_tracking_abort']=bool(root_failed());result['abort_root_error_m']=a.abort_root_error_m
    result['derived_balance_feedback']={'enabled':a.balance_feedback,'command_offset_limit_deg':8.,'maximum_command_offset_deg':peak_balance_offset,'changes_only_ankle_targets':True}
    result['finger_command_variant']={'side':a.closure_side,'ramp_start_s':a.closure_start,'ramp_end_s':a.closure_end,'max_offset_deg':a.finger_closure_deg}
    assert result['source_sha256_before']==result['source_sha256_after']
except Exception:result['error']=traceback.format_exc();print(result['error'],flush=True)
finally:
    (a.output/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    if env is not None:env.close()
    app.close()
print(json.dumps({k:v for k,v in result.items() if k not in ['action_spec','frozen_controls']}),flush=True)
