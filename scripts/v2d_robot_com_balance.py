"""Explicit robot-only COM/IMU ankle-control experiment, disabled by default.

Only existing ankle position drives are targeted. No root/object pose, external
force, gain, limit or source reference is edited. Robot mass/COM properties are
read from the live rigid-body view, not inferred from missing USD attributes.
This is an independent controller adapter, never original-motion execution.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


class HandSupportGate:
    """Own-hand load hysteresis:5% body weight on,1% off after0.1s."""
    def __init__(self,mass_kg):
        if not np.isfinite(mass_kg) or mass_kg<=0:raise ValueError('Positive measured robot mass required')
        self.on_N=.05*mass_kg*9.81;self.off_N=.01*mass_kg*9.81
        self.filtered_N=0.;self.active=False;self.clear_s=0.
    def update(self,upward_force_N,dt):
        if not np.isfinite([upward_force_N,dt]).all() or not 0<dt<=.05:raise ValueError('Finite force and physical substep required')
        self.filtered_N+=(1-np.exp(-dt/.05))*(max(0.,upward_force_N)-self.filtered_N)
        if not self.active and self.filtered_N>=self.on_N:self.active=True;self.clear_s=0.
        elif self.active:
            self.clear_s=self.clear_s+dt if self.filtered_N<=self.off_N else 0.
            if self.clear_s>=.1:self.active=False;self.clear_s=0.
        return self.active


def net_hand_load(forces,hand_indices):
    f=np.asarray(forces,float)
    if f.ndim!=2 or f.shape[1]!=3 or not np.isfinite(f).all() or not hand_indices:raise ValueError('Complete robot contact sensor vectors required')
    return float(np.linalg.norm(f[hand_indices].sum(axis=0)))


def runtime_mass_vector(values,body_count):
    masses=np.asarray(values,float)
    if masses.shape==(body_count,1):masses=masses[:,0]
    if masses.shape!=(body_count,):raise ValueError('Runtime must supply exactly one mass per body')
    return masses


def runtime_local_com(values,body_count):
    local=np.asarray(values,float)
    if local.shape==(body_count,1,3):local=local[:,0,:]
    if local.shape!=(body_count,3):raise ValueError('Runtime must supply exactly one local3D COM per body')
    return local


def center_of_mass(positions,quaternions,masses,local_com):
    p=np.asarray(positions,float);q=np.asarray(quaternions,float);m=np.asarray(masses,float);local=np.asarray(local_com,float)
    if m.ndim!=1 or not len(m) or p.shape!=(len(m),3) or q.shape!=(len(m),4) or local.shape!=p.shape:
        raise ValueError('Complete same-order rigid-body mass/COM/pose arrays required')
    if not all(np.isfinite(a).all() for a in (p,q,m,local)) or np.any(m<=0):raise ValueError('Finite positive runtime masses required')
    if np.any(abs(np.linalg.norm(q,axis=-1)-1)>1e-3):raise ValueError('Unit body orientations required')
    world=p+Rotation.from_quat(q[:,[1,2,3,0]]).apply(local)
    return (world*m[:,None]).sum(axis=0)/m.sum()


def ankle_targets(angles,omega,error,velocity,height,gain,velocity_gain,imu_sign=1.):
    values=[*angles,*omega,*error,*velocity,height,gain,velocity_gain]
    if not np.isfinite(values).all() or height<=.15 or not 0<=gain<=8 or not 0<=velocity_gain<=2 or imu_sign not in (-1.,0.,1.):
        raise ValueError('Controller outside declared domain')
    correction=(gain*np.asarray(error)+velocity_gain*np.asarray(velocity))/height
    # Forward COM error needs positive ankle pitch; left COM error negative roll.
    raw=np.array([imu_sign*(1.25*angles[1]+.2*omega[1])+correction[0],
                  imu_sign*(1.25*angles[0]+.2*omega[0])-correction[1]])
    return np.clip(raw,-.35,.35)


def install(core,c,gain,velocity_gain=.4,imu_sign=1.,hand_support_gate=False):
    if not 0<=gain<=8 or not 0<=velocity_gain<=2 or imu_sign not in (-1.,0.,1.):raise ValueError('Invalid opt-in controller gains')
    if gain==0:velocity_gain=0.
    if c.get('robot_com_adapter_installed'):raise ValueError('Controller already installed')
    paths=list(c['body_paths']);indices=[paths.index(p) for p in c['robot_paths']]
    raw_masses=np.asarray(c['bodies'].get_masses(),float)
    masses=runtime_mass_vector(raw_masses,len(paths))[indices].copy()
    local_all,_=c['bodies'].get_coms();local=runtime_local_com(local_all,len(paths))[indices].copy()
    feet=[paths.index('/World/Robot/'+s+'_ankle_roll_link') for s in ('left','right')]
    def relative(row):
        com=center_of_mass(row['body_position_m'][indices],row['body_quaternion_wxyz'][indices],masses,local)
        foot=np.asarray(row['body_position_m'])[feet].mean(axis=0)
        return c['heading'].inv().apply(com-foot)
    reference=relative(c['trace'][-1]);height=float(reference[2])
    if height<=.15:raise ValueError('COM initialization is outside upright domain')
    props=c['out']/'runtime_robot_mass_properties.private.json'
    props.write_text(json.dumps({'body_paths':c['robot_paths'],'masses_kg':masses.tolist(),'local_COM_m':local.tolist()},indent=2)+'\n')
    original_caps=np.asarray(c['robot'].get_joint_max_velocities()).copy()
    original_efforts=np.asarray(c['robot'].get_max_efforts()).copy()
    previous_error=np.zeros(2);samples=[]
    gate=HandSupportGate(float(masses.sum())) if hand_support_gate else None
    hand_indices=[i for i,path in enumerate(c['robot_paths']) if '_hand/' in path]
    def advance(ctx,seconds,target):
        nonlocal previous_error
        if ctx is not c:raise ValueError('Controller cannot serve another scene')
        robot,world=c['robot'],c['world'];start=c['target'].copy();dt=c.get('physics_dt',1/240);count=round(seconds/dt)
        for k in range(count):
            command=start+(target-start)*((k+1)/count)
            root_q=np.asarray(robot.get_world_poses()[1])[0]
            angles=(c['heading'].inv()*Rotation.from_quat(root_q[[1,2,3,0]])).as_euler('xyz')
            omega=c['heading'].inv().apply(np.asarray(robot.get_velocities())[0,3:])
            error=relative(c['trace'][-1])[:2]-reference[:2];velocity=(error-previous_error)/dt
            upward=0.;gated=False
            if gate:
                forces=np.asarray(c['environment_view'].get_net_contact_forces(dt=dt))
                if forces.shape!=(len(c['robot_paths']),3):raise ValueError('Unexpected robot contact sensor shape')
                upward=net_hand_load(forces,hand_indices);gated=gate.update(upward,dt)
            effective_sign=0. if gated else imu_sign
            residual=ankle_targets(angles,omega,error,velocity,height,gain,velocity_gain,effective_sign);previous_error=error.copy()
            for value,kind in zip(residual,('pitch','roll')):
                for side in ('left','right'):
                    i=c['names'].index(side+'_ankle_'+kind+'_joint');desired=np.clip(c['home'][i]+value,*c['limits'][i])
                    command[i]=c['previous_command'][i]+np.clip(desired-c['previous_command'][i],-2*dt,2*dt)
            before=world.current_time;robot.set_joint_position_targets(command[None,:]);world.step(render=False)
            assert abs(world.current_time-before-dt)<1e-7
            c['time_s']=float(world.current_time);c['previous_command']=command.copy();c.get('record_fn',core.record)(c,command)
            samples.append((c['time_s'],*error,*residual,upward,gate.filtered_N if gate else 0.,float(gated)))
        c['target']=target.copy()
    c['robot_com_adapter_installed']=True;core.advance=advance
    receipt={'schema':'b07_robot_only_com_ankle_adapter.v2','gain':gain,'velocity_gain':velocity_gain,'imu_feedback_sign':imu_sign,'robot_com_used_for_control':gain>0,'robot_body_count':len(indices),
        'runtime_robot_mass_kg':float(masses.sum()),'reference_com_height_above_ankles_m':height,
        'runtime_api_masses_shape':list(raw_masses.shape),'runtime_api_local_com_shape':list(np.asarray(local_all).shape),
        'runtime_mass_properties_sha256':hashlib.sha256(props.read_bytes()).hexdigest(),'adapter_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'uses_object_or_goal_state':False,'external_forces_or_pose_commands':False,'source_motion_loaded':False,
        'hand_support_gating':hand_support_gate,'uses_own_robot_net_contact_force_sensor':hand_support_gate,
        'gate_on_N':gate.on_N if gate else None,'gate_off_N':gate.off_N if gate else None,
        'gate_semantics':'Magnitude of vector-summed own-hand net contact forces,all world directions;opposed grasp normals cancel. Entry5% measured robot Earth weight;exit1%,50ms filter/100ms release dwell. No scene object identity or success.' if gate else None,
        'existing_035rad_residual_and2rad_s_command_caps_preserved':True,'controller_is_original_baseline':False}
    def finish():
        assert np.array_equal(original_caps,c['robot'].get_joint_max_velocities())
        assert np.array_equal(original_efforts,c['robot'].get_max_efforts())
        path=c['out']/'robot_com_balance.private.npz';np.savez_compressed(path,values=np.asarray(samples),columns=np.array(['time_s','com_error_forward_m','com_error_left_m','ankle_pitch_residual_rad','ankle_roll_residual_rad','net_hand_contact_load_N','filtered_hand_force_N','imu_suppressed_for_hand_support']))
        return {**receipt,'adapter_steps':len(samples),'hand_support_gated_steps':sum(bool(s[-1]) for s in samples),'feedback_trace_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'runtime_effort_and_speed_caps_unchanged':True}
    return receipt,finish
