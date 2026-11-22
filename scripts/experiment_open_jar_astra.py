"""Contact grasp and optional jar/lid thread physics; no hand/object attachments."""
import argparse,hashlib,json,math,os,time,platform,importlib.metadata
from pathlib import Path
from jar_clearance import lid_gap_m
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--scene',default='motion_player/interaction/119_friction_compact_avoid')
p.add_argument('--tag',required=True);p.add_argument('--closure',type=float,default=.08)
p.add_argument('--force',type=float,default=1.);p.add_argument('--duration',type=float,default=4.)
p.add_argument('--hand-material',action='store_true')
p.add_argument('--hz',type=int,default=240)
p.add_argument('--lift',type=float,default=0.)
p.add_argument('--gradient-close',action='store_true')
p.add_argument('--open',action='store_true',help='Scripted joint-only turn, regrasp, and separate; compliant screw acts only between jar and lid')
p.add_argument('--cycles',type=int,default=16)
p.add_argument('--left-force',type=float,default=None);p.add_argument('--left-closure',type=float,default=None)
p.add_argument('--finger-damping',type=float,default=1.)
p.add_argument('--planner-spool',required=True)
args=p.parse_args();folder=ROOT/args.scene;spec=json.loads((folder/'scene.json').read_text())
out=ROOT/'outputs/open_jar_friction'/args.tag;out.mkdir(parents=True,exist_ok=False)
from v2d_astra_policy import JarPlanner
planner=JarPlanner(args.planner_spool)
import osqp
from isaacsim import SimulationApp
gpu=int(os.getenv('ISAAC_GPU_INDEX','1'))
app=SimulationApp({'headless':True,'multi_gpu':False,'active_gpu':gpu,'physics_gpu':gpu,
    'limit_cpu_threads':8,'create_new_stage':False,
    'extra_args':['--/app/vulkan=true','--/renderer/multiGpu/enabled=false','--/renderer/asyncInit=false']})
report={'parameters':vars(args),'physics_validation':'FAIL','hold_pass':False,
        'hand_attachments':0,'gravity_enabled':True,'external_object_forces':0,
        'object_pose_assignments_during_execution':0,
        'scene_sha256':hashlib.sha256((folder/'initial.usda').read_bytes()).hexdigest()}
report['implementation_sha256']={name:hashlib.sha256((ROOT/'scripts'/name).read_bytes()).hexdigest() for name in ['experiment_open_jar_astra.py','v2d_astra_policy.py','interaction_geometry.py','interaction_scoring.py','jar_clearance.py']}
report['runtime']={'host':platform.node(),'isaacsim':importlib.metadata.version('isaacsim'),'gpu_index':gpu,'physics_device':'cpu','physics_hz':args.hz}
try:
    import omni.usd,omni.physx
    from pxr import Usd,UsdPhysics,UsdShade,Sdf
    from isaacsim.core.api import World
    from isaacsim.core.prims import Articulation,RigidPrim
    from isaacsim.core.simulation_manager import SimulationManager
    from interaction_geometry import joint_graph,forward_kinematics,palm_ik,gripper_closure_delta
    SimulationManager.enable_usd_notice_handler(True)
    ctx=omni.usd.get_context();ctx.open_stage(str(folder/'initial.usda'));stage=ctx.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    report['gravity_m_s2']=float(UsdPhysics.Scene(stage.GetPrimAtPath('/World/Physics')).GetGravityMagnitudeAttr().Get())
    if stage.GetPrimAtPath('/World/InitialGrasps'):stage.GetPrimAtPath('/World/InitialGrasps').SetActive(False)
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prim.CreateAttribute('physxRigidBody:solverPositionIterationCount',Sdf.ValueTypeNames.Int).Set(32)
            prim.CreateAttribute('physxRigidBody:solverVelocityIterationCount',Sdf.ValueTypeNames.Int).Set(8)
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.AddAppliedSchema('PhysxArticulationAPI')
            prim.CreateAttribute('physxArticulation:solverPositionIterationCount',Sdf.ValueTypeNames.Int).Set(32)
            prim.CreateAttribute('physxArticulation:solverVelocityIterationCount',Sdf.ValueTypeNames.Int).Set(8)
        if args.hand_material and '_hand/' in str(prim.GetPath()) and prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(UsdShade.Material(stage.GetPrimAtPath('/World/Friction')),UsdShade.Tokens.strongerThanDescendants,'physics')
        if prim.IsA(UsdPhysics.Joint):
            joint=UsdPhysics.Joint(prim)
            assert not any('/World/Objects/' in str(x) for rel in [joint.GetBody0Rel(),joint.GetBody1Rel()] for x in rel.GetTargets()),str(prim.GetPath())
        if prim.IsA(UsdPhysics.RevoluteJoint) and '_hand_' in prim.GetName():
            drive=UsdPhysics.DriveAPI.Get(prim,'angular');drive.GetMaxForceAttr().Set(args.left_force if args.left_force is not None and prim.GetName().startswith('left_') else args.force)
            drive.GetDampingAttr().Set(args.finger_damping)
    for _ in range(8):app.update()
    dt=1/args.hz;stage.GetPrimAtPath('/World/Physics').GetAttribute('physxScene:timeStepsPerSecond').Set(args.hz)
    world=World(physics_dt=dt,rendering_dt=dt,physics_prim_path='/World/Physics',device='cpu')
    robot=world.scene.add(Articulation('/World/Robot',name='robot'))
    hand_paths=[str(x.GetPath()) for x in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')) if x.HasAPI(UsdPhysics.RigidBodyAPI) and '_hand_' in x.GetName()]
    filters=hand_paths+['/World/Supports/table','/World/Objects/jar','/World/Objects/lid']
    bodies={n:world.scene.add(RigidPrim(spec['objects'][n]['path'],name=n,reset_xform_properties=False,
        track_contact_forces=True,contact_filter_prim_paths_expr=filters,max_contact_count=8192)) for n in ['jar','lid']}
    palms={s:world.scene.add(RigidPrim(f'/World/Robot/{s}_hand/{s}_hand_palm_link',name=s+'_palm',reset_xform_properties=False)) for s in ['left','right']}
    world.reset();names=list(robot.dof_names)
    report['actual_inertias_kg_m2']={n:b.get_inertias()[0].tolist() for n,b in bodies.items()}
    q=np.array([[spec['initial_joint_positions_rad'].get(n,0.) for n in names]],dtype=np.float32)
    robot.set_joint_positions(q);robot.set_joint_velocities(np.zeros_like(q))
    target=q.copy()
    for side,sign in [('left',-1),('right',1)]:
        for finger in ['index','middle']:
            for i in [0,1]:target[0,names.index(f'{side}_hand_{finger}_{i}_joint')]+=sign*args.closure
        for i in [1,2]:target[0,names.index(f'{side}_hand_thumb_{i}_joint')]-=sign*args.closure
    if args.gradient_close:
        target=q.copy();deltas={};gradients={}
        offsets=spec['initial_grasp']['grasp_offsets_m']
        for side,obj,axis in [('left','jar',2),('right','lid',1)]:
            if side=='right':axis=spec['initial_grasp'].get('lid_axis_in_hand',axis)
            radius,height=spec['objects'][obj]['size'][0],spec['objects'][obj]['size'][2]/2
            delta,gradient=gripper_closure_delta(stage,dict(zip(names,q[0])),side,np.array(offsets[side]),radius,height,axis,args.left_closure if side=='left' and args.left_closure is not None else args.closure,thumb_terminal=spec['initial_grasp'].get('thumb_contact_link',2) if side=='right' else 2)
            deltas.update(delta);gradients.update(gradient)
        for name,delta in deltas.items():target[0,names.index(name)]+=delta
        if spec['initial_grasp'].get('lid_axis_in_hand')==2:
            for idx,n in enumerate(names):
                if n.startswith('right_hand_middle_'):target[0,idx]=0.
        report['closing_joint_deltas_rad']=deltas;report['contact_gap_gradients_m_per_rad']=gradients
    robot.set_joint_position_targets(target)
    lift_plan=None
    if args.lift:
        graph_data=joint_graph(stage);initial_map=dict(zip(names,q[0]));solved=initial_map.copy()
        palm_pose=forward_kinematics(*graph_data,initial_map)['/World/Robot/right_hand/right_hand_palm_link']
        keys=[]
        for fraction in np.linspace(0,1,41):
            z=args.lift*(fraction*fraction*(3-2*fraction))
            solved,error=palm_ik(stage,solved,'right',palm_pose[:3,3]+[0,0,z],palm_pose[:3,:3],graph_data)
            assert error['position_m']<.003 and error['rotation_rad']<.02,error
            keys.append([solved[n] for n in names])
        lift_plan=np.array(keys);right_indices=[i for i,n in enumerate(names) if n.startswith('right_') and any(k in n for k in ['shoulder','elbow','wrist'])]
    # Initial placement only; gravity is never disabled, and objects are untouched thereafter.
    for n,b in bodies.items():
        b.set_world_poses(np.array([spec['objects'][n]['initial_position']],dtype=np.float32),np.array([[1.,0.,0.,0.]],dtype=np.float32))
        b.set_velocities(np.zeros((1,6),dtype=np.float32))
    sim=omni.physx.get_physx_simulation_interface();trace=[];initial_relative={}
    screw_active=bool(args.open);turn_angle=0.;last_yaw=0.;thread_initial=None;thread_trace=[];previous_thread_pose=None
    if args.open:
        from interaction_scoring import score,signal,circle_overlap
        report['external_object_forces']='equal/opposite jar-lid screw forces only'
        report['controller']='astra_selected_turn_batches_with_existing_joint_only_ik'
        report['astra']={'model':'gpt-6-astra','reasoning_effort':'medium','input':'privileged measured state; no RGB','persona_comparison':False,'scripted_fallback':False}
        turn_batch_remaining=0
        report['thread_rotational_friction_Nm']=.008
        report['thread_tilt_integrator']='implicit spring/damper using reduced cylinder inertia'
        report['thread_friction_integrator']='bounded stopping impulse; includes static resistance to helix backdrive'
        report['thread_velocity_source']='finite difference of measured relative object transforms; avoids articulation solver velocity bias'
        graph_data=joint_graph(stage);initial_map=dict(zip(names,q[0]))
        palm_pose=forward_kinematics(*graph_data,initial_map)['/World/Robot/right_hand/right_hand_palm_link']
        offset=palm_pose[:3,3]-spec['objects']['lid']['initial_position'];base_rot=palm_pose[:3,:3]
        report['ik_initial']={'root':graph_data[0].tolist(),'palm':palm_pose.tolist(),'offset':offset.tolist()}
        right_indices=[i for i,n in enumerate(names) if n.startswith('right_') and any(k in n for k in ['shoulder','elbow','wrist'])]
        finger_indices=[i for i,n in enumerate(names) if n.startswith('right_hand_')]
        finger_open=target.copy()
        for idx in finger_indices:finger_open[0,idx]=q[0,idx]-6*(target[0,idx]-q[0,idx])
        phase_name='settle';phase_start=0.;cycle=0;plan=None;phase_log=[];measured_frames=[]
        initial_measurement=None;separation_reference=None
        def make_plan(a0,a1,travel,zlift=0.,lateral=0.):
            jp,jq=bodies['jar'].get_world_poses();jr=Rotation.from_quat([*jq[0,1:],jq[0,0]])
            solved=dict(zip(names,robot.get_joint_positions()[0]));keys=[]
            for fraction in np.linspace(0,1,21):
                w=fraction*fraction*(3-2*fraction);a=a0+(a1-a0)*w;rz=Rotation.from_rotvec([0,0,a])
                axial=spec['screw']['pitch_m']*(a-a0)/(2*math.pi) if phase_name=='turn' else 0.
                center=jp[0]+jr.apply([0,0,spec['screw']['initial_center_gap_m']+travel+axial+zlift*w])
                # Lateral displacement in the jar frame also clears projected aperture.
                center+=jr.apply([0,lateral*w,0])
                solved,error=palm_ik(stage,solved,'right',center+jr.apply(rz.apply(offset)),jr.as_matrix()@rz.as_matrix()@base_rot,graph_data)
                if error['position_m']>.004 or error['rotation_rad']>.04:raise RuntimeError(('IK phase',phase_name,float(fraction),error,center.tolist(),jp.tolist(),jq.tolist()))
                keys.append([solved[n] for n in names])
            return np.array(keys)
        def measurement(t):
            jp,jq=bodies['jar'].get_world_poses();lp,lq=bodies['lid'].get_world_poses()
            jr=Rotation.from_quat([*jq[0,1:],jq[0,0]]);local=jr.inv().apply(lp[0]-jp[0]);sc=spec['screw']
            area=circle_overlap(sc['jar_radius_m'],sc['lid_radius_m'],np.linalg.norm(local[:2]))
            return {'t':t,'measurements':{'thread_engaged':signal(screw_active,'1'),'lid_gap':signal(lid_gap_m(spec, {'position':jp[0],'quaternion_wxyz':jq[0]}, {'position':lp[0],'quaternion_wxyz':lq[0]}),'m'),
                'aperture_fraction':signal(float(max(0,1-area/(math.pi*sc['jar_radius_m']**2))),'1')}}
    def snapshot(t):
        frame={'t':t,'joint_positions_rad':robot.get_joint_positions()[0].tolist(),'objects':{}}
        for side,n in [('left','jar'),('right','lid')]:
            pos,quat=bodies[n].get_world_poses();pp,pq=palms[side].get_world_poses()
            rot=Rotation.from_quat([*pq[0,1:],pq[0,0]]);objrot=Rotation.from_quat([*quat[0,1:],quat[0,0]])
            relative=rot.inv().apply(pos[0]-pp[0]);relative_rot=rot.inv()*objrot
            if n not in initial_relative:initial_relative[n]=(relative,relative_rot)
            forces=np.asarray(bodies[n].get_contact_force_matrix(dt=dt)[0],float)
            hand_force=sum(float(np.linalg.norm(forces[i])) for i,path in enumerate(hand_paths) if '/'+side+'_hand/' in path)
            velocity=bodies[n].get_velocities()[0]
            frame['objects'][n]={'position':pos[0].tolist(),'quaternion_wxyz':quat[0].tolist(),
                'velocity':velocity.tolist(),'relative_position_m':relative.tolist(),
                'relative_drift_m':float(np.linalg.norm(relative-initial_relative[n][0])),
                'relative_rotation_drift_rad':float((initial_relative[n][1].inv()*relative_rot).magnitude()),
                'hand_contact_N':hand_force,'table_contact_N':float(np.linalg.norm(forces[len(hand_paths)])),
                'all_contact_forces_N':forces.tolist(),'palm_position':pp[0].tolist(),'palm_quaternion_wxyz':pq[0].tolist()}
        return frame
    def decision(boundary,t):
        return planner.decide(boundary,snapshot(t),names,measurement(t)['measurements'],float(turn_angle/(2*math.pi)),t,cycle)
    snapshot(0.)
    for i in range(round(args.duration/dt)):
        t=i*dt
        if args.open:
            jp,jq=bodies['jar'].get_world_poses();lp,lq=bodies['lid'].get_world_poses()
            jr=Rotation.from_quat([*jq[0,1:],jq[0,0]]);lr=Rotation.from_quat([*lq[0,1:],lq[0,0]])
            relative=jr.inv()*lr
            if thread_initial is None:thread_initial=relative
            yaw=(thread_initial.inv()*relative).as_euler('xyz')[2]
            angle_delta=math.atan2(math.sin(yaw-last_yaw),math.cos(yaw-last_yaw));turn_angle+=angle_delta;last_yaw=yaw
            sc=spec['screw'];local=jr.inv().apply(lp[0]-jp[0]);travel=local[2]-sc['initial_center_gap_m'];lead=sc['pitch_m']/(2*math.pi)
            if screw_active:
                if turn_angle>=sc['turns']*2*math.pi and travel>=sc['pitch_m']*sc['turns']-.001:screw_active=False
                else:
                    vel=np.zeros(3) if previous_thread_pose is None else (local-previous_thread_pose[0])/dt
                    force_local=np.array([-sc['radial_stiffness_N_m']*local[0],-sc['radial_stiffness_N_m']*local[1],-sc['stiffness_N_m']*(travel-lead*turn_angle)])-sc['damping_N_s_m']*vel
                    force_local=np.clip(force_local,-sc['force_limit_N'],sc['force_limit_N'])
                    angular=np.zeros(3) if previous_thread_pose is None else (relative*previous_thread_pose[1].inv()).as_rotvec()/dt
                    angular[2]=angle_delta/dt;tilt=(thread_initial.inv()*relative).as_rotvec()
                    lm=spec['objects']['lid']['mass'];jm=spec['objects']['jar']['mass'];lradius=spec['objects']['lid']['size'][0];jradius=spec['objects']['jar']['size'][0]
                    li=lm*(3*lradius**2+spec['objects']['lid']['size'][2]**2)/12
                    ji=jm*(.5*jradius**2+spec['objects']['jar']['size'][2]**2/12)
                    reduced=1/(1/li+1/ji)
                    # Explicit 0.02 Nm s/rad damping was unstable for this light lid
                    # at 480 Hz. Integrate the same spring/damper implicitly.
                    tilt_torque=(-.7*(tilt[:2]+dt*angular[:2])-.02*angular[:2])/(1+.02*dt/reduced+.7*dt*dt/reduced)
                    iz=1/(1/(.5*lm*lradius**2)+1/(jm*jradius**2))
                    helix_torque=-force_local[2]*lead
                    friction_torque=np.clip(-angular[2]*iz/dt-helix_torque,-.008,.008)
                    torque_local=np.r_[tilt_torque,helix_torque+friction_torque]
                    force=jr.apply(force_local);torque=jr.apply(np.clip(torque_local,-sc['torque_limit_Nm'],sc['torque_limit_Nm']))
                    bodies['lid'].apply_forces_and_torques_at_pos(forces=force[None,:],torques=torque[None,:],is_global=True)
                    bodies['jar'].apply_forces_and_torques_at_pos(forces=-force[None,:],torques=-torque[None,:],is_global=True)
            previous_thread_pose=(local.copy(),relative)
            durations={'settle':3.,'turn':2.,'release':.6,'withdraw':1.,'reset':1.5,'approach':1.5,'close':.8,'separate':3.,'hold':2.}
            elapsed=t-phase_start;duration=durations[phase_name]
            if elapsed>=duration:
                if phase_name=='settle':
                    initial_measurement=measurement(t)
                    action=decision('ready',t)
                    if action['skill']=='done':break
                    turn_batch_remaining=action['cycles']
                    phase_name='turn';plan=make_plan(0,1.2,max(0,lead*turn_angle))
                elif phase_name=='turn':
                    if not screw_active:
                        action=decision('thread_released',t)
                        if action['skill']=='done':break
                        phase_name='separate';plan=make_plan(1.2,1.2,max(travel,.012),zlift=.04,lateral=.10)
                    else:phase_name='release'
                elif phase_name=='release':phase_name='withdraw';plan=make_plan(1.2,1.2,max(0,lead*turn_angle),zlift=.06)
                elif phase_name=='withdraw':phase_name='reset';plan=make_plan(1.2,0,max(0,lead*turn_angle)+.06)
                elif phase_name=='reset':phase_name='approach';plan=make_plan(0,0,max(0,lead*turn_angle)+.06,zlift=-.06)
                elif phase_name=='approach':phase_name='close'
                elif phase_name=='close':
                    cycle+=1
                    if cycle>=2 and turn_angle<.5:raise RuntimeError('No retained opening progress after two physical regrasp cycles')
                    if cycle>=args.cycles:break
                    turn_batch_remaining-=1
                    if turn_batch_remaining<=0:
                        action=decision('cycle_complete',t)
                        if action['skill']=='done':break
                        turn_batch_remaining=action['cycles']
                    phase_name='turn';plan=make_plan(0,1.2,max(0,lead*turn_angle))
                elif phase_name=='separate':phase_name='hold'
                else:
                    decision('final_hold',t)
                    break
                phase_start=t;elapsed=0.;duration=durations[phase_name]
                phase_log.append({'t':t,'phase':phase_name,'cycle':cycle,'measured_turns':turn_angle/(2*math.pi),'travel_m':float(travel)})
                print('CONTACT_PHASE',phase_log[-1],flush=True)
            command=target.copy()
            if phase_name in ('release','withdraw','reset','approach'):command[0,finger_indices]=finger_open[0,finger_indices]
            elif phase_name=='close':
                f=min(1,elapsed/.8);command[0,finger_indices]=(finger_open*(1-f)+target*f)[0,finger_indices]
            if plan is not None:
                f=np.clip(elapsed/duration,0,1) if phase_name in ('turn','withdraw','reset','approach','separate') else 1.
                k=min(19,int(f*20));w=f*20-k;command[0,right_indices]=(plan[k]*(1-w)+plan[k+1]*w)[right_indices]
            robot.set_joint_position_targets(command)
        elif lift_plan is not None:
            phase=np.clip((i*dt-3.)/2.,0.,1.);k=min(39,int(phase*40));weight=phase*40-k
            command=target.copy();command[0,right_indices]=(lift_plan[k]*(1-weight)+lift_plan[k+1]*weight)[right_indices]
            robot.set_joint_position_targets(command)
        sim.simulate(dt,i*dt);sim.fetch_results()
        if i%4==3:
            trace.append(snapshot((i+1)*dt))
            if args.open:
                measured_frames.append(measurement((i+1)*dt))
                thread_trace.append({'t':(i+1)*dt,'angle_rad':float(turn_angle),'travel_m':float(travel),'engaged':screw_active,'phase':phase_name,
                    'relative_angular_velocity_rad_s':angular.tolist() if 'angular' in globals() else None,'screw_torque_local_Nm':torque_local.tolist() if 'torque_local' in globals() else None,
                    'screw_force_local_N':force_local.tolist() if 'force_local' in globals() else None})
            if any(not np.isfinite(v['position']+v['velocity']).all() for v in trace[-1]['objects'].values()):raise RuntimeError('Nonfinite state')
    last=[f for f in trace if f['t']>=trace[-1]['t']-.5];tests={}
    for n in bodies:
        tests[n]={'max_relative_drift_m':max(f['objects'][n]['relative_drift_m'] for f in last),
            'max_relative_rotation_rad':max(f['objects'][n]['relative_rotation_drift_rad'] for f in last),
            'max_speed_m_s':max(float(np.linalg.norm(f['objects'][n]['velocity'][:3])) for f in last),
            'min_hand_contact_N':min(f['objects'][n]['hand_contact_N'] for f in last),
            'max_table_contact_N':max(f['objects'][n]['table_contact_N'] for f in last)}
        tests[n]['max_solver_reported_speed_m_s']=tests[n]['max_speed_m_s']
        positions=np.array([f['objects'][n]['position'] for f in last]);sample_times=np.array([f['t'] for f in last])
        tests[n]['max_speed_m_s']=float(np.max(np.linalg.norm(np.diff(positions,axis=0)/np.diff(sample_times)[:,None],axis=1)))
        tests[n]['speed_source']='finite difference of measured world positions; solver velocity retained separately'
        if args.open:
            ref=last[0]['objects'][n];refp=np.array(ref['relative_position_m'])
            def relrot(f):
                o=f['objects'][n];pq=o['palm_quaternion_wxyz'];oq=o['quaternion_wxyz']
                return Rotation.from_quat([*pq[1:],pq[0]]).inv()*Rotation.from_quat([*oq[1:],oq[0]])
            r0=relrot(last[0]);tests[n]['max_relative_drift_m']=max(float(np.linalg.norm(np.array(f['objects'][n]['relative_position_m'])-refp)) for f in last)
            tests[n]['max_relative_rotation_rad']=max(float((r0.inv()*relrot(f)).magnitude()) for f in last)
            tests[n]['reference']='first frame of final hold window; regrasp changes initial object/hand transform'
        v=tests[n];v['pass']=v['max_relative_drift_m']<.02 and v['max_relative_rotation_rad']<.2 and v['max_speed_m_s']<.03 and v['min_hand_contact_N']>.1 and v['max_table_contact_N']<.1
    report.update(physics_validation='PASS',hold_pass=all(t['pass'] for t in tests.values()),tests=tests,
        joint_names=names,contact_filter_paths=filters,actual_duration_s=trace[-1]['t'])
    if args.lift:
        before=min(trace,key=lambda f:abs(f['t']-2.9));after=trace[-1]
        displacement=after['objects']['lid']['position'][2]-before['objects']['lid']['position'][2]
        report['lid_lift_m']=displacement;report['lift_pass']=displacement>args.lift*.8
    if args.open:
        scored,config,data=score(spec,json.loads((folder/'bound_config.json').read_text()),initial_measurement or measurement(0),measured_frames)
        report.update(task_score=scored,measured_turns=float(turn_angle/(2*math.pi)),thread_released=not screw_active,phases=phase_log)
        report['opening_pass']=scored['outcome']=='PASS' and report['hold_pass'] and not screw_active
        for name,value in [('thread.json',thread_trace),('measurements.json',data),('bound_config.json',config)]:
            (out/name).write_text(json.dumps(value,indent=2,allow_nan=False))
    (out/'trace.json').write_text(json.dumps(trace,indent=2,allow_nan=False))
except BaseException:
    import traceback
    report['error']=traceback.format_exc();print(report['error'],flush=True)
    if 'trace' in globals():
        (out/'trace.json').write_text(json.dumps(trace,indent=2,allow_nan=False))
        if trace:report['last_state']=trace[-1]
    if 'thread_trace' in globals():(out/'thread.json').write_text(json.dumps(thread_trace,indent=2,allow_nan=False))
finally:
    report['astra_decisions']=planner.decisions
    planner.close('controller_error' if 'error' in report else 'completed')
    (out/'verification.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print('GRASP_EXPERIMENT',json.dumps(report),flush=True);app.close()
    if 'error' in report:raise SystemExit(1)
