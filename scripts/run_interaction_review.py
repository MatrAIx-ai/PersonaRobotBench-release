"""Execute joint targets in PhysX, export measurements, tune upstream rules live.

Only robot joint targets and the explicit screw forces are applied after reset.
Objects are not teleported or given reference trajectories during execution.
Canonical open-jar clip 119 has explicit initial breakable pregrasp joints;
contact-only experiments use experiment_open_jar.py and separate scene variants.
"""
import argparse
import json
import math
import os
import hashlib
from pathlib import Path
from jar_clearance import lid_gap_m
import sys
import time
import numpy as np
from scipy.spatial.transform import Rotation
from interaction_scoring import ROOT,bound_config,circle_overlap,score,signal,initial_readiness


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--number',type=int,required=True)
    parser.add_argument('--steps',type=int,default=0);parser.add_argument('--headless',action='store_true')
    parser.add_argument('--batch',action='store_true',help='Exit after one physical execution instead of waiting for review')
    parser.add_argument('--no-action',action='store_true',help='Hold initial joint targets for a gravity/settling baseline')
    parser.add_argument('--verify-ui',action='store_true',help='Exercise charts, isolated save, recorded scrubbing and exit')
    parser.add_argument('--manual',action='store_true',help='Physical joint sliders instead of source targets; human-operated calibration, up to 120 simulated seconds')
    parser.add_argument('--scene',help='Explicit authored variant directory relative to project')
    args=parser.parse_args()
    folder=ROOT/args.scene if args.scene else ROOT/'motion_player/interaction'/f'{args.number:03d}'
    spec=json.loads((folder/'scene.json').read_text(encoding='utf-8'))
    packet=json.loads((folder/'criteria.json').read_text(encoding='utf-8'))
    # Refresh normal per-clip overrides each time, rather than freezing build-time values.
    from motion_criteria import show_criteria
    index=json.loads((ROOT/'motion_player/index.json').read_text(encoding='utf-8'))
    packet=json.loads(show_criteria(index['samples'][args.number-1],folder).read_text(encoding='utf-8'))
    raw=np.load(folder/'motion.npz',allow_pickle=False)
    arrays={k:raw[k] for k in raw.files};times=arrays['target_times_seconds'];times=times-times[0]
    suffix='_ui' if args.verify_ui else '_baseline' if args.no_action else '_manual' if args.manual else ''
    out=ROOT/'outputs/interaction_review'/(f'{args.number:03d}'+suffix);out.mkdir(parents=True,exist_ok=True)
    import osqp
    from isaacsim import SimulationApp
    shared=globals().get('_shared_simulation_app')
    app=shared or SimulationApp({'headless':args.headless,'width':1440,'height':900,'renderer':'RaytracedLighting',
        'active_gpu':int(os.environ.get('ISAAC_GPU_INDEX','0')),'physics_gpu':int(os.environ.get('ISAAC_GPU_INDEX','0')),
        'multi_gpu':False,'limit_cpu_threads':8,'create_new_stage':False,
        'extra_args':['--/app/vulkan='+('false' if sys.platform=='win32' else 'true'),'--/renderer/multiGpu/enabled=false','--/renderer/asyncInit=false']})
    report={'number':args.number,'scope':'AUTHORED_SCENE_ADAPTATION','physics_validation':'FAIL','task_outcome':'NOT_EVALUABLE'}
    import platform,importlib.metadata
    report['runtime']={'host':platform.node(),'platform':platform.platform(),'isaacsim':importlib.metadata.version('isaacsim')}
    report['scene_sha256']=hashlib.sha256((folder/'initial.usda').read_bytes()).hexdigest()
    report['implementation_sha256']={name:hashlib.sha256((ROOT/'scripts'/name).read_bytes()).hexdigest() for name in ('run_interaction_review.py','interaction_scoring.py','interaction_metric_plots.py')}
    panel=None;plots=None;joint_models={};joint_window=None
    playback={'paused':False,'finished':False,'replaying':False,'started':0.}
    try:
        import omni.usd,omni.timeline
        from pxr import Usd,UsdGeom,UsdPhysics,Gf
        from interaction_geometry import region_local
        from isaacsim.core.api import World
        from isaacsim.core.prims import RigidPrim,Articulation
        from isaacsim.core.simulation_manager import SimulationManager
        SimulationManager.enable_usd_notice_handler(True)
        context=omni.usd.get_context();context.open_stage(str(folder/'initial.usda'))
        stage=context.get_stage();stage.SetEditTarget(stage.GetSessionLayer())
        for _ in range(8):app.update()
        world=World(physics_dt=spec['physics_dt'],rendering_dt=spec['physics_dt'],physics_prim_path='/World/Physics',stage_units_in_meters=1,device='cpu')
        world.set_simulation_dt(physics_dt=spec['physics_dt'],rendering_dt=spec['physics_dt'])
        robot=world.scene.add(Articulation('/World/Robot',name='robot'))
        support_names=list(spec['supports']);filters=[spec['supports'][n]['path'] for n in support_names]
        if 'headphone' in spec:filters.append('/World/HeadProxy')
        hand_paths=[str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')) if p.HasAPI(UsdPhysics.RigidBodyAPI) and '_hand_' in p.GetName()]
        filters.extend(hand_paths)
        bodies={n:world.scene.add(RigidPrim(c['path'],name=n,reset_xform_properties=False,track_contact_forces=True,
                   contact_filter_prim_paths_expr=filters,max_contact_count=16384)) for n,c in spec['objects'].items()}
        head=world.scene.add(RigidPrim('/World/HeadProxy',name='head',reset_xform_properties=False)) if 'headphone' in spec else None
        palms={side:world.scene.add(RigidPrim(f'/World/Robot/{side}_hand/{side}_hand_palm_link',name=side+'_palm',reset_xform_properties=False)) for side in ('left','right')} if 'initial_grasp' in spec else {}
        robot_bodies=[str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        fixture_paths={n:spec['supports'][n]['path'] for n in support_names}
        if spec.get('cutting_board'):fixture_paths['board_counter']=spec['cutting_board']['counter_path']
        if spec.get('storage'):fixture_paths['cupboard_door']=spec['storage']['door_path']
        report['monitored_furniture']=fixture_paths
        furniture_contacts=world.scene.add(RigidPrim(robot_bodies,name='robot_furniture_contacts',reset_xform_properties=False,
            track_contact_forces=True,contact_filter_prim_paths_expr=[list(fixture_paths.values()) for _ in robot_bodies],max_contact_count=16384))
        world.reset()
        world.set_simulation_dt(physics_dt=spec['physics_dt'],rendering_dt=spec['physics_dt'])
        joint_names=list(robot.dof_names);source_names=arrays['joint_names'].tolist()
        mapping=[(joint_names.index(n),source_names.index(n)) for n in source_names if n in joint_names]
        if len(mapping)!=29:raise RuntimeError(f'Expected 29 mapped body joints; got {len(mapping)}')
        q=np.zeros((1,len(joint_names)),dtype=np.float32)
        for dest,source in mapping:q[0,dest]=arrays['joint_positions_rad'][0,source]
        for name,value in spec.get('initial_joint_positions_rad',{}).items():
            if name in joint_names:q[0,joint_names.index(name)]=value
        robot.set_joint_positions(q);robot.set_joint_velocities(np.zeros_like(q));robot.set_joint_position_targets(q)
        friction_initialization=spec.get('initial_grasp',{}).get('kind')=='physical_friction_grasp'
        if friction_initialization:
            for side,sign in [('left',-1),('right',1)]:
                for finger in ('index','middle'):
                    q[0,joint_names.index(f'{side}_hand_{finger}_0_joint')]+=sign*.04
                q[0,joint_names.index(f'{side}_hand_thumb_1_joint')]+=-sign*.04
                q[0,joint_names.index(f'{side}_hand_thumb_2_joint')]+=-sign*.02
            robot.set_joint_position_targets(q)
            for obj in bodies.values():obj.disable_gravities()
        last_command=q[0].copy()
        duration=float(times[-1]);dt=spec['physics_dt'];steps=args.steps or math.ceil((120. if args.manual else duration+1.)/dt)
        # Isaac 4.5 core's scene registry can return its 60 Hz fallback for an
        # already-authored scene. Step the same public PhysX interface used by
        # PhysicsContext explicitly; measure the callback dt rather than trusting
        # that fallback or the wall clock. Rendering never advances physics.
        import omni.physx
        sim=omni.physx.get_physx_simulation_interface()
        clock={'t':0.,'steps':0,'last_dt':None}
        def on_physics_step(observed_dt):
            clock['t']+=float(observed_dt);clock['steps']+=1;clock['last_dt']=float(observed_dt)
        step_subscription=omni.physx.get_physx_interface().subscribe_physics_step_events(on_physics_step)
        def advance():
            before=clock['t'];sim.simulate(dt,before);sim.fetch_results()
            if abs(clock['t']-before-dt)>1e-7:raise RuntimeError('PhysX callback clock disagrees with commanded step')
        for _ in range(round(.5/dt)):advance()
        initial_adjustments=0
        if friction_initialization:
            pp,pq=palms['left'].get_world_poses();pr=Rotation.from_quat([*pq[0,1:],pq[0,0]])
            pos=pp[0]+pr.apply([.12,-.065,0.])
            for name,offset in [('jar',0.),('lid',spec['screw']['initial_center_gap_m'])]:
                bodies[name].set_world_poses(np.array([pos+[0,0,offset]],dtype=np.float32),np.array([[1.,0.,0.,0.]],dtype=np.float32))
                bodies[name].set_velocities(np.zeros((1,6),dtype=np.float32));bodies[name].enable_gravities()
            initial_adjustments=1
            for _ in range(round(1./dt)):advance()
        elif 'initial_grasp' in spec:
            for _ in range(round(.5/dt)):advance()
        if head and spec['task_group']=='headphone_take_off':
            # Initialization only: seat the headphone on the settled, measured
            # physical head pose rather than the source skeleton's approximate
            # frame. No re-centering occurs after the episode clock starts.
            hp,hq=head.get_world_poses();rotation=Rotation.from_quat([*hq[0,1:],hq[0,0]])
            bodies['headphone'].set_world_poses(np.array([hp[0]+rotation.apply([0,0,.003])],dtype=np.float32),hq.copy())
            bodies['headphone'].set_velocities(np.zeros((1,6),dtype=np.float32));initial_adjustments=1
            for _ in range(round(.5/dt)):advance()
        start_sim_time=clock['t'];start_steps=clock['steps']
        frames=[];pose_trace=[];torque_trace=[];screw_active=True;last_yaw=0.;turn_angle=0.;initial_relative=None
        last_sample=None
        def sample(t):
            state={};measure={};all_valid=True
            for name,obj in bodies.items():
                pos,quat=obj.get_world_poses();p=np.asarray(pos[0],float);qr=np.asarray(quat[0],float)
                velocity=np.asarray(obj.get_velocities()[0],float)
                force=np.asarray(obj.get_contact_force_matrix(dt=dt)[0],float)
                if not np.isfinite(np.concatenate([p,qr,velocity,force.ravel()])).all():raise RuntimeError('Nonfinite physical state')
                state[name]={'position':p.tolist(),'quaternion_wxyz':qr.tolist(),'velocity':velocity.tolist(),'contact_forces_N':force.tolist()}
            if spec['goals']:
                inventory={}
                for name,goal in spec['goals'].items():
                    s=state[name];cfg=spec['objects'][name];p=np.array(s['position']);qr=s['quaternion_wxyz']
                    rotation=Rotation.from_quat([*qr[1:],qr[0]])
                    size=cfg['size'];half=np.array(size)/2 if cfg['kind']=='box' else np.array([size[0],size[0],size[2]/2])
                    if 'measurement_bounds_local' in cfg:
                        bounds=cfg['measurement_bounds_local'];lo=bounds['min'];hi=bounds['max']
                        vertices=np.array([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])
                    elif cfg['kind']=='box':
                        vertices=np.array([[x,y,z] for x in (-half[0],half[0]) for y in (-half[1],half[1]) for z in (-half[2],half[2])])
                    else:
                        vertices=np.array([[half[0]*math.cos(a),half[0]*math.sin(a),z] for a in np.linspace(0,2*math.pi,128,endpoint=False) for z in (-half[2],half[2])])
                    corners=rotation.apply(vertices)+p
                    lower,upper=corners.min(0),corners.max(0);region='outside';containment=0.
                    for label,bounds in spec['regions'].items():
                        local_corners=region_local(corners,bounds);local_lo=local_corners.min(0);local_hi=local_corners.max(0)
                        span=np.maximum(0,np.minimum(local_hi,bounds['max'])-np.maximum(local_lo,bounds['min']))
                        fraction=float(np.prod(span)/max(1e-12,np.prod(local_hi-local_lo)))
                        if fraction>containment:containment=fraction;region=label
                    forces=np.array(s['contact_forces_N']);magnitudes=np.linalg.norm(forces,axis=-1)
                    support='none';area=0.;known=True
                    if support_names and max(magnitudes[:len(support_names)],default=0)>.01:
                        j=int(np.argmax(magnitudes[:len(support_names)]));support=support_names[j]
                        normal=rotation.apply([0,0,1]);upright=abs(normal[2])>.999
                        surface=spec['supports'][support];bounds=spec['regions'][support]
                        touching=abs(lower[2]-surface['top'])<.005
                        if upright and touching and surface.get('geometry')!='wire_rack':
                            # Ideal rigid planar contact footprint, gated by measured PhysX support force.
                            local_corners=region_local(corners,bounds)
                            inside=np.all(local_corners[:,:2]>=np.asarray(bounds['min'][:2])) and np.all(local_corners[:,:2]<=np.asarray(bounds['max'][:2]))
                            if inside:area=float(size[0]*size[1] if cfg['kind']=='box' else math.pi*size[0]**2)
                            else:known=False
                        else:known=False
                    hand_start=len(support_names)+(1 if head else 0)
                    hand_force=float(np.sum(magnitudes[hand_start:]));held='robot_hand' if hand_force>.05 else 'none'
                    if held!='none':known=False # Sparse point contacts do not determine curved hand contact area.
                    all_valid &= known
                    inventory[name]={'class_id':goal['class_id'],'region_id':region,'contained_fraction':containment,
                        'support_id':support,'contact_area_m2':area,'held_by':held,'control_force_n':hand_force,
                        'speed_m_s':float(np.linalg.norm(s['velocity'][:3]))}
                measure['inventory']=signal(inventory,'1',all_valid)
                if 'residue' in spec:
                    board=spec['regions']['board'];inside=[];area=0.
                    for name,s in state.items():
                        p=region_local(np.asarray(s['position']),board)
                        if all(board['min'][i]<=p[i]<=board['max'][i] for i in range(3)):
                            if name.startswith('crumb_'):area+=math.pi*spec['residue']['radius_m']**2
                            elif name in inventory:inside.append(name)
                    measure['board_occupants']=signal(inside,'1')
                    if spec.get('cutting_board'):
                        from residue_projection import residue_fraction
                        residue=residue_fraction(spec,state)
                    else:
                        boardarea=np.prod(np.array(board['max'][:2])-board['min'][:2]);residue=float(min(1,area/boardarea))
                    measure['residue_fraction']=signal(residue,'1')
            elif 'headphone' in spec:
                hp,hq=head.get_world_poses();hrot=Rotation.from_quat([*hq[0,1:],hq[0,0]])
                s=state['headphone'];qr=s['quaternion_wxyz'];rot=Rotation.from_quat([*qr[1:],qr[0]])
                targets=hrot.apply(spec['headphone']['ear_targets_local'])+hp[0]
                cups=rot.apply(spec['headphone']['earcups_local'])+s['position']
                magnitudes=np.linalg.norm(np.array(s['contact_forces_N']),axis=-1)
                measure['earcup_distances']=signal(np.linalg.norm(cups-targets,axis=-1).tolist(),'m')
                measure['head_support_force']=signal(float(magnitudes[len(support_names)]),'N')
                measure['hand_support_force']=signal(float(np.sum(magnitudes[len(support_names)+1:])),'N')
            else:
                jar,lid=state['jar'],state['lid'];delta=np.array(lid['position'])-jar['position']
                qr=jar['quaternion_wxyz'];jrot=Rotation.from_quat([*qr[1:],qr[0]]);local=jrot.inv().apply(delta)
                gap=lid_gap_m(spec,jar,lid)
                obstruction=circle_overlap(spec['screw']['jar_radius_m'],spec['screw']['lid_radius_m'],float(np.linalg.norm(local[:2])))
                aperture=max(0,1-obstruction/(math.pi*spec['screw']['jar_radius_m']**2))
                measure={'thread_engaged':signal(bool(screw_active),'1'),'lid_gap':signal(max(0,gap),'m'),'aperture_fraction':signal(aperture,'1')}
            item={'t':t,'objects':state,'robot_joint_positions_rad':robot.get_joint_positions()[0].tolist(),
                  'commanded_joint_positions_rad':last_command.tolist()}
            if head:
                hp,hq=head.get_world_poses();item['head']={'position':hp[0].tolist(),'quaternion_wxyz':hq[0].tolist()}
            pose_trace.append(item)
            return {'t':float(t),'measurements':measure}
        # Initial state is sampled before the first action, with measured support force zero if not settled yet.
        initial=sample(0.)
        furniture_force=np.asarray(furniture_contacts.get_contact_force_matrix(dt=dt),float)
        report['initial_robot_furniture_contact_N']=float(np.linalg.norm(furniture_force,axis=-1).sum())
        report['initial_furniture_clearance']=spec.get('initial_furniture_clearance',{})
        if 'initial_grasp' in spec:
            tests={}
            for side,name in [('left','jar'),('right','lid')]:
                state=pose_trace[-1]['objects'][name]
                forces=np.array(state['contact_forces_N'])
                indices=[len(support_names)+i for i,p in enumerate(hand_paths) if '/'+side+'_hand/' in p]
                contact=sum(float(np.linalg.norm(forces[i])) for i in indices)
                support_contact=sum(float(np.linalg.norm(f)) for f in forces[:len(support_names)])
                drift=float(np.linalg.norm(np.array(state['position'])-spec['objects'][name]['initial_position']))
                speed=float(np.linalg.norm(state['velocity'][:3]))
                pp,pq=palms[side].get_world_poses()
                tests[side]={'object':name,'hand_contact_force_N':contact,'translation_drift_m':drift,'speed_m_s':speed,
                             'table_support_force_N':support_contact,
                             'actual_palm_position_m':pp[0].tolist(),'actual_palm_quaternion_wxyz':pq[0].tolist(),
                             'pass':bool((contact>.1 or not friction_initialization) and support_contact<.1 and drift<.025 and speed<.05)}
            report['initial_grasp_validation']={'settle_s':1.,'gravity_enabled':True,'attachment_joints':not friction_initialization,
                                                'kind':spec['initial_grasp']['kind'],'friction_grasp_verified':False,
                                                'tests':tests,'pass':all(t['pass'] for t in tests.values())}
        if not args.headless or args.verify_ui:
            from omni.kit.viewport.utility import get_active_viewport
            viewport=get_active_viewport();viewport.camera_path='/World/Camera';viewport.resolution=(800,600)
            from isaac_threshold_overlay import ThresholdOverlay
            def pause_playback():playback.update(paused=True,replaying=False)
            def play_playback():
                if playback['finished']:playback.update(replaying=True,started=time.monotonic())
                else:playback['paused']=False
            panel=ThresholdOverlay(stage,omni.timeline.get_timeline_interface(),packet,{},controls={'pause':pause_playback,'play':play_playback})
            panel.evidence_label.text='Physical G1 joint-target execution; dynamic objects. Adapted scene, not source reconstruction.'
            from interaction_metric_plots import MetricPlots
            plots=MetricPlots(panel,spec)
            if args.manual:
                import omni.ui as ui
                joint_window=ui.Window('Manual physical robot control',width=360,height=560,position_x=20,position_y=40)
                limits={}
                for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')):
                    if prim.IsA(UsdPhysics.RevoluteJoint):
                        joint=UsdPhysics.RevoluteJoint(prim)
                        low=joint.GetLowerLimitAttr().Get();high=joint.GetUpperLimitAttr().Get()
                        limits[prim.GetName()]=(math.radians(-180 if low is None else low),math.radians(180 if high is None else high))
                with joint_window.frame:
                    with ui.ScrollingFrame():
                        with ui.VStack(height=0,spacing=4):
                            ui.Label('HUMAN-OPERATED CALIBRATION\nPause, edit joint targets, then Play. Save & Next finishes recording. Objects remain fully dynamic.',word_wrap=True,height=85)
                            for i,name in enumerate(joint_names):
                                model=ui.SimpleFloatModel(float(q[0,i]));joint_models[name]=model
                                low,high=limits.get(name,(-math.pi,math.pi))
                                low=max(-math.pi,low);high=min(math.pi,high)
                                ui.Label(name+' (rad)',height=22)
                                with ui.HStack(height=24):
                                    ui.FloatSlider(model=model,min=low,max=high,width=245)
                                    ui.FloatField(model=model,width=85)
        def configuration():
            if panel:
                from threshold_review import effective_config
                return effective_config(panel.row,panel.body()['changes'])
            return packet['record']['config']
        for step in range(steps):
            while panel and playback['paused'] and app.is_running() and not panel.finished:
                world.pause();app.update();panel.update()
                if frames:
                    result,_,_=score(spec,configuration(),initial,frames,panel.review_window)
                    panel.outcome_label.text='Adapted task: '+result['outcome']
                    plots.update(frames,configuration(),panel.review_window)
                time.sleep(.02)
            if not world.is_playing():world.play()
            if not app.is_running() or (panel and panel.finished):break
            t=clock['t']-start_sim_time;targets=np.array(q,copy=True)
            if args.manual:
                targets[0]=[joint_models[n].get_value_as_float() for n in joint_names] if joint_models else targets[0]
            elif not args.no_action:
                for dest,source in mapping:
                    if joint_names[dest] in spec.get('locked_joint_names',[]):continue
                    targets[0,dest]=np.interp(min(t,duration),times,arrays['joint_positions_rad'][:,source])
                    if 'initial_grasp' in spec:targets[0,dest]+=q[0,dest]-arrays['joint_positions_rad'][0,source]
            # Explicit EE conversion: infer curl from observed Sharpa segment angles, never invent NTU fingers.
            for side in ('left','right'):
                if args.no_action or args.manual or 'initial_grasp' in spec:continue
                if side+'_positions_m' not in arrays:continue
                hand_names=arrays[side+'_link_names'].tolist();frame=int(min(np.searchsorted(times,t),len(times)-1))
                points=arrays[side+'_positions_m'][frame]
                for finger in ('thumb','index','middle'):
                    chain=[side+'_'+finger+'_'+suffix for suffix in (('MC','PP','fingertip') if finger=='thumb' else ('PP','MP','fingertip'))]
                    if not all(n in hand_names for n in chain):continue
                    a,b,c=[points[hand_names.index(n)] for n in chain];u=b-a;v=c-b
                    curl=math.acos(float(np.clip(np.dot(u,v)/max(1e-12,np.linalg.norm(u)*np.linalg.norm(v)),-1,1)))
                    for name in joint_names:
                        if name.startswith(side+'_hand_'+finger):
                            sign=-1 if side=='left' else 1;value=sign*min(1.15,curl)
                            if finger=='thumb':
                                value=(.4 if name.endswith('_0_joint') else -sign*.45 if name.endswith('_1_joint') else -sign*1.1)*min(1,curl/1.15)
                            targets[0,joint_names.index(name)]=value
            if not np.isfinite(targets).all():raise ValueError('Robot joint target is not finite')
            last_command=targets[0].copy();robot.set_joint_position_targets(targets)
            for side,path in zip(('left','right'),spec.get('initial_grasp',{}).get('joint_paths',[])):
                finger_open=sum(abs(float(targets[0,joint_names.index(f'{side}_hand_{finger}_{i}_joint')])) for finger in ('index','middle') for i in (0,1))<.20
                if finger_open:UsdPhysics.Joint(stage.GetPrimAtPath(path)).GetJointEnabledAttr().Set(False)
            if 'screw' in spec and screw_active:
                jpos,jquat=bodies['jar'].get_world_poses();lpos,lquat=bodies['lid'].get_world_poses()
                jr=Rotation.from_quat([*jquat[0,1:],jquat[0,0]]);lr=Rotation.from_quat([*lquat[0,1:],lquat[0,0]])
                relative=jr.inv()*lr
                if initial_relative is None:initial_relative=relative
                yaw=(initial_relative.inv()*relative).as_euler('xyz')[2]
                turn_angle += math.atan2(math.sin(yaw-last_yaw),math.cos(yaw-last_yaw));last_yaw=yaw
                delta=jr.inv().apply(lpos[0]-jpos[0]);sc=spec['screw'];travel=delta[2]-sc['initial_center_gap_m'];lead=sc['pitch_m']/(2*math.pi)
                if turn_angle>=sc['turns']*2*math.pi and travel>=sc['pitch_m']*sc['turns']-.001:screw_active=False
                else:
                    error=travel-lead*turn_angle;vel=jr.inv().apply(bodies['lid'].get_velocities()[0,:3]-bodies['jar'].get_velocities()[0,:3])
                    local_force=np.array([-sc['radial_stiffness_N_m']*delta[0],-sc['radial_stiffness_N_m']*delta[1],-sc['stiffness_N_m']*error])-sc['damping_N_s_m']*vel
                    local_force=np.clip(local_force,-sc['force_limit_N'],sc['force_limit_N']);force=jr.apply(local_force)
                    tilt=(initial_relative.inv()*relative).as_rotvec()
                    angular_velocity=jr.inv().apply(bodies['lid'].get_velocities()[0,3:]-bodies['jar'].get_velocities()[0,3:])
                    local_torque=np.array([-.7*tilt[0]-.02*angular_velocity[0],-.7*tilt[1]-.02*angular_velocity[1],-local_force[2]*lead])
                    torque=jr.apply(np.clip(local_torque,-sc['torque_limit_Nm'],sc['torque_limit_Nm']))
                    bodies['lid'].apply_forces_and_torques_at_pos(forces=force[None,:],torques=torque[None,:],is_global=True)
                    bodies['jar'].apply_forces_and_torques_at_pos(forces=-force[None,:],torques=-torque[None,:],is_global=True)
                    torque_trace.append({'t':t,'relative_angle_rad':turn_angle,'helical_error_m':float(error),'force_N':force.tolist()})
            advance()
            if not args.headless and step%4==0:world.render()
            if step%4==3:
                frames.append(sample(clock['t']-start_sim_time))
                if panel:
                    omni.timeline.get_timeline_interface().set_current_time(frames[-1]['t'])
                    result,_,_=score(spec,configuration(),initial,frames,panel.review_window)
                    panel.outcome_label.text='Adapted task: '+result['outcome']
                    panel.measurement_label.text=json.dumps({k:v['value'] for k,v in frames[-1]['measurements'].items() if k!='inventory'}) if not spec['goals'] else 'Objects: '+str(len(spec['goals']))+' | support, containment, speed measured'
                    panel.update()
                    plots.update(frames,configuration(),panel.review_window)
        def export():
            result,config,data=score(spec,configuration(),initial,frames,panel.review_window if panel else None)
            ready,issues=initial_readiness(spec,config,initial)
            if 'initial_grasp' in spec and not report['initial_grasp_validation']['pass']:
                ready=False;issues.append('Initial held-object state did not pass gravity-hold stability checks')
            if spec.get('initial_furniture_clearance',{}).get('tabletop_and_legs_hits'):
                ready=False;issues.append('Initial robot / furniture clearance failed')
            if report['initial_robot_furniture_contact_N']>.1:
                ready=False;issues.append('Measured initial robot / furniture contact exceeds 0.1 N')
            hand_start=len(support_names)+(1 if head else 0)
            hand_contact=max((float(np.linalg.norm(np.array(s['contact_forces_N'])[hand_start:],axis=-1).sum()) for f in pose_trace for s in f['objects'].values()),default=0.)
            report.update(physics_validation='PASS',task_outcome=result['outcome'],joint_count=len(joint_names),joint_names=joint_names,mapped_body_joints=len(mapping),
                          physics_steps=clock['steps']-start_steps,object_count=len(bodies),contact_observations=sum(any(np.linalg.norm(np.array(s['contact_forces_N']),axis=-1)>.01) for f in pose_trace for s in f['objects'].values()),
                          physics_elapsed_s=float(clock['t']-start_sim_time),physics_dt_s=clock['last_dt'],clock_source='physx_step_callback',
                          review_next=bool(panel and panel.finished),
                          control='human_operated_joint_targets' if args.manual else 'physical_articulation_joint_targets',object_pose_assignments_during_measured_execution=0,
                          initial_scene_pose_adjustments=initial_adjustments,
                          assisted_hand_attachments=len(spec.get('initial_grasp',{}).get('joint_paths',[])),score=result,assumptions=spec['assumptions'])
            report.update(initial_scene_ready=bool(ready),initial_scene_issues=issues,max_observed_hand_contact_force_N=hand_contact,
                          no_action_baseline=args.no_action,manipulation_success=bool(result['outcome']=='PASS' and ready and hand_contact>.05 and not args.no_action and not spec.get('initial_grasp',{}).get('joint_paths')),
                          autonomous_policy_success_claimed=False)
            report['human_operated_calibration']=args.manual
            report['max_joint_tracking_error_rad']=max(float(np.max(np.abs(np.array(p['robot_joint_positions_rad'])-p['commanded_joint_positions_rad']))) for p in pose_trace)
            report['task_reachability']='NOT_VALIDATED_BY_A_SUCCESSFUL_POLICY'
            for name,value in [('measurements.json',data),('bound_config.json',config),('trace.json',{'initial':initial,'frames':frames,'poses':pose_trace,'screw':torque_trace}),('verification.json',report)]:
                (out/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        export()
        if panel and args.verify_ui:
            import tempfile
            import threshold_review
            hold=panel.models['time_window_rules.hold_s'];original_hold=hold.get_value_as_float()
            hold.set_value(duration+10)
            plots.update(frames,configuration(),panel.review_window)
            test,_,_=score(spec,configuration(),initial,frames)
            assert test['outcome']=='NOT_EVALUABLE','Longer-than-recorded hold must be unavailable'
            previous_out=threshold_review.OUT
            with tempfile.TemporaryDirectory(prefix='interaction-ui-') as temp:
                try:
                    threshold_review.OUT=Path(temp)
                    panel.save()
                    assert packet['sample'] in threshold_review.read_overrides()['samples']
                finally:threshold_review.OUT=previous_out
            hold.set_value(original_hold)
            report['native_ui_validation']={'charts':len(plots.rows),'threshold_rescore':'PASS','isolated_save':'PASS','production_overrides_modified':False}
            report['native_ui_validation']['threshold_controls']=len(panel.models)
            report['native_ui_validation']['manual_joint_controls']=len(joint_models)
        if panel and (not args.batch or args.verify_ui):
            world.pause();playback['finished']=True
            panel.evidence_label.text='RECORDED PHYSICAL EXECUTION. Physics paused. Play replays measured states; moving thresholds re-scores the same recorded episode.'
            import omni.ui as ui
            scrub_window=ui.Window('Recorded execution time',width=600,height=100,position_x=20,position_y=700)
            scrub=ui.SimpleFloatModel(pose_trace[-1]['t'])
            with scrub_window.frame:
                with ui.VStack():
                    ui.Label('Recorded physical states only. No new execution during scrubbing.',height=25)
                    ui.FloatSlider(model=scrub,min=0,max=pose_trace[-1]['t'],height=30)
            last_view=-1
            review_updates=0
            while app.is_running() and not panel.finished:
                world.pause()
                if playback['replaying']:
                    elapsed=time.monotonic()-playback['started'];scrub.set_value(min(elapsed,pose_trace[-1]['t']))
                    if elapsed>=pose_trace[-1]['t']:playback['replaying']=False
                idx=int(np.argmin(np.abs(np.array([p['t'] for p in pose_trace])-scrub.get_value_as_float())))
                if idx!=last_view:
                    item=pose_trace[idx]
                    robot.set_joint_positions(np.array([item['robot_joint_positions_rad']],dtype=np.float32))
                    for name,obj in bodies.items():
                        s=item['objects'][name];obj.set_world_poses(np.array([s['position']],dtype=np.float32),np.array([s['quaternion_wxyz']],dtype=np.float32))
                    # HeadProxy is a fixed articulation link: robot joint-state
                    # replay positions it through FK. PhysX rejects independent
                    # rigid-body pose writes to this non-root link.
                    omni.timeline.get_timeline_interface().set_current_time(item['t']);last_view=idx
                app.update();panel.update();plots.update(frames,configuration(),panel.review_window)
                result,_,_=score(spec,configuration(),initial,frames,panel.review_window)
                panel.outcome_label.text='Adapted task: '+result['outcome']
                checks=result['checks'] or result.get('partial_checks',[])
                panel.measurement_label.text=('PARTIAL CHECKS; full outcome unavailable\n' if not result['checks'] and checks else '')+'\n'.join(('PASS ' if c['passed'] else 'FAIL ')+c['name'] for c in checks) or result.get('reason','')
                time.sleep(.02)
                if args.verify_ui:
                    review_updates+=1
                    scrub.set_value(pose_trace[-1]['t']*(review_updates%3)/2)
                    if review_updates>=6:
                        if not args.headless:
                            from PIL import ImageGrab
                            ImageGrab.grab().save(out/'native_ui.png')
                            report['native_ui_validation']['screenshot']='native_ui.png'
                        else:
                            report['native_ui_validation']['screen_layout']='NOT_VISUALLY_VERIFIED: headless widget/API test'
                        report['native_ui_validation']['recorded_scrub']='PASS'
                        panel.finished=True
            export()
    except BaseException:
        import traceback
        report['error']=traceback.format_exc();print(report['error'],flush=True)
        (out/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    finally:
        if shared:
            from isaacsim.core.api import World
            World.clear_instance()
            import omni.usd
            omni.usd.get_context().close_stage()
        else:app.close()


if __name__=='__main__':main()
