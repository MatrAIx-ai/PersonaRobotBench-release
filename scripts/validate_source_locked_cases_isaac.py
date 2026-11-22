"""Exact archived pose/clock validation; dynamic-prop contact diagnostics.

Kinematic source replay is NOT autonomous execution or a benchmark PASS.
The only robot commands are poses supplied by the immutable source archive.
"""
import argparse, hashlib, json, os, traceback, time
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser();p.add_argument('--scenes',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--numbers',type=int,nargs='+');p.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--no-action',action='store_true');p.add_argument('--abort-on-drop',action='store_true',help='Search only: stop failed candidates early; never award success to a truncated replay');p.add_argument('--legacy-warmup',action='store_true',help='Historical diagnostic only: World.reset advances unrecorded physics before t=0');p.add_argument('--skip-render',action='store_true');p.add_argument('--substep-interpolation',action='store_true',help='Explicit derived physics sampling; original native poses/timestamps remain exact');p.add_argument('--physics-dt',type=float,help='Numerical convergence diagnostic; must still land at each original timestamp');a=p.parse_args()
if a.physics_dt is not None:assert 0<a.physics_dt<=1/120
a.output.mkdir(parents=True,exist_ok=True)
import osqp
from isaacsim import SimulationApp
gpu=int(os.environ.get('ISAAC_GPU_INDEX','1'))
app=SimulationApp({'headless':True,'width':640,'height':480,'renderer':'RaytracedLighting','multi_gpu':False,'active_gpu':gpu,'physics_gpu':gpu,'limit_cpu_threads':8,'create_new_stage':False,
 'extra_args':['--/app/vulkan=true','--/renderer/multiGpu/enabled=false','--/renderer/asyncInit=false']})
import omni.usd, omni.timeline, omni.physx
from pxr import Usd,UsdGeom,UsdPhysics,Gf
from isaacsim.core.api import World
from isaacsim.core.prims import RigidPrim
from isaacsim.core.simulation_manager import SimulationManager
SimulationManager.enable_usd_notice_handler(True)
from omni.kit.viewport.utility import get_active_viewport,capture_viewport_to_file
from PIL import Image
import asyncio
import sys
ROOT=a.project_root.resolve(strict=True)
sys.path.insert(0,str(ROOT/'scripts'))
from source_pose_sampling import between_positions,between_quaternions

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
implementation_paths=[ROOT/'scripts'/name for name in ['validate_source_locked_cases_isaac.py','source_pose_sampling.py','source_object_conditions.py','object_state_conditions.py']]
implementation_hashes={path.name:sha(path) for path in implementation_paths if path.exists()}
def matrices(pos,quats):
    from scipy.spatial.transform import Rotation
    out=np.zeros((*pos.shape[:-1],4,4));out[...,:3,:3]=Rotation.from_quat(quats[..., [1,2,3,0]].reshape(-1,4)).as_matrix().reshape(*pos.shape[:-1],3,3)
    out[...,:3,3]=pos;out[...,3,3]=1;return out

async def capture(viewport,path):
    await viewport.wait_for_rendered_frames(4)
    item=capture_viewport_to_file(viewport,str(path));await item.wait_for_result(completion_frames=4)

results=[]
for row in json.loads((a.scenes/'scene_index.json').read_text()):
    number=row['number']
    if a.numbers and number not in a.numbers:continue
    case_id=row.get('case_id',str(number));out=a.output/case_id;out.mkdir(parents=True,exist_ok=True)
    report={'number':number,'scope':'EXACT_SOURCE_KINEMATIC_CONTACT_DIAGNOSTIC','task_outcome':'NOT_EVALUABLE','autonomous_success_validated':False,'implementation_sha256':implementation_hashes}
    world=None
    try:
        case=json.loads((Path(row['scene']).parent/'case.json').read_text());physics_dt=a.physics_dt or case.get('physics_dt_recommended_s') or (1/240 if number in [120,159] else 1/120);assert 0<physics_dt<=1/120;report['case_id']=case_id;report['motion_sha256_before']=sha(case['motion_path']);assert report['motion_sha256_before']==case['motion_sha256']
        with np.load(case['motion_path'],allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
        times=arrays['target_times_seconds'];assert times.tolist()==case['source_timestamps_s']
        context=omni.usd.get_context();context.open_stage(row['scene']);stage=context.get_stage();stage.SetEditTarget(stage.GetSessionLayer())
        timeline=omni.timeline.get_timeline_interface();timeline.stop()
        for _ in range(20):app.update()
        # Validate every supplied actor/link at every source timestamp before
        # enabling physics. This includes fingers when actually observed.
        error=0.;checks=0
        paths=[];positions=[];quaternions=[]
        for actor in case['actors']:
            expected=matrices(arrays[actor+'_positions_m'],arrays[actor+'_quaternions_wxyz'])
            for k,name in enumerate(arrays[actor+'_link_names'].tolist()):
                path=case['actor_prim_paths'][actor][name];xf=UsdGeom.Xformable(stage.GetPrimAtPath(path))
                for frame,t in enumerate(times):
                    actual=np.asarray(xf.ComputeLocalToWorldTransform(Usd.TimeCode(float(t*case['fps'])))).T
                    error=max(error,float(np.max(np.abs(actual-expected[frame,k]))));checks+=1
                paths.append(path);positions.append(arrays[actor+'_positions_m'][:,k]);quaternions.append(arrays[actor+'_quaternions_wxyz'][:,k])
        assert error<1e-6,f'Source pose readback error {error}'
        report.update(source_animation_readback='PASS',all_link_frame_checks=checks,maximum_matrix_error=error,frames=len(times),source_clock_unchanged=True)
        # Render exact source snapshots before physics changes its own session.
        viewport=get_active_viewport();viewport.camera_path='/World/Camera';viewport.resolution=(640,480)
        for frame in ([] if a.skip_render else sorted(set([0,len(times)//2,len(times)-1]))):
            timeline.set_current_time(float(times[frame]))
            for _ in range(6):app.update()
            task=asyncio.ensure_future(capture(viewport,out/f'frame_{frame:04d}.png'))
            deadline=time.monotonic()+60
            while not task.done() and time.monotonic()<deadline:app.update()
            assert task.done(),'Capture timeout'
            task.result()
            while not (out/f'frame_{frame:04d}.png').exists() and time.monotonic()<deadline:app.update();time.sleep(.01)
            rgb=np.asarray(Image.open(out/f'frame_{frame:04d}.png').convert('RGB'));assert rgb.std()>1,'Blank render'
        report['render_verification']='SKIPPED' if a.skip_render else 'PASS'
        report['enabled_source_colliders']={actor:sum(prim.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()!=False for prim in stage.Traverse() if '/Actors/'+actor+'/' in str(prim.GetPath())) for actor in case['actors']}
        report['source_contact_capability']=all(count>0 for count in report['enabled_source_colliders'].values())
        if not report['source_contact_capability']:
            raise ValueError('Source colliders are disabled; refusing an interaction score from display-only geometry')
        # Kinematic collision bodies use the archived morphology and existing
        # source collision geometry. No Dex3 retarget or inferred finger curl.
        timeline.stop()
        for prim in list(stage.Traverse()):
            if prim.IsA(UsdPhysics.Joint):prim.SetActive(False)
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
        pos=np.stack(positions,axis=1);quat=np.stack(quaternions,axis=1)
        for index,path in enumerate(paths):
            prim=stage.GetPrimAtPath(path);xf=UsdGeom.Xformable(prim)
            xf.ClearXformOpOrder();xf.AddTranslateOp().Set(Gf.Vec3d(*pos[0,index]));q0=quat[0,index]
            xf.AddOrientOp().Set(Gf.Quatf(float(q0[0]),Gf.Vec3f(*q0[1:])));xf.SetResetXformStack(True)
            api=UsdPhysics.RigidBodyAPI.Apply(prim);api.CreateRigidBodyEnabledAttr(True);api.CreateKinematicEnabledAttr(True)
        prop_paths=[]
        for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/SourceSceneCandidate/Objects')):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                api=UsdPhysics.RigidBodyAPI(prim);api.CreateRigidBodyEnabledAttr(True);api.CreateKinematicEnabledAttr(False);prop_paths.append(str(prim.GetPath()))
        assert prop_paths,'No rigid task props'
        world=World(physics_dt=1/120,rendering_dt=1/120,physics_prim_path='/World/Physics',stage_units_in_meters=1,device='cpu')
        water=number in [120,159]
        if water:
            import carb
            from omni.physx.bindings import _physx
            carb.settings.get_settings().set_bool(_physx.SETTING_UPDATE_PARTICLES_TO_USD,True)
            carb.settings.get_settings().set_bool(_physx.SETTING_UPDATE_TO_USD,True)
            world.get_physics_context().enable_gpu_dynamics(True);world.get_physics_context().set_broadphase_type('GPU')
        actor=world.scene.add(RigidPrim(paths,name='source_kinematics',reset_xform_properties=False))
        filters=[path for actor_name in ['left','right'] if actor_name in case['actors'] for path in case['actor_prim_paths'][actor_name].values()]
        filter_roles=['hand']*len(filters)
        if not filters:
            filters=[case['actor_prim_paths']['g1'][side+'_wrist_yaw_link'] for side in ['left','right']]
            filter_roles=['hand']*len(filters)
        hand_filter_count=len(filters)
        g1_filter_indices={}
        for name,path in case['actor_prim_paths']['g1'].items():
            if path in filters:g1_filter_indices[name]=filters.index(path)
            else:g1_filter_indices[name]=len(filters);filters.append(path);filter_roles.append('g1_body:'+name)
        wrist_filter_indices=[g1_filter_indices[side+'_wrist_yaw_link'] for side in ['left','right']]
        robot_filter_indices=[i for i,role in enumerate(filter_roles) if role=='hand' or role.startswith('g1_body:')]
        legacy_path=ROOT/f'motion_player/interaction/{number}/scene.json'
        scene_spec=case.get('object_scene_spec') or (json.loads(legacy_path.read_text()) if legacy_path.exists() else {})
        support_filters={}
        for name,support in scene_spec.get('supports',{}).items():
            path=support['path'].replace('/World/','/World/SourceSceneCandidate/',1)
            if stage.GetPrimAtPath(path):
                support_filters[name]=[]
                # A static Xform is not a PhysX shape filter. Enumerate its
                # actual collider paths so positive support is measured.
                for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
                    if prim.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()!=False:
                        support_filters[name].append(len(filters));filters.append(str(prim.GetPath()));filter_roles.append('support:'+name)
        head_filters=[str(prim.GetPath()) for prim in stage.Traverse() if '/Actors/g1/' in str(prim.GetPath()) and 'head_link' in str(prim.GetPath()) and prim.HasAPI(UsdPhysics.CollisionAPI)]
        for path in head_filters:filters.append(path);filter_roles.append('head')
        props=world.scene.add(RigidPrim(prop_paths,name='dynamic_props',reset_xform_properties=False,track_contact_forces=True,contact_filter_prim_paths_expr=[filters for _ in prop_paths],max_contact_count=65536))
        expected_prop_positions=np.array([np.asarray(UsdGeom.XformCache(Usd.TimeCode(0)).GetLocalToWorldTransform(stage.GetPrimAtPath(path))).T[:3,3] for path in prop_paths])
        authored_particles=np.asarray(UsdGeom.Points(stage.GetPrimAtPath('/World/MaterialParticles')).GetPointsAttr().Get()).copy() if water else None
        if a.legacy_warmup:world.reset()
        else:
            # Isaac's World.reset performs warm-up simulation steps. A narrow
            # preloaded grasp can already slip before the recorded t=0. Load
            # physics and initialize the tensor views without advancing time.
            import omni.physics.tensors
            SimulationManager.enable_warm_start_callback(False);SimulationManager.enable_post_warm_start_callback(False)
            import carb
            carb.settings.get_settings().set_bool('/app/player/playSimulations',False)
            timeline.set_auto_update(False);timeline.play();app.update();timeline.pause();app.update()
            interface=omni.physx.get_physx_interface();interface.force_load_physics_from_usd();interface.start_simulation()
            physics_view=omni.physics.tensors.create_simulation_view('numpy',stage_id=context.get_stage_id());physics_view.set_subspace_roots('/')
            # Isaac 5.1 RigidPrim.initialize ignores its supplied-view argument
            # and resolves through SimulationManager; register the loaded view
            # without invoking the manager's two warm-up integration steps.
            SimulationManager._physics_sim_view=physics_view;SimulationManager._simulation_view_created=True;SimulationManager._warmup_needed=False
            actor.initialize(physics_view);props.initialize(physics_view)
            props._contact_view.initialize(physics_view)
            assert not timeline.is_stopped(),'Contact sensors require a started, paused timeline'
        report['source_initialization']='Original frame-zero poses authored before PhysX cooking/reset; no zero-origin assembly or initial teleport'
        actor.set_world_poses(pos[0],quat[0])
        indices=np.arange(len(paths),dtype=np.uint32)
        def target_pose(position,quaternion):
            values=np.c_[position,quaternion[:,1:],quaternion[:,0]].astype(np.float32)
            actor._physics_view.set_kinematic_targets(values,indices)
        target_pose(pos[0],quat[0])
        initial_p,initial_q=props.get_world_poses();trace=[];max_readback_error=0.;steps=0;max_physics_error=0.;max_quaternion_error=0.
        report['unrecorded_warmup_steps']=a.legacy_warmup
        report['initial_prop_position_error_m']=float(np.max(abs(initial_p-expected_prop_positions)))
        report['initial_prop_speed_max']=float(np.max(abs(props.get_velocities())))
        if not a.legacy_warmup:
            assert report['initial_prop_position_error_m']<1e-6,'Initialization moved the props before t=0'
            assert report['initial_prop_speed_max']<1e-7,'Initialization generated velocity before t=0'
            if water:assert np.array_equal(authored_particles,np.asarray(UsdGeom.Points(stage.GetPrimAtPath('/World/MaterialParticles')).GetPointsAttr().Get())),'Initialization advanced water before t=0'
        sim=omni.physx.get_physx_simulation_interface();clock=0.;contact_trace=[]
        startup_contacts=[]
        water_trace={k:[] for k in ['time','particle_positions','pitcher_position','pitcher_quaternion_wxyz','cup_position','cup_quaternion_wxyz','cup_linear_velocity']}
        early_drop=False
        if water:
            from scipy.spatial.transform import Rotation
            grasp_hand=Rotation.from_quat(arrays['right_quaternions_wxyz'][:,0,[1,2,3,0]]);grasp_relative=grasp_hand*grasp_hand[0].inv();grasp_root=arrays['right_positions_m'][:,0]
            pi=next(i for i,path in enumerate(prop_paths) if path.endswith('/pitcher'))
        # Sampling is explicit: native held poses by default, or the user's
        # authorized linear/SLERP physics interpolation. Native anchors and
        # duration are unchanged in either mode; no added action phase.
        for frame,t in enumerate(times):
            command_frame=0 if a.no_action else frame
            actual,_=actor.get_world_poses();max_readback_error=max(max_readback_error,float(np.max(abs(actual-pos[command_frame]))))
            pnow,qnow=props.get_world_poses();vel=props.get_velocities()
            trace.append({'t':float(t),'positions_m':pnow.tolist(),'quaternions_wxyz':qnow.tolist(),'velocities':vel.tolist()})
            if steps:
                forces=np.asarray(props.get_contact_force_matrix(dt=dt))
                by_actor={};offset=0
                for actor_name in ['left','right']:
                    count=len(case['actor_prim_paths'].get(actor_name,{}))
                    if count:by_actor[actor_name]=np.linalg.norm(forces[:,offset:offset+count,:],axis=-1).sum(axis=-1).tolist()
                    offset+=count
                if not by_actor and case['actors']==['g1']:
                    by_actor={side:np.linalg.norm(forces[:,i,:],axis=-1).tolist() for i,side in enumerate(['left','right'])}
                contact_trace.append({'t':float(t),'hand_contact_force_N':np.linalg.norm(forces[:,:hand_filter_count,:],axis=-1).sum(axis=-1).tolist(),'hand_contact_by_actor_N':by_actor,
                    'g1_wrist_contact_force_N':np.linalg.norm(forces[:,wrist_filter_indices,:],axis=-1).sum(axis=-1).tolist(),
                    'robot_contact_force_N':np.linalg.norm(forces[:,robot_filter_indices,:],axis=-1).sum(axis=-1).tolist(),
                    'head_contact_force_N':np.linalg.norm(forces[:,[i for i,r in enumerate(filter_roles) if r=='head'],:],axis=-1).sum(axis=-1).tolist(),
                    'support_contact_force_N':{name:np.linalg.norm(forces[:,indices,:],axis=-1).sum(axis=-1).tolist() for name,indices in support_filters.items()}})
            if water:
                pi=next(i for i,path in enumerate(prop_paths) if path.endswith('/pitcher'));ci=next(i for i,path in enumerate(prop_paths) if path.endswith('/receiving_cup'))
                values=dict(time=float(t),particle_positions=np.asarray(UsdGeom.Points(stage.GetPrimAtPath('/World/MaterialParticles')).GetPointsAttr().Get()).copy(),
                            pitcher_position=pnow[pi],pitcher_quaternion_wxyz=qnow[pi],cup_position=pnow[ci],cup_quaternion_wxyz=qnow[ci],cup_linear_velocity=vel[ci,:3])
                for k,v in values.items():water_trace[k].append(v)
                if a.abort_on_drop and not a.no_action:
                    expected_object=grasp_root[frame]+grasp_relative[frame].apply(initial_p[pi]-grasp_root[0])
                    if np.linalg.norm(pnow[pi]-expected_object)>.15:
                        early_drop=True;break
            if frame+1<len(times):
                remaining=float(times[frame+1]-t)
                interval=remaining
                while remaining>1e-10:
                    dt=min(physics_dt,remaining)
                    # Held source poses until the boundary step. The PhysX
                    # kinematic target arrives at the NEXT supplied pose at its
                    # exact original timestamp; no added/interpolated samples.
                    target_frame=0 if a.no_action else frame+1 if remaining<=dt+1e-10 else frame
                    if a.substep_interpolation and not a.no_action:
                        fraction=min(1.,(interval-remaining+dt)/interval)
                        expected_p=between_positions(pos[frame],pos[frame+1],fraction)
                        expected_q=between_quaternions(quat[frame],quat[frame+1],fraction)
                    else:expected_p=pos[target_frame];expected_q=quat[target_frame]
                    target_pose(expected_p,expected_q);sim.simulate(dt,clock);sim.fetch_results();clock+=dt;steps+=1;remaining-=dt
                    if steps<=24:
                        force,point,normal,distance,count,start=map(np.asarray,props.get_contact_force_data(dt=dt))
                        pairs=[]
                        for prop_index,filter_index in zip(*np.where(count>0)):
                            begin=int(start[prop_index,filter_index]);end=begin+int(count[prop_index,filter_index])
                            pairs.append({'prop':prop_paths[prop_index],'filter':filters[filter_index],'normal_force_N':force[begin:end].reshape(-1).tolist(),'point_m':point[begin:end].tolist(),'normal':normal[begin:end].tolist(),'separation_m':distance[begin:end].reshape(-1).tolist()})
                        startup_contacts.append({'t':clock,'pairs':pairs,'prop_velocities':props.get_velocities().tolist()})
                    observed,observed_q=actor.get_world_poses()
                    physical_error=float(np.max(abs(observed-expected_p)));max_physics_error=max(max_physics_error,physical_error)
                    quaternion_error=float(np.max(1-abs(np.sum(observed_q*expected_q,axis=-1))));max_quaternion_error=max(max_quaternion_error,quaternion_error)
                    if physical_error>1e-5:
                        report['source_after_physics_max_position_error_m']=physical_error
                        raise ValueError(f'Source kinematic poses changed during physics: {physical_error:.6f} m')
                    if quaternion_error>1e-5:raise ValueError(f'Source rotations changed during physics: {quaternion_error}')
        assert max_readback_error<1e-5,f'Kinematic command mismatch: {max_readback_error}'
        report.update(physics_steps=steps,physics_dt_max_s=physics_dt,physics_elapsed_s=float(trace[-1]['t']-times[0]),source_frames_executed=len(trace),full_source_clip_completed=len(trace)==len(times),early_grasp_drop=early_drop,source_command_readback='PASS',source_command_max_position_error_m=max_readback_error,
                      source_motion_driver='frozen original first frame control' if a.no_action else 'position linear / quaternion SLERP within original intervals' if a.substep_interpolation else 'native held keyframes with PhysX boundary targets arriving at original timestamps',
                      substep_interpolation=a.substep_interpolation,native_pose_anchors_unchanged=True,source_after_physics_max_position_error_m=max_physics_error,source_after_physics_max_quaternion_dot_error=max_quaternion_error,
                      dynamic_prop_paths=prop_paths,initial_object_positions_m=initial_p.tolist(),final_object_positions_m=trace[-1]['positions_m'],
                      object_displacement_m=np.linalg.norm(np.array(trace[-1]['positions_m'])-initial_p,axis=1).tolist(),
                      physical_diagnostic='COMPLETED',missing_observed_fingers=case['actors']==['g1'],
                      limitations=['Kinematic archive playback; not a dynamically controlled policy.','Existing source collision geometry only; no synthesized finger trajectories.','Scene fit and initial held-object pose are authoring hypotheses; no observed source object trajectory is available.','Physical jar thread engagement remains unavailable. Headphone seating uses authored ear annotations on the native head frame.'])
        (out/'object_trace.json').write_text(json.dumps({'paths':prop_paths,'frames':trace}),encoding='utf-8')
        (out/'contact_trace.json').write_text(json.dumps({'paths':prop_paths,'frames':contact_trace}),encoding='utf-8')
        (out/'startup_contacts.json').write_text(json.dumps(startup_contacts),encoding='utf-8')
        report['contact_filter_roles']=filter_roles
        report['no_action_control']=a.no_action
        report['hand_contact_observed']=any(max(f['hand_contact_force_N'],default=0)>.05 for f in contact_trace)
        report['robot_contact_observed']=any(max(f['robot_contact_force_N'],default=0)>.05 for f in contact_trace)
        report['wrist_contact_observed']=any(max(f['g1_wrist_contact_force_N'],default=0)>.05 for f in contact_trace)
        if water:
            from pour_water_scoring import score
            measured={k:np.asarray(v) for k,v in water_trace.items()};measured['particle_ids']=np.arange(measured['particle_positions'].shape[1])
            np.savez_compressed(out/'water_trace.npz',**measured)
            model=case.get('water_measurement') or json.loads((ROOT/'motion_player/task_models/groups/pour_water/water_measurement.json').read_text())
            binding=json.loads((ROOT/f'motion_player/task_models/groups/pour_water/object_success_{number}.json').read_text())
            report['object_condition_diagnostic']={'task_outcome':'FAIL','failed_checks':['early_grasp_drop'],'scope':'Necessary grasp condition failed; truncated search trial, water task not scored'} if early_drop else score(measured,binding,model,'synthetic_fixture',0)
        else:
            legacy=ROOT/f'motion_player/interaction/{number}/scene.json'
            if legacy.exists():
                spec=json.loads(legacy.read_text());shift=np.asarray(case['scene_only_translation_m'])
                if spec.get('goals'):
                    from object_state_conditions import violation
                    hold=spec['config']['time_window_rules']['hold_s'];final=[f for f in trace if f['t']>=times[-1]-hold-1e-9]
                    checks=[]
                    for name,goal in spec['goals'].items():
                        idx=next(i for i,path in enumerate(prop_paths) if path.endswith('/'+name))
                        region=json.loads(json.dumps(spec['regions'][goal['final_region']]))
                        if 'frame_origin' in region:region['frame_origin']=(np.asarray(region['frame_origin'])+shift).tolist()
                        else:
                            for bound in ['min','max']:region[bound]=(np.asarray(region[bound])+shift).tolist()
                        distances=[];speeds=[]
                        for f in final:
                            state={'position':f['positions_m'][idx],'quaternion_wxyz':f['quaternions_wxyz'][idx]}
                            distances.append(violation(spec['objects'][name],state,region));speeds.append(float(np.linalg.norm(f['velocities'][idx][:3])))
                        tolerance=spec['config']['task_rules'].get('object_state',{}).get('region_tolerance_m',.002)
                        max_speed=spec['config']['task_rules'].get('max_speed_m_s',.05)
                        checks.append({'object':name,'maximum_final_corner_violation_m':max(distances),'region_tolerance_m':tolerance,'maximum_final_speed_m_s':max(speeds),'max_speed_m_s':max_speed,'passed':max(distances)<=tolerance and max(speeds)<=max_speed})
                    report['object_condition_diagnostic']={'task_outcome':'FAIL' if any(not c['passed'] for c in checks) else 'NOT_EVALUABLE',
                        'checks':checks,'hold_s':hold,'scope':'Necessary object-region/rest conditions only; support/grasp and other task-specific conditions not established.'}
            if scene_spec:
                from source_object_conditions import score_source_objects
                report['object_condition_diagnostic']=score_source_objects(scene_spec,case,{'paths':prop_paths,'frames':trace},{'paths':prop_paths,'frames':contact_trace},arrays)
        report['motion_sha256_after']=sha(case['motion_path']);assert report['motion_sha256_after']==report['motion_sha256_before']
    except Exception as exc:
        report['error']=str(exc);report['traceback']=traceback.format_exc()
    finally:
        if 'case' in locals() and case.get('number')==number:
            report['motion_sha256_after']=sha(case['motion_path'])
            report['source_file_unchanged']=report['motion_sha256_after']==report.get('motion_sha256_before')
        report['implementation_files_unchanged']=all(sha(path)==implementation_hashes[path.name] for path in implementation_paths if path.name in implementation_hashes)
        if world is not None:
            try:world.stop();World.clear_instance()
            except Exception:pass
        (out/'validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8');results.append(report)
        (a.output/'summary.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
        print('SOURCE_CASE_RESULT',number,'native_poses='+str(report.get('source_animation_readback')),'render='+str(report.get('render_verification')),'physics='+str(report.get('physical_diagnostic')),'object_conditions='+str(report.get('object_condition_diagnostic',{}).get('task_outcome')),'autonomous_policy=NOT_VALIDATED',report.get('error',''),flush=True)
app.close()
