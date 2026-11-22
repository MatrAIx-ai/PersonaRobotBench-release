"""Real PhysX table acquisition and transfer; objects receive no commands/forces."""
import argparse,json,os,hashlib,platform,importlib.metadata,traceback
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--number',type=int,required=True);p.add_argument('--tag',required=True);p.add_argument('--no-action',action='store_true');p.add_argument('--closure',type=float,default=1);p.add_argument('--scene',help='Explicit separate fixture scene; original experiment evidence is preserved');a=p.parse_args()
folder=ROOT/(a.scene or f'motion_player/interaction/{a.number:03d}_contact_transfer');spec=json.loads((folder/'scene.json').read_text());out=ROOT/'outputs/contact_transfer'/a.tag;out.mkdir(parents=True,exist_ok=True)
import osqp
from isaacsim import SimulationApp
gpu=int(os.getenv('ISAAC_GPU_INDEX','1'));app=SimulationApp({'headless':True,'multi_gpu':False,'active_gpu':gpu,'physics_gpu':gpu,'limit_cpu_threads':8,'create_new_stage':False,'extra_args':['--/app/vulkan=true','--/renderer/multiGpu/enabled=false','--/renderer/asyncInit=false']})
report={'parameters':vars(a),'scene':str(folder.relative_to(ROOT)),'physics_validation':'FAIL','task_outcome':'NOT_EVALUABLE','scope':'AUTHORED_SCENE_SCRIPTED_CONTACT_CONTROLLER','object_pose_updates':0,'external_object_forces':0,'hand_object_constraints':0,'scene_sha256':hashlib.sha256((folder/'initial.usda').read_bytes()).hexdigest(),'runtime':{'host':platform.node(),'isaacsim':importlib.metadata.version('isaacsim'),'gpu':gpu,'physics_hz':480},'implementation_sha256':{n:hashlib.sha256((ROOT/'scripts'/n).read_bytes()).hexdigest() for n in ['experiment_contact_transfer.py','interaction_geometry.py','contact_box_grasp.py','interaction_scoring.py']}}
try:
    if spec.get('cutting_board'):
        report['implementation_sha256']['residue_projection.py']=hashlib.sha256((ROOT/'scripts/residue_projection.py').read_bytes()).hexdigest()
    import omni.usd,omni.physx
    from pxr import Usd,UsdPhysics,Sdf
    from isaacsim.core.api import World
    from isaacsim.core.prims import Articulation,RigidPrim
    from isaacsim.core.simulation_manager import SimulationManager
    from interaction_geometry import joint_graph,palm_ik,region_local
    from interaction_scoring import score,signal,initial_readiness
    SimulationManager.enable_usd_notice_handler(True);ctx=omni.usd.get_context();ctx.open_stage(str(folder/'initial.usda'));stage=ctx.get_stage();stage.SetEditTarget(stage.GetSessionLayer())
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prim.CreateAttribute('physxRigidBody:solverPositionIterationCount',Sdf.ValueTypeNames.Int).Set(32);prim.CreateAttribute('physxRigidBody:solverVelocityIterationCount',Sdf.ValueTypeNames.Int).Set(8)
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.AddAppliedSchema('PhysxArticulationAPI');prim.CreateAttribute('physxArticulation:solverPositionIterationCount',Sdf.ValueTypeNames.Int).Set(32);prim.CreateAttribute('physxArticulation:solverVelocityIterationCount',Sdf.ValueTypeNames.Int).Set(8)
        if prim.IsA(UsdPhysics.Joint):
            j=UsdPhysics.Joint(prim);assert not any('/World/Objects/' in str(x) for rel in [j.GetBody0Rel(),j.GetBody1Rel()] for x in rel.GetTargets())
    report['gravity_m_s2']=float(UsdPhysics.Scene(stage.GetPrimAtPath('/World/Physics')).GetGravityMagnitudeAttr().Get());assert abs(report['gravity_m_s2']-9.81)<1e-5
    for _ in range(8):app.update()
    dt=1/480;stage.GetPrimAtPath('/World/Physics').GetAttribute('physxScene:timeStepsPerSecond').Set(480)
    world=World(physics_dt=dt,rendering_dt=dt,physics_prim_path='/World/Physics',device='cpu');robot=world.scene.add(Articulation('/World/Robot',name='robot'))
    supports=list(spec['supports']);hand_paths=[str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')) if p.HasAPI(UsdPhysics.RigidBodyAPI) and '_hand_' in p.GetName()]
    filters=[spec['supports'][n]['path'] for n in supports]+hand_paths
    bodies={n:world.scene.add(RigidPrim(c['path'],name=n,reset_xform_properties=False,track_contact_forces=True,contact_filter_prim_paths_expr=filters,max_contact_count=16384)) for n,c in spec['objects'].items()}
    robotpaths=[str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    fixture_paths={n:spec['supports'][n]['path'] for n in supports}
    if spec.get('cutting_board'):fixture_paths['board_counter']=spec['cutting_board']['counter_path']
    if spec.get('storage'):fixture_paths['cupboard_door']=spec['storage']['door_path']
    fixture_names=list(fixture_paths);report['monitored_furniture']=fixture_paths
    furniture=world.scene.add(RigidPrim(robotpaths,name='furniture_contacts',reset_xform_properties=False,track_contact_forces=True,contact_filter_prim_paths_expr=[list(fixture_paths.values()) for _ in robotpaths],max_contact_count=16384))
    world.reset();names=list(robot.dof_names);q=np.array([[spec['initial_joint_positions_rad'].get(n,0) for n in names]],np.float32);robot.set_joint_positions(q);robot.set_joint_velocities(np.zeros_like(q));robot.set_joint_position_targets(q)
    report['joint_names']=names;report['contact_filters']=filters
    sim=omni.physx.get_physx_simulation_interface();clock=0.;trace=[];frames=[];last=None;max_furniture=0;furniture_peak={};active_phase='initial_settle';phases=[]
    def advance(target):
        global clock,max_furniture,furniture_peak
        robot.set_joint_position_targets(np.array([target],np.float32));sim.simulate(dt,clock);sim.fetch_results();clock+=dt
        contact=np.linalg.norm(furniture.get_contact_force_matrix(dt=dt),axis=-1)
        if float(contact.max())>max_furniture:
            max_furniture=float(contact.max());idx=np.unravel_index(np.argmax(contact),contact.shape);furniture_peak={'t':clock,'phase':active_phase,'body':robotpaths[idx[0]],'support':fixture_names[idx[1]],'force_N':max_furniture}
    def sample(phase):
        global last
        f={'t':clock,'phase':phase,'joint_positions_rad':robot.get_joint_positions()[0].tolist(),'objects':{}};inventory={};valid=True
        for n,b in bodies.items():
            pos,quat=b.get_world_poses();pos=np.asarray(pos[0],float);quat=quat[0];raw=b.get_velocities()[0];force=np.asarray(b.get_contact_force_matrix(dt=dt)[0],float);assert np.isfinite(np.r_[pos,quat,raw,force.ravel()]).all()
            speed=float(np.linalg.norm(pos-np.array(last['objects'][n]['position']))/(clock-last['t'])) if last else float(np.linalg.norm(raw[:3]))
            f['objects'][n]={'position':pos.tolist(),'quaternion_wxyz':quat.tolist(),'velocity':raw.tolist(),'pose_speed_m_s':speed,'contact_forces_N':force.tolist(),'hand_contact_N':float(np.linalg.norm(force[len(supports):],axis=-1).sum())}
            if n not in spec['goals']:continue
            cfg=spec['objects'][n];half=np.array(cfg['size'])/2;rot=Rotation.from_quat([*quat[1:],quat[0]])
            corners=rot.apply([[x,y,z] for x in [-half[0],half[0]] for y in [-half[1],half[1]] for z in [-half[2],half[2]]])+pos
            region='outside';fraction=0
            for label,bounds in spec['regions'].items():
                local=region_local(corners,bounds);lo,hi=local.min(0),local.max(0);span=np.maximum(0,np.minimum(hi,bounds['max'])-np.maximum(lo,bounds['min']));v=float(np.prod(span)/np.prod(hi-lo))
                if v>fraction:fraction=v;region=label
            magnitudes=np.linalg.norm(force,axis=-1);support='none';area=0;known=True
            if max(magnitudes[:len(supports)],default=0)>.01:
                support=supports[int(np.argmax(magnitudes[:len(supports)]))];bounds=spec['regions'][support];local=region_local(corners,bounds)
                upright=float(np.dot(rot.apply([0,0,1]),[0,0,1]))>.9998
                touching=abs(corners[:,2].min()-spec['supports'][support]['top'])<.005
                inside=np.all(local[:,:2]>=np.array(bounds['min'][:2])) and np.all(local[:,:2]<=np.array(bounds['max'][:2]))
                if upright and touching and inside:area=float(cfg['size'][0]*cfg['size'][1])
                else:known=False
            hand=f['objects'][n]['hand_contact_N'];held='robot_hand' if hand>.05 else 'none'
            if held!='none':known=False
            valid &= known
            inventory[n]={'class_id':spec['goals'][n]['class_id'],'region_id':region,'contained_fraction':fraction,'support_id':support,'contact_area_m2':area,'held_by':held,'control_force_n':hand,'speed_m_s':speed}
        trace.append(f);last=f;measure={'inventory':signal(inventory,'1',valid)}
        if 'residue' in spec:
            import math
            bounds=spec['regions']['board'];area=0
            for name,obj in f['objects'].items():
                local=region_local(np.array(obj['position']),bounds)
                if name.startswith('crumb_') and np.all(local>=np.array(bounds['min'])) and np.all(local<=np.array(bounds['max'])):area+=math.pi*spec['residue']['radius_m']**2
            measure['board_occupants']=signal([n for n,v in inventory.items() if v['region_id']=='board'],'1')
            if spec.get('cutting_board'):
                from residue_projection import residue_fraction
                measured_residue=residue_fraction(spec,f['objects'])
            else:measured_residue=float(min(1,area/np.prod(np.array(bounds['max'][:2])-bounds['min'][:2])))
            measure['residue_fraction']=signal(measured_residue,'1')
        frame={'t':clock,'measurements':measure};frames.append(frame);return frame
    for i in range(480):advance(q[0])
    initial=sample('settled_initial');ready,issues=initial_readiness(spec,spec['config'],initial);report['initial_state_ready']=ready;report['initial_issues']=issues
    command=q[0].copy();graph_data=joint_graph(stage);current=dict(zip(names,q[0]));arm=[i for i,n in enumerate(names) if n.startswith('left_') and not n.startswith('left_hand_')];hand=[i for i,n in enumerate(names) if n.startswith('left_hand_')]
    def execute(label,duration,center=None,rotation=None,fingers=None):
        global current,command,active_phase
        active_phase=label
        start=robot.get_joint_positions()[0].copy();start[hand]=command[hand];target=start.copy();keys=[];errors=[];solved=dict(zip(names,start));actual=None
        if center is not None and not a.no_action:
            from interaction_geometry import forward_kinematics
            actual=forward_kinematics(*graph_data,solved)['/World/Robot/left_hand/left_hand_palm_link'][:3,3]
            for w in ([0.,1.] if spec['contact_transfer'].get('joint_space_segments') else np.linspace(0,1,25)):
                solved,err=palm_ik(stage,solved,'left',actual*(1-w)+center*w,rotation,graph_data);errors.append(err);keys.append([solved[n] for n in names])
            if max(e['position_m'] for e in errors)>.005:raise RuntimeError(('IK',label,errors[-1]))
            lengths=np.r_[0.,np.cumsum(np.max(np.abs(np.diff(np.array(keys)[:,arm],axis=0)),axis=1))]
            duration=max(duration,float(lengths[-1])/.4)
            fractions=lengths/max(1e-9,lengths[-1])
        print('PHASE',label,round(clock,3),flush=True)
        phases.append({'phase':label,'start_s':clock,'duration_s':duration,'max_IK_error_m':max([e['position_m'] for e in errors],default=0),'palm_start':actual.tolist() if actual is not None else None,'palm_target':np.array(center).tolist() if center is not None else None})
        for i in range(round(duration/dt)):
            w=min(1,(i+1)*dt/duration);w=w*w*(3-2*w);target=start.copy()
            if keys:
                hi=min(len(keys)-1,max(1,int(np.searchsorted(fractions,w))));lo=hi-1;blend=(w-fractions[lo])/max(1e-9,fractions[hi]-fractions[lo]);target[arm]=(np.array(keys[lo])*(1-blend)+np.array(keys[hi])*blend)[arm]
            if fingers:
                for n,v in fingers.items():target[names.index(n)]=start[names.index(n)]*(1-w)+v*w
            advance(q[0] if a.no_action else target)
            if i%4==3:sample(label)
        command=target.copy();current=dict(zip(names,robot.get_joint_positions()[0]))
    plans=spec['contact_transfer']['plans']
    replay=spec['contact_transfer'].get('joint_reference_replay')
    if replay:
        reference=json.loads((ROOT/replay['path']).read_text());rt=np.array(reference['times_s']);rq=np.array(reference['joint_positions_rad']);rn=reference['joint_names'];indexes=[rn.index(n) for n in names]
        phases.append({'phase':'reverse_verified_contact_reference','duration_s':float(rt[-1])})
        for i in range(round(rt[-1]/dt)):
            t=(i+1)*dt;target=np.array([np.interp(t,rt,rq[:,j]) for j in indexes]);active_phase='reverse_reference'
            original_phase=reference['phases'][min(len(rt)-1,int(np.searchsorted(rt,t)))];active_phase='supply_box_00:lift' if original_phase.endswith(':lower') else 'supply_box_00:transfer' if original_phase.endswith(':transfer') or ':clearance_waypoint_' in original_phase else 'supply_box_00:lower' if original_phase.endswith(':lift') else 'reverse:'+original_phase
            advance(q[0] if a.no_action else target)
            if i%4==3:sample(active_phase)
        command=target.copy();plans=[]
    for plan in plans:
        lift=float(plan.get('transport_lift_m',.12))
        name=plan['object'];rot=np.array(plan['palm_rotation']);offset=rot@np.array(plan['offset']);source=np.array(plan['center']);dest=np.array(plan['destination']);fit=plan['fit'];delta=plan['closure_delta']
        opened={n:v-4*delta.get(n,0) for n,v in fit.items()};closed={n:v+a.closure*delta.get(n,0) for n,v in fit.items()}
        execute(name+':approach',2,source-offset+[0,0,.13],rot,opened);execute(name+':descend',2,source-offset,rot,opened);execute(name+':close',1,fingers=closed)
        execute(name+':lift',2,source-offset+[0,0,.12],rot)
        for j,point in enumerate(plan.get('transit_waypoints',[])):execute(name+f':clearance_waypoint_{j}',2,np.array(point)-offset+[0,0,lift],rot)
        if 'source_exit' in plan and not plan.get('transit_waypoints'):
            exit=np.array(plan['source_exit']);execute(name+':storage_exit',2,exit-offset+[0,0,lift],rot)
            transit=exit.copy();transit[:2]+=dest[:2]-source[:2]
            # Stay in front of the cupboard throughout the lateral traversal.
            fwd=rot[:,0];transit-=fwd*np.dot(transit-exit,fwd)
            execute(name+':front_transit',3,transit-offset+[0,0,lift],rot)
        if 'destination_entry' in plan and not plan.get('transit_waypoints'):
            entry=np.array(plan['destination_entry']);transit=source.copy();fwd=rot[:,0];transit-=fwd*np.dot(transit-entry,fwd)
            execute(name+':front_transit',2,transit-offset+[0,0,lift],rot)
            execute(name+':storage_entry',3,entry-offset+[0,0,lift],rot)
        execute(name+':transfer',3,dest-offset+[0,0,lift],rot);execute(name+':lower',2,dest-offset,rot);execute(name+':release',1,fingers=opened);execute(name+':withdraw',2,dest-offset+[0,0,.13],rot,opened)
        if 'destination_entry' in plan:execute(name+':storage_withdraw',2,np.array(plan['destination_entry'])-offset+[0,0,.13],rot,opened)
    execute('final_rest',2)
    result,config,data=score(spec,spec['config'],initial,frames);report.update(physics_validation='PASS',task_outcome=result['outcome'],scoring=result,max_robot_furniture_contact_N=max_furniture,furniture_peak=furniture_peak,phases=phases)
    evidence={}
    for n in spec['goals']:
        lift=[f for f in trace if f['phase']==n+':lift'];contact=[f['objects'][n]['hand_contact_N'] for f in lift];rise=max([f['objects'][n]['position'][2]-spec['objects'][n]['initial_position'][2] for f in lift],default=0)
        evidence[n]={'lift_rise_m':rise,'lift_max_hand_contact_N':max(contact,default=0),'lift_contact_fraction':sum(v>.1 for v in contact)/max(1,len(contact)),'acquisition_pass':rise>.08 and sum(v>.1 for v in contact)/max(1,len(contact))>.9}
    report['acquisition']=evidence;report['verified_transfer_pass']=ready and result['outcome']=='PASS' and all(v['acquisition_pass'] for v in evidence.values()) and max_furniture<.1
    for name,data in [('trace.json',trace),('measurements.json',frames),('scorer_input.json',data)]: (out/name).write_text(json.dumps(data))
except Exception as exc:
    report['error']=repr(exc);report['traceback']=traceback.format_exc()
    report['max_robot_furniture_contact_N']=globals().get('max_furniture');report['furniture_peak']=globals().get('furniture_peak');report['phases']=globals().get('phases',[])
    print(report['traceback'],flush=True)
finally:

    if 'trace' in globals(): (out/'trace.json').write_text(json.dumps(trace))
    if 'frames' in globals(): (out/'measurements.json').write_text(json.dumps(frames))
    (out/'verification.json').write_text(json.dumps(report,indent=2));print('CONTACT_TRANSFER_RESULT',json.dumps(report),flush=True);app.close()
