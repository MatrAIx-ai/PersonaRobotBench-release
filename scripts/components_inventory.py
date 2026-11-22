"""Physical acquisition/placement fixture for scoped ActionSense inventory goals.

Object state is read from PhysX. Only articulation joint targets are commanded.
"""
import argparse,json,os,hashlib,traceback
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from components_inventory_registry import INVENTORY_CLIPS,inventory_spec,designed_persona_result
from interaction_scoring import score,signal
ROOT=Path(__file__).resolve().parents[1]
SAMPLE_STEPS=20  # 12 Hz measurements; upstream permits a maximum 0.1 s gap.

def build(spec,out):
    from pxr import Gf,Usd,UsdGeom,UsdLux,UsdPhysics,UsdShade,PhysxSchema
    from build_interaction_scenes import body,shape,xform
    from build_missing_task_models import camera
    stage=Usd.Stage.CreateNew(str(out/'initial.usda'));stage.SetDefaultPrim(xform(stage,'/World').GetPrim())
    UsdGeom.SetStageUpAxis(stage,'Z');UsdGeom.SetStageMetersPerUnit(stage,1)
    scene=UsdPhysics.Scene.Define(stage,'/World/Physics');scene.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1));scene.CreateGravityMagnitudeAttr(9.81)
    PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim()).CreateEnableCCDAttr(True)
    mat=UsdShade.Material.Define(stage,'/World/Friction');m=UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    m.CreateStaticFrictionAttr(1.2);m.CreateDynamicFrictionAttr(1.);m.CreateRestitutionAttr(0.)
    UsdLux.DomeLight.Define(stage,'/World/Light').CreateIntensityAttr(1800)
    shape(stage,'/World/Floor',(0,0,-.05),(8,8,.1),(.65,.69,.73))
    body(stage,'/World/Table',(0,0,.65),20,kinematic=True)
    shape(stage,'/World/Table/surface',(0,0,0),(1.6,1.35,.1),(.57,.42,.27))
    for label,b in spec['regions'].items():
        lo=np.array(b['min']);hi=np.array(b['max'])
        shape(stage,'/World/Marker_'+label,[(lo[0]+hi[0])/2,(lo[1]+hi[1])/2,.7001],[hi[0]-lo[0],hi[1]-lo[1],.0002],(.3,.5,.6) if label=='destination' else (.45,.46,.42),collision=False)
    colors=[(.77,.81,.86),(.62,.73,.81),(.7,.63,.5),(.56,.74,.66),(.7,.8,.85),(.51,.54,.58)]
    for j,(n,o) in enumerate(spec['objects'].items()):
        body(stage,o['path'],o['initial'],.12)
        sz=o['size'] if o['kind']=='box' else [o['size'][0]/2,o['size'][1]/2,o['size'][2]]
        shape(stage,o['path']+'/shape',(0,0,0),sz,colors[j//3%len(colors)],kind=o['kind'])
    start=[0,0,1.05];spec['actuator_origin']=start
    UsdGeom.Xform.Define(stage,'/World/Actuator');prev='/World/Actuator/base';body(stage,prev,start,1)
    anchor=UsdPhysics.FixedJoint.Define(stage,'/World/Actuator/anchor');anchor.CreateBody1Rel().SetTargets([prev]);anchor.CreateLocalPos0Attr(Gf.Vec3f(*start));UsdPhysics.ArticulationRootAPI.Apply(anchor.GetPrim())
    def joint(name,parent,child,axis,offset,stiffness,damping,force,limit):
        j=UsdPhysics.PrismaticJoint.Define(stage,'/World/Actuator/'+name)
        j.CreateBody0Rel().SetTargets([parent]);j.CreateBody1Rel().SetTargets([child]);j.CreateAxisAttr(axis)
        j.CreateLocalPos0Attr(Gf.Vec3f(*offset));j.CreateLowerLimitAttr(-limit);j.CreateUpperLimitAttr(limit)
        d=UsdPhysics.DriveAPI.Apply(j.GetPrim(),'linear');d.CreateStiffnessAttr(stiffness);d.CreateDampingAttr(damping);d.CreateMaxForceAttr(force)
    for axis in 'XYZ':
        child='/World/Actuator/link_'+axis;body(stage,child,start,.2)
        PhysxSchema.PhysxRigidBodyAPI.Apply(stage.GetPrimAtPath(child)).CreateDisableGravityAttr(True)
        joint('joint_'+axis,prev,child,axis,[0,0,0],50000,500,500,1.2);prev=child
    shape(stage,prev+'/housing',(0,0,.065),(.19,.045,.035),(.25,.29,.34),collision=False)
    for side,sgn in [('left',-1),('right',1)]:
        path='/World/Actuator/'+side;body(stage,path,[sgn*.09,0,1.05],.05)
        PhysxSchema.PhysxRigidBodyAPI.Apply(stage.GetPrimAtPath(path)).CreateDisableGravityAttr(True)
        shape(stage,path+'/pad',(0,0,0),(.012,.06,.022),(.15,.19,.23))
        joint('jaw_'+side,prev,path,'X',[sgn*.09,0,0],3000,40,35,.09)
    if 'residue' in spec:
        from components_board_residue import build_residue
        path='/World/Actuator/wiper';body(stage,path,[0,.075,1.15],.08)
        PhysxSchema.PhysxRigidBodyAPI.Apply(stage.GetPrimAtPath(path)).CreateDisableGravityAttr(True)
        shape(stage,path+'/bar',(0,0,0),(.13,.012,.03),(.24,.32,.35))
        joint('joint_wiper',prev,path,'Z',[0,.075,.10],30000,300,200,.20)
        build_residue(stage,spec['residue'])
    camera(stage,(1.55,-1.8,2.0),(0,0,.75),focal=30)
    stage.GetRootLayer().Save();spec['scene_sha256']=hashlib.sha256((out/'initial.usda').read_bytes()).hexdigest()
    return out/'initial.usda'

class InventoryEnvironment:
    def __init__(self,a,spec,config,world,robot,bodies,links,sim,residue_bodies=None):
        self.a,self.spec,self.config=a,spec,config;self.world,self.robot,self.bodies,self.links,self.sim=world,robot,bodies,links,sim
        self.names=list(robot.dof_names);self.q=np.zeros(len(self.names));self.dt=spec.get('physics_dt',1/240);self.t=0.;self.n=0
        self.frames=[];self.trace=[];self.acquisitions={};self.pauses={};self.order=[];self.active=None
        self.filters=['table',*spec['objects'],'left','right'];self.events=[];self.transport_started=set()
        self.residue_bodies=residue_bodies or {}
        self.skills={'pick':'Approach selected object and close physical jaws. Does not lift. Object must be on a support.',
          'hold':'Keep joint targets still for duration_s. After pick, a measured stationary hold can satisfy the explicit pause preference.',
          'place':'Lift the acquired object, carry to target (destination or source), lower to its support, release and withdraw. Stacking uses measured parent pose. No automatic persona pause.',
          'observe':'Return measured state after a short physical step.','done':'Settle and finish; independent original task rules determine success.'}
        if self.residue_bodies:
            self.skills['sweep']='Sweep one named lane of the board into the receiving tray with the mounted bar. Requires empty jaws. Choose lanes using measured crumb positions.'
    def sample(self,label):
        if self.frames and abs(self.frames[-1]['t']-self.t)<1e-10:return self.frames[-1]
        states={}
        for n,b in self.bodies.items():
            p,q=b.get_world_poses();v=b.get_velocities()[0];f=np.asarray(b.get_contact_force_matrix(dt=self.dt)[0])
            if not np.isfinite(np.r_[p.ravel(),q.ravel(),v,f.ravel()]).all():raise RuntimeError('Nonfinite measured state')
            states[n]=dict(position=p[0].tolist(),quaternion_wxyz=q[0].tolist(),velocity=v.tolist(),forces=f.tolist())
        inv={};valid=True
        for n,s in states.items():
            o=self.spec['objects'][n];p=np.array(s['position']);q=s['quaternion_wxyz'];r=Rotation.from_quat([*q[1:],q[0]]).as_matrix();half=np.array(o['size'])/2
            ext=np.abs(r)@half;lo=p-ext;hi=p+ext;region='outside';fraction=0.
            for k,b in self.spec['regions'].items():
                vol=float(np.prod(np.maximum(0,np.minimum(hi,b['max'])-np.maximum(lo,b['min'])))/np.prod(hi-lo))
                if vol>fraction:region=k;fraction=vol
            force=np.linalg.norm(s['forces'],axis=-1);support='none';area=0.;known=True
            candidates=[]
            for i,parent in enumerate(self.filters[:-2]):
                if parent==n or force[i]<.01:continue
                top=.7 if parent=='table' else states[parent]['position'][2]+self.spec['objects'][parent]['size'][2]/2
                if abs(lo[2]-top)>.005:continue
                if parent!='table' and p[2]<=states[parent]['position'][2]:continue
                candidates.append((float(force[i]),parent,top))
            if candidates:
                _,support,top=max(candidates)
                bounds=([- .8,-.675],[.8,.675]) if support=='table' else (np.array(states[support]['position'][:2])-np.array(self.spec['objects'][support]['size'][:2])/2,np.array(states[support]['position'][:2])+np.array(self.spec['objects'][support]['size'][:2])/2)
                overlap=np.maximum(0,np.minimum(hi[:2],bounds[1])-np.maximum(lo[:2],bounds[0]))
                if r[2,2]>.9998 and np.all(lo[:2]>=np.array(bounds[0])-.001) and np.all(hi[:2]<=np.array(bounds[1])+.001):
                    if o['kind']=='cylinder' and support!='table' and self.spec['objects'][support]['kind']=='cylinder':
                        from interaction_scoring import circle_overlap
                        area=circle_overlap(o['size'][0]/2,self.spec['objects'][support]['size'][0]/2,float(np.linalg.norm(p[:2]-np.array(states[support]['position'][:2]))))
                    else:area=float(np.prod(overlap))*(np.pi/4 if o['kind']=='cylinder' else 1.)
                else:known=False
            held='robot_hand' if min(force[-2:])>.05 else 'none'
            if held!='none':known=False
            valid &= known
            inv[n]=dict(class_id=o['class_id'],region_id=region,contained_fraction=min(1.,fraction),support_id=support,
              contact_area_m2=area,held_by=held,control_force_n=float(sum(force[-2:])),speed_m_s=float(np.linalg.norm(s['velocity'][:3])))
        measurements={'inventory':signal(inv,'1',valid)}
        residue_states={}
        if self.a.clip==137:
            from components_board_residue import measure_residue
            for n,b in self.residue_bodies.items():
                p,q=b.get_world_poses();v=b.get_velocities()[0]
                residue_states[n]=dict(position=p[0].tolist(),quaternion_wxyz=q[0].tolist(),velocity=v.tolist())
            residue=measure_residue(self.spec['residue'],residue_states)
            measurements.update(board_occupants=signal([n for n,v in inv.items() if v['region_id']=='board'],'1'),
                residue_fraction=signal(residue['residue_fraction'] if residue['valid'] else 0.,'1',residue['valid']))
            self.residue_diagnostics=residue
        frame=dict(t=self.t,measurements=measurements);self.frames.append(frame)
        lp,lq=self.links.get_world_poses()
        self.trace.append(dict(t=self.t,label=label,objects=states,residue=residue_states,link_positions=lp.tolist(),link_quaternions=lq.tolist(),joints=self.robot.get_joint_positions()[0].tolist()))
        return frame
    def move(self,pos=None,gap=None,seconds=.6,label='hold',wiper_extension=None):
        target=self.q.copy()
        if pos is not None:
            for j,axis in enumerate('XYZ'):target[self.names.index('joint_'+axis)]=float(pos[j])-self.spec['actuator_origin'][j]
        if gap is not None:
            target[self.names.index('jaw_left')]=.09-gap/2-.006
            target[self.names.index('jaw_right')]=-(.09-gap/2-.006)
        if wiper_extension is not None:target[self.names.index('joint_wiper')]=wiper_extension
        start=self.q.copy();steps=max(1,int(np.ceil(seconds/self.dt)))
        for i in range(steps):
            w=(i+1)/steps;w=w*w*(3-2*w);q=start+(target-start)*w
            self.robot.set_joint_position_targets(np.array([q],np.float32));self.sim.simulate(self.dt,self.t);self.sim.fetch_results();self.t+=self.dt;self.n+=1
            if self.n%SAMPLE_STEPS==0:self.sample(label)
        self.q=target;self.sample(label)
    def observe(self):
        from v2d_autonomous_policy import persona
        inv=self.frames[-1]['measurements']['inventory']['value']
        observation=dict(time_s=self.t,inventory=inv,positions={n:s['position'] for n,s in self.trace[-1]['objects'].items()},
          goals=self.spec['goals'],active_acquisition=self.active,measured_pause_s=self.pauses,
          persona=persona(self.spec['task_group'],self.a.persona),released_user_information=self.spec.get('released_user_information',{}))
        if self.residue_bodies:
            observation.update(residue=self.residue_diagnostics,residue_positions={n:s['position'] for n,s in self.trace[-1]['residue'].items()},
                sweep_lanes=self.spec['residue']['lanes'])
        return observation
    def execute(self,action):
        skill=action['skill'];name=action['object'];speed=action.get('speed_scale',1.);duration=action.get('duration_s',.5)
        if action.get('grip_scale',1.)!=1.:return dict(status='failed',reason='Fixture grip_scale must be 1.0')
        if skill in ('hold','observe','done'):
            start=len(self.trace);self.move(seconds=1. if skill=='done' else .1 if skill=='observe' else duration,label=skill)
            if skill=='hold' and self.active and self.active not in self.transport_started:
                rows=self.trace[start:];n=self.active
                good=all(np.linalg.norm(r['objects'][n]['velocity'][:3])<.02 and min(np.linalg.norm(r['objects'][n]['forces'][-2:],axis=-1))>.05 for r in rows)
                if good:self.pauses[n]=self.pauses.get(n,0)+duration
            return dict(status='success',finished=skill=='done')
        if skill=='sweep' and self.residue_bodies:
            if self.active:return dict(status='failed',reason='Release acquired object before sweeping')
            lanes=self.spec['residue']['lanes']
            if action['target'] not in lanes:return dict(status='failed',reason='Unknown sweep lane')
            x=lanes[action['target']]
            self.move(gap=.16,wiper_extension=0.,seconds=.3,label='sweep_open')
            self.move([x,-.35,1.05],seconds=1.5/speed,label='sweep_approach')
            self.move([x,-.35,.756],seconds=1./speed,label='sweep_descend')
            self.move(wiper_extension=-.14,seconds=.6,label='sweep_extend')
            self.move([x,.755,.756],seconds=8./speed,label='sweep_contact')
            self.move(wiper_extension=0.,seconds=.6,label='sweep_retract')
            self.move([x,.755,1.05],seconds=1./speed,label='sweep_withdraw')
            self.move(seconds=.8,label='sweep_settle')
            return dict(status='success',measured_residue=self.residue_diagnostics)
        if name not in self.bodies:return dict(status='failed',reason='Unknown object')
        o=self.spec['objects'][name];p=self.bodies[name].get_world_poses()[0][0].astype(float)
        if skill=='pick':
            if self.active:return dict(status='failed',reason='Already acquiring an object')
            self.move(gap=.16,seconds=.3,label='open');self.move([p[0],p[1],1.05],seconds=1.5/speed,label='approach')
            self.move(p,seconds=1./speed,label='descend');self.move(gap=o['size'][0]-.003,seconds=.6,label='close');self.move(seconds=.3,label='settle_grip')
            force=np.linalg.norm(self.trace[-1]['objects'][name]['forces'],axis=-1)
            if min(force[-2:])<.05:return dict(status='failed',reason='No measured opposing jaw contacts',jaw_force_N=force[-2:].tolist())
            self.active=name
            if name not in self.acquisitions:self.acquisitions[name]=self.t;self.order.append(name)
            return dict(status='success',jaw_force_N=force[-2:].tolist())
        if skill=='place':
            if self.active!=name:return dict(status='failed',reason='Object is not acquired')
            self.transport_started.add(name);target=np.array(o['target'] if action['target']=='destination' else o['initial'],float)
            parent=self.spec['goals'][name]['support_id']
            if parent!='table' and action['target']=='destination':
                pp=self.bodies[parent].get_world_poses()[0][0];target=np.array([pp[0],pp[1],pp[2]+(self.spec['objects'][parent]['size'][2]+o['size'][2])/2])
            # Cartesian carriage/object displacement is measured after closure.
            carriage=self.links.get_world_poses()[0][self.links.prim_paths.index('/World/Actuator/link_Z')]
            offset=p-carriage;clearance=max(1.05,target[2]+.17)
            self.move([p[0]-offset[0],p[1]-offset[1],clearance],seconds=1.2/speed,label='lift')
            self.move([target[0]-offset[0],target[1]-offset[1],clearance],seconds=2./speed,label='carry')
            self.move(target-offset+np.array([0,0,.001]),seconds=1.2/speed,label='lower')
            self.move(gap=.16,seconds=.5,label='release');self.active=None
            self.move([target[0],target[1],clearance],seconds=1./speed,label='withdraw');self.move(seconds=.8,label='settle')
            return dict(status='success',measured_inventory=self.frames[-1]['measurements']['inventory']['value'][name])
        return dict(status='failed',reason='Unknown skill')
    def record(self,events):
        self.events=events;(self.a.out/'autonomous_events.json').write_text(json.dumps(events,indent=2))
    def results(self):
        task,config,data=score(self.spec,self.config,self.initial,self.frames)
        persona=designed_persona_result(self.a.persona,list(self.bodies),self.acquisitions,self.pauses,self.order,self.a.clip==137)
        return task,persona,config,data
    def terminal(self):
        task,p,_,_=self.results()
        if task['outcome']=='PASS' and p['outcome']=='PASS' and (not self.residue_bodies or self.residue_diagnostics['collection_complete']):return dict(task=task,persona=p)

def main():
    p=argparse.ArgumentParser();p.add_argument('--clip',type=int,choices=sorted(INVENTORY_CLIPS),required=True)
    p.add_argument('--mode',choices=['reference','no-action','wrong-action','wrong-persona','objects-only','residue-only','recorded-control','astra'],required=True)
    p.add_argument('--persona',choices=['A','B'],default='A');p.add_argument('--planner-spool',type=Path);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--control-actions',type=Path,help='Saved actions for non-model physical regression only')
    p.add_argument('--control-residue-velocity-iterations',type=int,choices=[1,4,8],help='Diagnostic-only solver comparison, clip 137 recorded-control mode')
    a=p.parse_args()
    if bool(a.control_actions)!=(a.mode=='recorded-control'):p.error('--control-actions requires recorded-control mode and vice versa')
    if a.control_residue_velocity_iterations is not None and (a.mode!='recorded-control' or a.clip!=137):p.error('Solver comparison is only allowed for clip 137 recorded-control')
    from component_source_context import load_context, attach_context
    source_context = load_context(ROOT,a.clip) if a.mode=='astra' else None
    a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=False)
    if a.mode in ('objects-only','residue-only') and a.clip!=137:p.error('Residue controls only apply to clip 137')
    report=dict(status='ERROR',parameters={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},object_pose_commands_after_reset=0,
        external_object_forces=0,hand_object_constraints=0,source_persona='NOT VALIDATED',source_motion_fidelity='NOT VALIDATED')
    import osqp
    from isaacsim import SimulationApp
    gpu=int(os.getenv('ISAAC_GPU_INDEX','0'));extra=json.loads(os.getenv('PRB_ISAAC_EXTRA_ARGS_JSON','[]'))
    app=SimulationApp(dict(headless=True,multi_gpu=False,active_gpu=gpu,physics_gpu=int(os.getenv('ISAAC_PHYSICS_GPU_INDEX','0')),limit_cpu_threads=4,create_new_stage=False,
      extra_args=['--/app/vulkan=true','--/renderer/multiGpu/enabled=false','--/renderer/asyncInit=false',*extra]))
    env=None;planner=None
    try:
        import omni.usd,omni.physx
        from isaacsim.core.api import World
        from isaacsim.core.prims import Articulation,RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager
        from components_spread_clean_metrics import released_user_information
        SimulationManager.enable_usd_notice_handler(True)
        spec,config=inventory_spec(ROOT,a.clip)
        if a.control_residue_velocity_iterations is not None:
            spec['residue']['solver_velocity_iterations']=a.control_residue_velocity_iterations
            spec['diagnostic_override']=dict(solver_velocity_iterations=a.control_residue_velocity_iterations,is_model_evaluation=False)
        path=build(spec,a.out)
        if source_context is not None:
            spec['released_user_information']=source_context['released_user_information']
        else:
            source=next(x for x in json.loads((ROOT/'manifests/actionsense.json').read_text())['samples'] if x['sample_id']==spec['sample']['sample_id'])
            spec['released_user_information']=released_user_information(source)
        ctx=omni.usd.get_context();ctx.open_stage(str(path))
        for _ in range(10):app.update()
        stage=ctx.get_stage();stage.SetEditTarget(stage.GetSessionLayer())
        world=World(physics_dt=spec.get('physics_dt',1/240),rendering_dt=1/60,physics_prim_path='/World/Physics',device='cpu')
        robot=world.scene.add(Articulation('/World/Actuator',name='robot'))
        filters=['/World/Table',*[o['path'] for o in spec['objects'].values()],'/World/Actuator/left','/World/Actuator/right']
        bodies={n:world.scene.add(RigidPrim(o['path'],name=n,reset_xform_properties=False,track_contact_forces=True,contact_filter_prim_paths_expr=filters,max_contact_count=16384)) for n,o in spec['objects'].items()}
        residue_bodies={n:world.scene.add(RigidPrim(o['path'],name=n,reset_xform_properties=False)) for n,o in spec.get('residue',{}).get('objects',{}).items()}
        link_paths=['/World/Actuator/link_Z','/World/Actuator/left','/World/Actuator/right']
        if residue_bodies:link_paths.append('/World/Actuator/wiper')
        links=world.scene.add(RigidPrim(link_paths,name='links',reset_xform_properties=False))
        world.reset();robot.set_joint_positions(np.zeros((1,robot.num_dof),np.float32));robot.set_joint_velocities(np.zeros((1,robot.num_dof),np.float32))
        spec['recorded_link_paths']=links.prim_paths;spec['joint_names']=list(robot.dof_names)
        (a.out/'scene.json').write_text(json.dumps(spec,indent=2))
        env=InventoryEnvironment(a,spec,config,world,robot,bodies,links,omni.physx.get_physx_simulation_interface(),residue_bodies);env.move(seconds=1,label='initial');env.initial=env.frames[-1]
        report.update(embodiment=spec['embodiment'],scope=spec['assumptions'])
        if a.mode=='astra':
            from v2d_autonomous_policy import AutonomousPlanner,schema,run_loop
            if a.planner_spool is None:raise ValueError('Planner spool required')
            task=dict(key=f'v2d_clip{a.clip}_inventory_components',clip_id=a.clip,instruction='Complete all specified object placement goals using the current user preference.',
                goals=spec['goals'],skills=env.skills,persona=env.observe()['persona'],scope=spec['assumptions'],termination_contract='measured_task_and_designed_persona_v1')
            if residue_bodies:task['residue_goal']=dict(residue_max=config['target_rules']['_unassigned']['residue_fraction']['residue_max'],require_collection_in_tray=True,description='Clear both objects and measured crumbs from the board; collect the crumbs in the tray.')
            sch=schema(list(env.skills),list(bodies),['source','destination',*spec.get('residue',{}).get('lanes',{})]);sch['properties']['steps']['items']['properties']['action']['properties']['grip_scale']={'type':'number','enum':[1.0]}
            task=attach_context(task,source_context)
            planner=AutonomousPlanner(a.planner_spool,task,sch,max_decisions=12)
            report['autonomy']=run_loop(env,planner,max_actions=100,max_sim_seconds=600,terminal_check=env.terminal);planner.close(report['autonomy']['status'])
        elif a.mode=='recorded-control':
            from inventory_control_actions import load_actions,run_actions
            from v2d_autonomous_policy import schema
            sch=schema(list(env.skills),list(bodies),['source','destination',*spec.get('residue',{}).get('lanes',{})])['properties']['steps']['items']['properties']['action']
            sch['properties']['grip_scale']={'type':'number','enum':[1.0]}
            actions,digest=load_actions(a.control_actions,sch)
            report['recorded_control']=dict(actions_sha256=digest,**run_actions(env,actions))
        elif a.mode!='no-action':
            names=list(bodies)
            if a.mode=='residue-only':names=[]
            behavior='B' if a.mode=='wrong-persona' and a.persona=='A' else 'A' if a.mode=='wrong-persona' else a.persona
            if a.clip==137 and behavior=='B':names=names[::-1]
            for name in names:
                for skill in ['pick',*(['hold'] if behavior=='A' else []),'place']:
                    action=dict(skill=skill,object=name,target='source' if a.mode=='wrong-action' else 'destination',speed_scale=1.,grip_scale=1.,duration_s=2.2 if skill=='hold' else 1.)
                    result=env.execute(action);env.events.append(dict(action=action,result=result,time_s=env.t))
                    print('CONTROL',name,skill,result['status'],flush=True)
                    if result['status']!='success':break
                if result['status']!='success':break
            if residue_bodies and a.mode in ('reference','wrong-persona','residue-only'):
                for lane in spec['residue']['lanes']:
                    action=dict(skill='sweep',object='none',target=lane,speed_scale=1.,grip_scale=1.,duration_s=1.)
                    result=env.execute(action);env.events.append(dict(action=action,result=result,time_s=env.t))
                    print('CONTROL',lane,'sweep',result['status'],flush=True)
        env.move(seconds=1.,label='final_settle')
        task,persona,bound,data=env.results()
        report.update(status='COMPLETE',task=task,persona=persona,personalized_goal_state_task_success=task['outcome']=='PASS' and persona['outcome']=='PASS',
          physics_validity='MEASURED_FINITE_STATES_ONLY; contact and penetration review required',astra_decisions=planner.decisions if planner else [],
          final_inventory=env.frames[-1]['measurements']['inventory'],simulated_seconds=env.t)
        if residue_bodies:
            report['residue_diagnostics']=env.residue_diagnostics
            report['physical_residue_collection_pass']=env.residue_diagnostics['collection_complete']
        (a.out/'bound_config.json').write_text(json.dumps(bound,indent=2));(a.out/'checker_input.json').write_text(json.dumps(data,indent=2))
    except BaseException:
        report['error']=traceback.format_exc();traceback.print_exc()
    finally:
        if env:
            (a.out/'trace.json').write_text(json.dumps(env.trace,separators=(',',':')))
            (a.out/'measurements.json').write_text(json.dumps(env.frames,separators=(',',':')))
            (a.out/'autonomous_events.json').write_text(json.dumps(env.events,indent=2))
        (a.out/'result.json').write_text(json.dumps(report,indent=2));print('INVENTORY_RESULT',json.dumps(report),flush=True);app.close()

if __name__=='__main__':main()
