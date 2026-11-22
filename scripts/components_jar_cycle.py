"""Contact-driven authored jar cycle on an explicitly clamped bench fixture.

No source-scene/hand reconstruction. Robot joint drives act on free lid via
physical jaw contacts; the declared jar/lid spring screw is the only external
object interaction. Frozen object poses are assigned only during scene setup.
"""
import argparse,hashlib,json,os,traceback
from collections import deque
from pathlib import Path
import numpy as np
from components_jar_cycle_metrics import CLIPS,VERSION,JAR_CENTER,LID_CLOSED,HOME,INSPECTION,THREAD,GATES,check,persona
from jar_cycle_thread import Thread
ROOT=Path(__file__).resolve().parents[1]
DT=1/480


def build(out):
    from pxr import Gf,Usd,UsdGeom,UsdPhysics,PhysxSchema
    from b03_jar_geometry import build_scene
    from build_interaction_scenes import body,shape
    from build_missing_task_models import camera
    # The shared component produces the folder itself.
    build_scene(out,'lid_on_rim');stage=Usd.Stage.Open(str(out/'initial.usda'))
    stage.GetPrimAtPath('/World/Objects/lid').GetAttribute('xformOp:translate').Set(Gf.Vec3d(*LID_CLOSED))
    # Leave a 2 mm neck/lid clearance for the declared compliant thread.
    # The loose-lid smoke fixture's full-height rim binds a screw-constrained lid.
    for i in range(32):stage.GetPrimAtPath(f'/World/Objects/jar/Wall{i:02d}').GetAttribute('xformOp:scale').Set(Gf.Vec3f(.008,.010,.116))
    clamp=UsdPhysics.FixedJoint.Define(stage,'/World/JarClamp');clamp.CreateBody1Rel().SetTargets(['/World/Objects/jar']);clamp.CreateLocalPos0Attr(Gf.Vec3f(*map(float,JAR_CENTER)))
    shape(stage,'/World/ClampBase',(0,0,.722),(.14,.14,.004),(.24,.28,.32))
    mat=UsdPhysics.MaterialAPI(stage.GetPrimAtPath('/World/Friction'));mat.GetStaticFrictionAttr().Set(1.2);mat.GetDynamicFrictionAttr().Set(1.)
    prev='/World/Actuator/base';body(stage,prev,HOME,.2)
    anchor=UsdPhysics.FixedJoint.Define(stage,'/World/Actuator/anchor');anchor.CreateBody1Rel().SetTargets([prev]);anchor.CreateLocalPos0Attr(Gf.Vec3f(*map(float,HOME)));UsdPhysics.ArticulationRootAPI.Apply(anchor.GetPrim())
    def joint(name,parent,child,axis,offset,angular=False,force=12.):
        typ=UsdPhysics.RevoluteJoint if angular else UsdPhysics.PrismaticJoint
        j=typ.Define(stage,'/World/Actuator/'+name);j.CreateBody0Rel().SetTargets([parent]);j.CreateBody1Rel().SetTargets([child]);j.CreateAxisAttr(axis);j.CreateLocalPos0Attr(Gf.Vec3f(*map(float,offset)))
        j.CreateLowerLimitAttr(-720. if angular else -.5);j.CreateUpperLimitAttr(720. if angular else .5)
        d=UsdPhysics.DriveAPI.Apply(j.GetPrim(),'angular' if angular else 'linear');d.CreateStiffnessAttr(40. if angular else 3000.);d.CreateDampingAttr(2. if angular else 40.);d.CreateMaxForceAttr(force)
    for axis in 'XYZ':
        path='/World/Actuator/link_'+axis;body(stage,path,HOME,.1);joint('joint_'+axis,prev,path,axis,[0,0,0]);prev=path
    path='/World/Actuator/wrist';body(stage,path,HOME,.1);joint('wrist_Z',prev,path,'Z',[0,0,0],True,.12);prev=path
    shape(stage,prev+'/housing',(0,0,.04),(.14,.04,.025),(.25,.29,.34),collision=False)
    for side,sgn in [('left',-1),('right',1)]:
        path='/World/Actuator/'+side;body(stage,path,HOME+np.array([sgn*.060,0,0]),.03)
        joint('jaw_'+side,prev,path,'X',[sgn*.060,0,0],False,2.5)
        shape(stage,path+'/pad',(0,0,0),(.016,.028,.012),(.20,.24,.28))
    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxRigidBodyAPI.Apply(p).CreateSolverPositionIterationCountAttr(32)
            PhysxSchema.PhysxRigidBodyAPI.Apply(p).CreateSolverVelocityIterationCountAttr(8)
            if str(p.GetPath()).startswith('/World/Actuator'):PhysxSchema.PhysxRigidBodyAPI.Apply(p).CreateDisableGravityAttr(True)
        if p.HasAPI(UsdPhysics.CollisionAPI):
            a=PhysxSchema.PhysxCollisionAPI.Apply(p);a.CreateContactOffsetAttr(.001);a.CreateRestOffsetAttr(0.)
    camera(stage,(.55,-.65,1.25),(0,0,.84),focal=40)
    stage.GetRootLayer().Save();return out/'initial.usda'


class Environment:
    def __init__(self,a,robot,bodies,wrist,jaws,sim):
        self.a,self.robot,self.bodies,self.wrist,self.jaws,self.sim=a,robot,bodies,wrist,jaws,sim
        self.q=np.zeros(robot.num_dof);self.names=list(robot.dof_names);self.n=0;self.t=0.;self.trace=[];self.events=[];self.thread=Thread()
        self.highrate=deque(maxlen=481)
        self.skills={'grasp':'Approach the current lid and close two physical jaws; no attachment.',
          'unscrew':'Turn held lid counter-clockwise by one full turn with thread-pitch axial travel. Requires physical grasp.',
          'lift_clear':'Lift the detached held lid and carry to the fixed side inspection position. Requires measured thread release.',
          'return_lid':'Return the held lid from the inspection position to the thread lead above the jar.',
          'tighten':'Turn the held lid clockwise to the closed angle; measured alignment and rotation permit the screw proxy to re-engage.',
          'release':'Open jaws and withdraw upward from the current lid position.',
          'hold':'Hold current joint targets for duration_s; stationary lid time at the side inspection pose is measured.',
          'observe':'Read measured simulator state.','done':'Settle and request completion; independent full-cycle criteria still apply.'}
    def sample(self):
        p,q=self.bodies['lid'].get_world_poses();v=self.bodies['lid'].get_velocities()[0]
        w,wq=self.wrist.get_world_poses();jp,jq=self.jaws.get_world_poses()
        f=np.linalg.norm(np.asarray(self.bodies['lid'].get_contact_force_matrix(dt=DT)[0]),axis=-1)
        row=dict(t=self.t,lid_position_m=p[0].tolist(),lid_quaternion_wxyz=q[0].tolist(),lid_velocity=v.tolist(),
            wrist_position_m=w[0].tolist(),wrist_quaternion_wxyz=wq[0].tolist(),jaw_positions_m=jp.tolist(),jaw_quaternions_wxyz=jq.tolist(),
            jaw_contact_n=f[:2].tolist(),jar_contact_n=float(f[2]),thread_engaged=self.thread.engaged,
            thread_angle_rad=self.thread.angle,thread_releases=self.thread.releases,thread_reengagements=self.thread.reengagements,
            joints=self.robot.get_joint_positions()[0].tolist())
        if not self.trace or self.trace[-1]['t']<self.t-1e-10:self.trace.append(row)
        return row
    def advance(self,q):
        p,r=self.bodies['lid'].get_world_poses();force,torque=self.thread.step(p[0],r[0],DT)
        for name,sign in [('lid',1),('jar',-1)]:
            self.bodies[name].apply_forces_and_torques_at_pos(forces=(sign*force)[None,:],torques=(sign*torque)[None,:],is_global=True)
        self.robot.set_joint_position_targets(q[None,:].astype(np.float32));self.sim.simulate(DT,self.t);self.sim.fetch_results();self.n+=1;self.t=self.n*DT
        lp,lq=self.bodies['lid'].get_world_poses()
        self.highrate.append(dict(t=self.t,position_m=lp[0].tolist(),quaternion_wxyz=lq[0].tolist()))
        if self.n%8==0:self.sample()
    def move(self,pos=None,angle=None,closed=None,seconds=1.,lid=False):
        target=self.q.copy()
        if pos is not None:
            for i,axis in enumerate('XYZ'):target[self.names.index('joint_'+axis)]=pos[i]-HOME[i]
        if angle is not None:target[self.names.index('wrist_Z')]=angle
        if closed is not None:
            for side,sgn in [('left',1),('right',-1)]:target[self.names.index('jaw_'+side)]=sgn*.006 if closed else 0.
        start=self.q.copy();steps=max(1,round(seconds/DT))
        if lid:
            lp,_=self.bodies['lid'].get_world_poses();wp,_=self.wrist.get_world_poses()
            lid_start=lp[0].copy();offset=lp[0]-wp[0];wrist_start=float(self.robot.get_joint_positions()[0,self.names.index('wrist_Z')])
        for n in range(steps):
            u=(n+1)/steps;u=u*u*(3-2*u);command=start+(target-start)*u
            if lid:
                delta=command[self.names.index('wrist_Z')]-wrist_start;c,s=np.cos(delta),np.sin(delta)
                rotated=np.array([c*offset[0]-s*offset[1],s*offset[0]+c*offset[1],offset[2]])
                wrist_target=lid_start+(np.array(pos)-lid_start)*u-rotated
                for i,axis in enumerate('XYZ'):command[self.names.index('joint_'+axis)]=wrist_target[i]-HOME[i]
            self.advance(command)
        self.q=command;self.sample()
    def observe(self):
        f=self.sample();scored=check(self.trace,self.a.clip,self.a.persona)
        return dict(time_s=self.t,persona=persona(self.a.persona),lid_position_m=f['lid_position_m'],
            measured_turns=self.thread.angle/(2*np.pi),thread_engaged=self.thread.engaged,
            jaw_contact_n=f['jaw_contact_n'],cycle_progress=scored.get('metrics',{}),
            measured_outcomes={k:scored[k] for k in ['task_checker','persona_checker','physical_quality']},
            inspection_position_m=INSPECTION.tolist(),closed_lid_position_m=LID_CLOSED.tolist(),screw_proxy=THREAD)
    def execute(self,a):
        skill=a['skill'];speed=float(a.get('speed_scale',1.));f=self.sample();p=np.array(f['lid_position_m'])
        if a.get('grip_scale',1.)!=1.:return dict(status='failed',reason='Grip scale is frozen to 1.0')
        if skill=='observe':return dict(status='success')
        if skill in ('hold','done'):self.move(seconds=1. if skill=='done' else float(a['duration_s']))
        elif skill=='grasp':self.move(pos=p,closed=False,seconds=1./speed);self.move(closed=True,seconds=.8/speed)
        elif skill=='release':self.move(closed=False,seconds=.5/speed);self.move(pos=p+np.array([0,0,.10]),seconds=1./speed)
        elif skill in ('unscrew','lift_clear','return_lid','tighten'):
            if min(f['jaw_contact_n'])<=GATES['min_bilateral_contact_n']:return dict(status='failed',reason='Measured bilateral lid grasp missing')
            if skill=='unscrew':
                end=2*np.pi+.035;self.move(pos=LID_CLOSED+np.array([0,0,THREAD['pitch_m']*end/(2*np.pi)]),angle=end,seconds=5./speed,lid=True)
            elif skill=='lift_clear':
                if self.thread.engaged:return dict(status='failed',reason='Measured thread is still engaged')
                self.move(pos=[0,0,INSPECTION[2]],seconds=1./speed,lid=True);self.move(pos=INSPECTION,seconds=1.2/speed,lid=True)
            elif skill=='return_lid':
                self.move(pos=[0,0,INSPECTION[2]],seconds=1.2/speed,lid=True);self.move(pos=LID_CLOSED+np.array([0,0,THREAD['pitch_m']]),seconds=1./speed,lid=True)
            else:self.move(pos=LID_CLOSED,angle=0.,seconds=5./speed,lid=True)
        else:return dict(status='failed',reason='Unknown skill')
        return dict(status='success',thread_engaged=self.thread.engaged,measured_turns=self.thread.angle/(2*np.pi))
    def record(self,events):self.events=list(events)
    def terminal(self):
        r=check(self.trace,self.a.clip,self.a.persona)
        return r if all(r[k]['outcome']=='PASS' for k in ['task_checker','persona_checker','physical_quality']) else None


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--clip',type=int,choices=CLIPS,required=True)
    parser.add_argument('--mode',choices=['reference','no-action','wrong-action','wrong-persona','astra'],required=True)
    parser.add_argument('--persona',choices=['A','B'],default='A');parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--planner-spool',type=Path);parser.add_argument('--max-decisions',type=int,default=4);a=parser.parse_args()
    from v2d_source_user import source_rows
    sample,_,_,_=source_rows(a.clip,ROOT)
    if sample['sample_id']!=CLIPS[a.clip] or sample['action']!='Open/close a jar of almond butter':raise ValueError('Exact source binding mismatch')
    from component_source_context import load_context,attach_context
    context=load_context(ROOT,a.clip) if a.mode=='astra' else None
    a.out=a.out.resolve()
    if a.out.exists():raise FileExistsError('Use a fresh output directory')
    from isaacsim import SimulationApp
    app=SimulationApp(dict(headless=True,multi_gpu=False,active_gpu=int(os.getenv('ISAAC_GPU_INDEX','0')),physics_gpu=0,limit_cpu_threads=4,create_new_stage=False,
        extra_args=['--/app/vulkan=true','--/renderer/multiGpu/enabled=false',*json.loads(os.getenv('PRB_ISAAC_EXTRA_ARGS_JSON','[]'))]))
    report=dict(status='ERROR',parameters={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},source_sample=sample,
        scope='Authored full open-inspect-recap cycle; clamped jar and Cartesian parallel jaws; compliant thread proxy; source endpoint/fidelity not certified.',
        object_pose_commands_after_initialization=0,hand_attachments=0,jar_bench_clamp=True,external_object_forces='Declared equal/opposite jar-lid compliant screw only',
        checker_version=VERSION,frozen_gates=GATES,thread_configuration=THREAD,source_persona='N/A',source_motion_fidelity='NOT VALIDATED')
    env=None;planner=None
    try:
        import omni.usd,omni.physx
        from isaacsim.core.api import World
        from isaacsim.core.prims import RigidPrim,Articulation
        from isaacsim.core.simulation_manager import SimulationManager
        SimulationManager.enable_usd_notice_handler(True);path=build(a.out);omni.usd.get_context().open_stage(str(path))
        for _ in range(10):app.update()
        stage=omni.usd.get_context().get_stage();stage.SetEditTarget(stage.GetSessionLayer())
        world=World(physics_dt=DT,rendering_dt=1/60,physics_prim_path='/World/Physics',device='cpu')
        robot=world.scene.add(Articulation('/World/Actuator',name='robot'))
        bodies={n:world.scene.add(RigidPrim('/World/Objects/'+n,name=n,reset_xform_properties=False,track_contact_forces=True,
            contact_filter_prim_paths_expr=['/World/Actuator/left','/World/Actuator/right','/World/Objects/jar'],max_contact_count=4096)) for n in ['jar','lid']}
        wrist=world.scene.add(RigidPrim('/World/Actuator/wrist',name='wrist',reset_xform_properties=False))
        jaws=world.scene.add(RigidPrim(['/World/Actuator/left','/World/Actuator/right'],name='jaws',reset_xform_properties=False))
        world.reset();robot.set_joint_positions(np.zeros((1,robot.num_dof),np.float32));robot.set_joint_velocities(np.zeros((1,robot.num_dof),np.float32))
        sim=omni.physx.get_physx_simulation_interface();env=Environment(a,robot,bodies,wrist,jaws,sim);env.sample()
        if a.mode=='astra':
            from v2d_autonomous_policy import AutonomousPlanner,schema,run_loop
            if a.planner_spool is None:raise ValueError('Planner spool required')
            task=attach_context(dict(key=f'v2d_clip{a.clip}_jar_cycle_components',clip_id=a.clip,
                instruction='Open this jar, lift the lid clear, and close it again.',source_action_label=sample['action'],
                persona=persona(a.persona),skills=env.skills,scope=report['scope'],success_criteria=GATES,
                termination_contract='measured_task_and_designed_persona_v1'),context)
            sch=schema(list(env.skills),['lid'],['jar']);sch['properties']['steps']['items']['properties']['action']['properties']['grip_scale']={'type':'number','enum':[1.]}
            planner=AutonomousPlanner(a.planner_spool,task,sch,max_decisions=a.max_decisions)
            report['autonomy']=run_loop(env,planner,max_actions=24,max_sim_seconds=100,terminal_check=env.terminal)
            planner.close(report['autonomy']['status']);report['astra_decisions']=planner.decisions;report['model']='gpt-6-astra'
        else:
            selected=a.persona if a.mode!='wrong-persona' else ('B' if a.persona=='A' else 'A')
            skills=['hold'] if a.mode=='no-action' else ['grasp','unscrew','lift_clear']+(['hold'] if selected=='A' else [])+([] if a.mode=='wrong-action' else ['return_lid','tighten'])+['release','done']
            for skill in skills:
                action=dict(skill=skill,object='lid',target='jar',speed_scale=1.,grip_scale=1.,duration_s=2.2)
                before=env.t;r=env.execute(action);env.events.append(dict(start_s=before,end_s=env.t,action=action,result=r))
                print('CYCLE_SKILL',skill,r,flush=True)
                if r['status']!='success':break
        report.update(check(env.trace,a.clip,a.persona));report['status']='COMPLETED';report['scene_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        from scipy.spatial.transform import Rotation
        high=[f for f in env.highrate if f['t']>=env.t-.5-1e-9]
        times=np.array([f['t'] for f in high]);positions=np.array([f['position_m'] for f in high]);quats=np.array([f['quaternion_wxyz'] for f in high])
        rotations=Rotation.from_quat(quats[:,[1,2,3,0]])
        report['highrate_tail_diagnostic']=dict(sample_hz=480,frames=len(high),
            max_pose_speed_m_s=float(np.linalg.norm(np.diff(positions,axis=0)/np.diff(times)[:,None],axis=1).max()),
            max_pose_angular_speed_rad_s=float(((rotations[:-1].inv()*rotations[1:]).magnitude()/np.diff(times)).max()),
            scope='Independent final 480 Hz pose differences; SDK velocities remain in the main trace.')
    except BaseException:report['error']=traceback.format_exc();traceback.print_exc()
    finally:
        a.out.mkdir(parents=True,exist_ok=True)
        if env:
            # Keep actual outcomes and accepted decisions even on budget/error
            # exits. The original exception/status remains visible.
            report.update(check(env.trace,a.clip,a.persona))
            if planner is not None:
                report['astra_decisions']=planner.decisions
                report['model']='gpt-6-astra'
                planner.close(report.get('autonomy',{}).get('status','error'))
            (a.out/'trace.json').write_text(json.dumps(env.trace,separators=(',',':')));(a.out/'autonomous_events.json').write_text(json.dumps(env.events,indent=2))
            (a.out/'tail_highrate.json').write_text(json.dumps(list(env.highrate),separators=(',',':')))
        (a.out/'result.json').write_text(json.dumps(report,indent=2));print('JAR_CYCLE_RESULT',json.dumps(report),flush=True);app.close()
    return 0 if report['status']=='COMPLETED' else 1


if __name__=='__main__':raise SystemExit(main())
