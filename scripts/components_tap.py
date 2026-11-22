"""A passive hinged tap operated by contact with a joint-driven Cartesian tool.

Authored mechanical valve fixture, not original kitchen/hand reconstruction.
No post-initialization tap pose/angle commands, fluid claims or scripted model
fallback. Model choices select bounded physical skills through the team broker.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import traceback
import numpy as np
from components_tap_metrics import CLIPS,LIMIT,HOME,GATES,VERSION,goal,persona,check

ROOT=Path(__file__).resolve().parents[1]
DT=1/240


def build(out):
    from pxr import Gf,Usd,UsdGeom,UsdLux,UsdPhysics,UsdShade,PhysxSchema
    from build_interaction_scenes import body,shape,xform
    from build_missing_task_models import camera
    stage=Usd.Stage.CreateNew(str(out/'initial.usda'));stage.SetDefaultPrim(xform(stage,'/World').GetPrim())
    UsdGeom.SetStageUpAxis(stage,'Z');UsdGeom.SetStageMetersPerUnit(stage,1.)
    scene=UsdPhysics.Scene.Define(stage,'/World/Physics');scene.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1));scene.CreateGravityMagnitudeAttr(9.81)
    PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim()).CreateEnableCCDAttr(True)
    mat=UsdShade.Material.Define(stage,'/World/Friction');m=UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    m.CreateStaticFrictionAttr(.5);m.CreateDynamicFrictionAttr(.4);m.CreateRestitutionAttr(0.)
    UsdLux.DomeLight.Define(stage,'/World/Light').CreateIntensityAttr(1800)
    shape(stage,'/World/Floor',(0,0,-.05),(4,4,.1),(.65,.69,.73))
    shape(stage,'/World/Counter',(0,0,.70),(1.2,.8,.08),(.52,.48,.42))
    shape(stage,'/World/Sink',(0,.19,.755),(.4,.26,.02),(.3,.34,.38),collision=False)
    shape(stage,'/World/Spout',(0,.09,.88),(.022,.18,.025),(.55,.58,.61))
    body(stage,'/World/Tap/base',(0,0,.83),.5)
    shape(stage,'/World/Tap/base/housing',(0,0,0),(.025,.025,.16),(.55,.58,.61),'cylinder')
    anchor=UsdPhysics.FixedJoint.Define(stage,'/World/Tap/anchor');anchor.CreateBody1Rel().SetTargets(['/World/Tap/base']);anchor.CreateLocalPos0Attr(Gf.Vec3f(0,0,.83));UsdPhysics.ArticulationRootAPI.Apply(anchor.GetPrim())
    body(stage,'/World/Tap/lever',(0,0,.93),.08)
    shape(stage,'/World/Tap/lever/handle',(.06,0,0),(.12,.02,.018),(.28,.48,.66))
    joint=UsdPhysics.RevoluteJoint.Define(stage,'/World/Tap/valve');joint.CreateAxisAttr('Z');joint.CreateBody0Rel().SetTargets(['/World/Tap/base']);joint.CreateBody1Rel().SetTargets(['/World/Tap/lever'])
    joint.CreateLocalPos0Attr(Gf.Vec3f(0,0,.10));joint.CreateLocalPos1Attr(Gf.Vec3f(0,0,0));joint.CreateLowerLimitAttr(0.);joint.CreateUpperLimitAttr(60.)
    PhysxSchema.PhysxJointAPI.Apply(joint.GetPrim()).CreateJointFrictionAttr(.02)
    damping=UsdPhysics.DriveAPI.Apply(joint.GetPrim(),'angular');damping.CreateStiffnessAttr(0.);damping.CreateDampingAttr(.03);damping.CreateTargetVelocityAttr(0.)
    prev='/World/Actuator/base';body(stage,prev,HOME,.2);PhysxSchema.PhysxRigidBodyAPI.Apply(stage.GetPrimAtPath(prev)).CreateDisableGravityAttr(True)
    anchor=UsdPhysics.FixedJoint.Define(stage,'/World/Actuator/anchor');anchor.CreateBody1Rel().SetTargets([prev]);anchor.CreateLocalPos0Attr(Gf.Vec3f(*map(float,HOME)));UsdPhysics.ArticulationRootAPI.Apply(anchor.GetPrim())
    for axis in 'XYZ':
        path='/World/Actuator/link_'+axis;body(stage,path,HOME,.1);PhysxSchema.PhysxRigidBodyAPI.Apply(stage.GetPrimAtPath(path)).CreateDisableGravityAttr(True)
        j=UsdPhysics.PrismaticJoint.Define(stage,'/World/Actuator/joint_'+axis);j.CreateAxisAttr(axis);j.CreateBody0Rel().SetTargets([prev]);j.CreateBody1Rel().SetTargets([path]);j.CreateLowerLimitAttr(-.6);j.CreateUpperLimitAttr(.6)
        drive=UsdPhysics.DriveAPI.Apply(j.GetPrim(),'linear');drive.CreateStiffnessAttr(40000.);drive.CreateDampingAttr(400.);drive.CreateMaxForceAttr(10.)
        prev=path
    shape(stage,prev+'/pusher',(0,0,0),(.012,.012,.03),(.85,.55,.22),'cylinder')
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            api=PhysxSchema.PhysxCollisionAPI.Apply(prim);api.CreateContactOffsetAttr(.001);api.CreateRestOffsetAttr(0.)
    camera(stage,(1.2,-1.4,1.8),(0,0,.85),focal=38)
    stage.GetRootLayer().Save()
    return out/'initial.usda'


class TapEnvironment:
    def __init__(self,a,robot,tap,tool,lever,sim):
        self.a,self.robot,self.tap,self.tool,self.lever,self.sim=a,robot,tap,tool,lever,sim
        self.t=0.;self.n=0;self.trace=[];self.events=[];self.command=HOME.copy()
        self.skills={'turn_on':'Use contact to rotate the passive handle to its open stop, then withdraw.',
            'turn_off':'Use contact to rotate the passive handle to its closed stop, then withdraw.',
            'hold':'Hold current tool targets for duration_s; at the initial inspection pose this can implement the authored pause.',
            'observe':'Observe measured valve/tool state without advancing simulated time.','done':'End after a measured settling interval.'}
    def sample(self):
        p,q=self.tool.get_world_poses();v=self.tool.get_velocities()[0]
        f=float(np.linalg.norm(self.lever.get_contact_force_matrix(dt=DT)))
        angle=float(self.tap.get_joint_positions()[0,0]);velocity=float(self.tap.get_joint_velocities()[0,0])
        row=dict(t=self.t,angle_rad=angle,angular_velocity_rad_s=velocity,contact_force_n=f,
            tool_position_m=p[0].tolist(),tool_quaternion_wxyz=q[0].tolist(),tool_speed_m_s=float(np.linalg.norm(v[:3])))
        if not self.trace or self.trace[-1]['t']<self.t-1e-10:self.trace.append(row)
        return row
    def move(self,position,seconds):
        begin=self.command.copy();target=np.asarray(position,float);steps=max(1,round(seconds/DT))
        for k in range(steps):
            u=(k+1)/steps;u=u*u*(3-2*u);position=begin+(target-begin)*u
            q=np.array([position['XYZ'.index(name[-1])]-HOME['XYZ'.index(name[-1])] for name in self.robot.dof_names],np.float32)
            self.robot.set_joint_position_targets(q[None,:]);self.sim.simulate(DT,self.t);self.sim.fetch_results();self.n+=1;self.t=self.n*DT
            if self.n%8==0:self.sample()
        self.command=target;self.sample()
    def observe(self):
        row=self.sample();return dict(time_s=self.t,valve_angle_rad=row['angle_rad'],valve_velocity_rad_s=row['angular_velocity_rad_s'],
            tool_position_m=row['tool_position_m'],current_user=self.a.persona,persona=persona(self.a.persona),
            target_angle_rad=goal(self.a.clip),valve_state_proxy='open' if row['angle_rad']>.95 else 'closed' if row['angle_rad']<.05 else 'intermediate')
    def execute(self,action):
        skill=action['skill'];duration=float(action['duration_s']);scale=float(action['speed_scale'])
        if action['grip_scale']!=1.:return dict(status='failed',reason='Mounted pusher has fixed grip_scale 1.0')
        if skill=='hold':self.move(self.command,duration)
        elif skill in ('turn_on','turn_off'):
            current=float(self.tap.get_joint_positions()[0,0]);target=LIMIT if skill=='turn_on' else 0.
            sign=1 if target>current else -1
            def polar(angle,z=.93):return np.array([.095*np.cos(angle),.095*np.sin(angle),z])
            start=current-sign*.45
            self.move(polar(start,1.14),.6/scale);self.move(polar(start),.6/scale)
            self.move(polar(current-sign*.25),.3/scale)
            for angle in np.linspace(current,target+sign*.05,36)[1:]:self.move(polar(angle-sign*.25),.06/scale)
            self.move(self.command+np.array([0,0,.21]),.5/scale);self.move(HOME,.6/scale);self.move(HOME,.65)
        elif skill=='observe':pass
        elif skill=='done':self.move(self.command,.6);return dict(status='success',finished=True)
        else:return dict(status='failed',reason='Unsupported skill')
        return dict(status='success',measured_angle_rad=float(self.tap.get_joint_positions()[0,0]))
    def record(self,events):self.events=list(events)
    def terminal(self):
        result=check(self.trace,self.a.clip,self.a.persona)
        return result if all(result[k]['outcome']=='PASS' for k in ('task_checker','persona_checker','physical_quality')) else None


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--clip',type=int,choices=CLIPS,required=True)
    p.add_argument('--mode',choices=['reference','no-action','wrong-action','wrong-persona','astra'],required=True)
    p.add_argument('--persona',choices=['A','B'],default='A');p.add_argument('--out',type=Path,required=True)
    p.add_argument('--planner-spool',type=Path);p.add_argument('--max-decisions',type=int,default=4)
    a=p.parse_args()
    from v2d_source_user import source_rows
    source,_,_,_=source_rows(a.clip,ROOT)
    if (source['sample_id'],source['action'])!=CLIPS[a.clip]:raise ValueError('Clip/semantic source binding mismatch')
    from component_source_context import load_context,attach_context
    context=load_context(ROOT,a.clip) if a.mode=='astra' else None
    a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=False)
    report=dict(status='ERROR',parameters={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
        source_sample=source,scope='Authored Cartesian contact-driven valve fixture. No liquid, source scene, source hand or style reconstruction.',
        checker_version=VERSION,frozen_gates=GATES,source_persona='N/A',source_motion_fidelity='NOT VALIDATED',
        tap_pose_commands_after_initialization=0,external_tap_forces=0,model='gpt-6-astra' if a.mode=='astra' else None)
    from isaacsim import SimulationApp
    extra=json.loads(os.getenv('PRB_ISAAC_EXTRA_ARGS_JSON','[]'))
    app=SimulationApp(dict(headless=True,multi_gpu=False,active_gpu=int(os.getenv('ISAAC_GPU_INDEX','0')),physics_gpu=0,limit_cpu_threads=4,create_new_stage=False,
        extra_args=['--/app/vulkan=true','--/renderer/multiGpu/enabled=false',*extra]))
    env=None;planner=None
    try:
        import omni.usd,omni.physx
        from isaacsim.core.api import World
        from isaacsim.core.prims import Articulation,RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager
        SimulationManager.enable_usd_notice_handler(True)
        path=build(a.out);omni.usd.get_context().open_stage(str(path))
        for _ in range(10):app.update()
        stage=omni.usd.get_context().get_stage();stage.SetEditTarget(stage.GetSessionLayer())
        world=World(physics_dt=DT,rendering_dt=1/60,physics_prim_path='/World/Physics',device='cpu')
        robot=world.scene.add(Articulation('/World/Actuator',name='robot'));tap=world.scene.add(Articulation('/World/Tap',name='tap'))
        tool=world.scene.add(RigidPrim('/World/Actuator/link_Z',name='tool',reset_xform_properties=False))
        lever=world.scene.add(RigidPrim('/World/Tap/lever',name='lever',reset_xform_properties=False,track_contact_forces=True,contact_filter_prim_paths_expr=['/World/Actuator/link_Z'],max_contact_count=4096))
        world.reset();robot.set_joint_positions(np.zeros((1,robot.num_dof),np.float32));robot.set_joint_velocities(np.zeros((1,robot.num_dof),np.float32))
        tap.set_joint_positions(np.array([[LIMIT-goal(a.clip)]],np.float32));tap.set_joint_velocities(np.zeros((1,1),np.float32))
        sim=omni.physx.get_physx_simulation_interface()
        for i in range(120):sim.simulate(DT,i*DT);sim.fetch_results()
        env=TapEnvironment(a,robot,tap,tool,lever,sim);env.sample()
        if a.mode=='astra':
            from v2d_autonomous_policy import AutonomousPlanner,schema,run_loop
            if a.planner_spool is None:raise ValueError('Planner spool required')
            task=attach_context(dict(key=f'v2d_clip{a.clip}_tap_components',clip_id=a.clip,instruction=source['action'],
                persona=persona(a.persona),skills=env.skills,scope=report['scope'],success_criteria=GATES,
                target_angle_rad=goal(a.clip),termination_contract='measured_task_and_designed_persona_v1'),context)
            sch=schema(list(env.skills),['tap'],['valve']);sch['properties']['steps']['items']['properties']['action']['properties']['grip_scale']={'type':'number','enum':[1.]}
            planner=AutonomousPlanner(a.planner_spool,task,sch,max_decisions=a.max_decisions)
            report['autonomy']=run_loop(env,planner,max_actions=20,max_sim_seconds=80,terminal_check=env.terminal)
            planner.close(report['autonomy']['status']);report['astra_decisions']=planner.decisions
        elif a.mode=='no-action':env.move(HOME,4.)
        else:
            chosen=a.persona if a.mode!='wrong-persona' else ('B' if a.persona=='A' else 'A')
            actions=[]
            if chosen=='A':actions.append('hold')
            correct='turn_on' if goal(a.clip)>0 else 'turn_off'
            actions.append(('turn_off' if correct=='turn_on' else 'turn_on') if a.mode=='wrong-action' else correct)
            for skill in actions:
                action=dict(skill=skill,object='tap',target='valve',speed_scale=1.,grip_scale=1.,duration_s=2.)
                before=env.t;result=env.execute(action);env.events.append(dict(start_s=before,end_s=env.t,action=action,result=result))
        report.update(check(env.trace,a.clip,a.persona));report['status']='COMPLETED'
        report['scene_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    except BaseException:
        report['error']=traceback.format_exc();traceback.print_exc()
    finally:
        if env:
            (a.out/'trace.json').write_text(json.dumps(env.trace,separators=(',',':')))
            (a.out/'autonomous_events.json').write_text(json.dumps(env.events,indent=2))
        (a.out/'result.json').write_text(json.dumps(report,indent=2));print('TAP_RESULT',json.dumps(report),flush=True);app.close()
    return 0 if report['status']=='COMPLETED' else 1


if __name__=='__main__':raise SystemExit(main())
