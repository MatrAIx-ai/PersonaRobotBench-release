"""Contact-driven authored cupboard/fridge/drawer tasks for B01.

The Cartesian contact tool and parameterized furniture are declared fixtures,
not recovered participant motion or original room geometry. Only robot drives
receive commands after reset; furniture joints have passive damping only.
"""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import traceback

import numpy as np
from b01_task_catalog import ARTICULATED_IDS, component_key, registered_source, task_group
from components_board import write_json

ROOT = Path(__file__).resolve().parents[1]
ORIGIN = np.array([.95, .35, 1.2])
SCOPE = 'AUTHORED_ARTICULATED_FURNITURE_CARTESIAN_CONTACT_TOOL'
PERSONA = dict(id=None, status='N/A', reason='No validated source-persona checker for this adapter')


def contract(number):
    sample = registered_source(number, ROOT)
    frozen = ROOT/'source_sample.json'
    if frozen.exists() and json.loads(frozen.read_text()) != sample:raise ValueError('Frozen source identity mismatch')
    path = ROOT/'task_config.json'
    if not path.exists():path = ROOT/'success_check/configs/task_configs'/sample['dataset']/(sample['sample_id']+'.json')
    config = json.loads(path.read_text())
    if config['sample'] != {k: sample[k] for k in ['dataset', 'sample_id']} or config['task_group_id'] != task_group(number):
        raise ValueError('Task config identity mismatch')
    return sample, config


def make_spec(number):
    sample, config = contract(number)
    group = task_group(number); drawer = group == 'open_drawer'; fridge = 'fridge' in group
    return dict(number=number, source_sample=sample, task_group=group, checker='joint_position', goals={}, config=config,
                scope=SCOPE, persona=PERSONA, kind='drawer' if drawer else 'door', unit='m' if drawer else 'rad',
                pivot=[.4, 0., .82] if drawer else [.4, .2, .85], initial_q=1.05 if group.startswith('close') else 0.,
                leaf_height=.8 if fridge else (.12 if drawer else .4), leaf_mass=3. if fridge else 2.,
                source_motion_used=False, source_scene_reconstruction=False,
                assumptions=['Shared authored fixture per task family, not fitted source dimensions/hinges',
                             'Mounted spherical contact tip engages handle; no human hand/grasp reconstruction',
                             'Furniture joint receives no position target, pose write or external force after reset',
                             'Passive joint damping and mechanical travel limits are authored parameters'])


def handle_point(spec, q, side):
    # The 12 mm tool sphere contacts the 8 mm half-thickness handle from either side.
    local = np.array([.07 + side*.021, 0. if spec['kind']=='drawer' else -.34, .02 if spec['kind']=='drawer' else 0.])
    if spec['kind'] == 'drawer':local[0] += q
    else:
        c,s = math.cos(q),math.sin(q);local[:2] = [c*local[0]-s*local[1],s*local[0]+c*local[1]]
    return np.asarray(spec['pivot']) + local


def build_scene(path, spec):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics
    stage = Usd.Stage.CreateNew(str(path));UsdGeom.SetStageUpAxis(stage,'Z');UsdGeom.SetStageMetersPerUnit(stage,1.)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage,'/World').GetPrim())
    physics=UsdPhysics.Scene.Define(stage,'/World/Physics');physics.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1));physics.CreateGravityMagnitudeAttr(9.81)

    def body(path, pos, mass=.3):
        prim=UsdGeom.Xform.Define(stage,path).GetPrim();x=UsdGeom.Xformable(prim)
        x.AddTranslateOp().Set(Gf.Vec3d(*pos));x.AddOrientOp().Set(Gf.Quatf(1))
        UsdPhysics.RigidBodyAPI.Apply(prim);UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)
        return prim

    def box(path,pos,size,color=(.55,.63,.67),collision=True):
        cube=UsdGeom.Cube.Define(stage,path);cube.CreateSizeAttr(1.)
        cube.AddTranslateOp().Set(Gf.Vec3d(*pos));cube.AddScaleOp().Set(Gf.Vec3f(*size));cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        if collision:UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        return cube

    pivot=spec['pivot'];base=body('/World/Furniture/base',pivot)
    UsdPhysics.ArticulationRootAPI.Apply(base)
    fixed=UsdPhysics.FixedJoint.Define(stage,'/World/Furniture/fixed');fixed.CreateBody1Rel().SetTargets([base.GetPath()]);fixed.CreateLocalPos0Attr().Set(Gf.Vec3f(*pivot))
    leaf=body('/World/Furniture/leaf',pivot,spec['leaf_mass'])
    drawer=spec['kind']=='drawer'
    joint=(UsdPhysics.PrismaticJoint if drawer else UsdPhysics.RevoluteJoint).Define(stage,'/World/Furniture/target_joint')
    joint.CreateBody0Rel().SetTargets([base.GetPath()]);joint.CreateBody1Rel().SetTargets([leaf.GetPath()]);joint.CreateAxisAttr('X' if drawer else 'Z')
    joint.CreateLowerLimitAttr(0.);joint.CreateUpperLimitAttr(.38 if drawer else 105.)
    passive=UsdPhysics.DriveAPI.Apply(joint.GetPrim(),'linear' if drawer else 'angular')
    passive.CreateStiffnessAttr(0.);passive.CreateDampingAttr(6. if drawer else .8);passive.CreateMaxForceAttr(100.)
    if drawer:
        box('/World/Furniture/leaf/front',[0,0,0],[.024,.40,.12],(.61,.42,.25))
        box('/World/Furniture/leaf/bottom',[-.16,0,-.054],[.32,.38,.012],(.75,.68,.52))
        for y in [-.19,.19]:box(f'/World/Furniture/leaf/side_{int(y>0)}',[-.16,y,0],[.32,.012,.12])
        box('/World/Furniture/leaf/back',[-.32,0,0],[.012,.38,.12])
        local_y=0.;local_z=.02
    else:
        box('/World/Furniture/leaf/panel',[0,-.2,0],[.024,.40,spec['leaf_height']],(.72,.75,.77) if 'fridge' in spec['task_group'] else (.48,.62,.67))
        local_y=-.34;local_z=0.
    box('/World/Furniture/leaf/handle',[.07,local_y,local_z],[.016,.10,.025],(.15,.17,.19))
    for i,dy in enumerate([-.04,.04]):box(f'/World/Furniture/leaf/stub{i}',[.035,local_y+dy,local_z],[.07,.012,.012],(.18,.2,.22))
    # Collision-free clearance around the actual moving leaf; housing is physical.
    cx=.22;cy=0.;cz=pivot[2];height=spec['leaf_height']
    for name,pos,size in [('bottom',[cx,cy,cz-height/2-.035],[.36,.47,.025]),
                          ('top',[cx,cy,cz+height/2+.035],[.36,.47,.025]),
                          ('left',[cx,-.235,cz],[.36,.025,height+.07]),
                          ('right',[cx,.235,cz],[.36,.025,height+.07]),
                          ('back',[.035,0,cz],[.025,.47,height+.07])]:
        box('/World/Housing/'+name,pos,size,(.28,.32,.36))
    base=body('/World/ToolRobot/base',ORIGIN);UsdPhysics.ArticulationRootAPI.Apply(base)
    fixed=UsdPhysics.FixedJoint.Define(stage,'/World/ToolRobot/fixed');fixed.CreateBody1Rel().SetTargets([base.GetPath()]);fixed.CreateLocalPos0Attr().Set(Gf.Vec3f(*ORIGIN))
    last=base
    for name,axis in [('x','X'),('y','Y'),('z','Z')]:
        link=body('/World/ToolRobot/'+name,ORIGIN)
        j=UsdPhysics.PrismaticJoint.Define(stage,'/World/ToolRobot/drive_'+name)
        j.CreateBody0Rel().SetTargets([last.GetPath()]);j.CreateBody1Rel().SetTargets([link.GetPath()]);j.CreateAxisAttr(axis)
        j.CreateLowerLimitAttr(-1.5);j.CreateUpperLimitAttr(1.5)
        drive=UsdPhysics.DriveAPI.Apply(j.GetPrim(),'linear');drive.CreateTypeAttr('force')
        drive.CreateStiffnessAttr(20000.);drive.CreateDampingAttr(300.);drive.CreateMaxForceAttr(60.)
        last=link
    tip=UsdGeom.Sphere.Define(stage,'/World/ToolRobot/z/tip');tip.CreateRadiusAttr(.012);tip.CreateDisplayColorAttr([Gf.Vec3f(.9,.25,.12)]);UsdPhysics.CollisionAPI.Apply(tip.GetPrim())
    for link,pos,size in [('base',[0,0,.12],[.08,.08,.24]),('x',[0,.10,.07],[.04,.28,.04]),('y',[0,0,.06],[.04,.04,.13]),('z',[0,0,.04],[.02,.02,.06])]:
        box('/World/ToolRobot/'+link+'/carriage',pos,size,(.16,.40,.62),False)
    box('/World/Floor',[.5,0,.2],[1.5,1.3,.04],(.32,.30,.28))
    light=UsdLux.DomeLight.Define(stage,'/World/Light');light.CreateIntensityAttr(1200.)
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prim.CreateAttribute('physxRigidBody:solverPositionIterationCount',Sdf.ValueTypeNames.Int).Set(32)
            prim.CreateAttribute('physxRigidBody:solverVelocityIterationCount',Sdf.ValueTypeNames.Int).Set(8)
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            prim.CreateAttribute('physxCollision:contactOffset',Sdf.ValueTypeNames.Float).Set(.0002)
            prim.CreateAttribute('physxCollision:restOffset',Sdf.ValueTypeNames.Float).Set(0.)
    stage.GetRootLayer().Save()


class Environment:
    def __init__(self,args,spec):
        import omni.physx
        from isaacsim.core.api import World
        from isaacsim.core.prims import Articulation,RigidPrim
        self.args,self.spec=args,spec;self.time=0.;self.step=0;self.dt=1/480
        self.trace=[];self.frames=[];self.events=[];self.command=np.zeros(3,np.float32);self.phase='initial_settle'
        self.world=World(physics_dt=self.dt,rendering_dt=self.dt,physics_prim_path='/World/Physics',device='cpu')
        self.robot=self.world.scene.add(Articulation('/World/ToolRobot',name='robot'))
        self.furniture=self.world.scene.add(Articulation('/World/Furniture',name='furniture'))
        self.leaf=self.world.scene.add(RigidPrim('/World/Furniture/leaf',name='leaf',reset_xform_properties=False,
            track_contact_forces=True,contact_filter_prim_paths_expr=['/World/ToolRobot/z'],max_contact_count=4096))
        self.world.reset();self.robot.set_joint_positions(self.command[None]);self.robot.set_joint_velocities(np.zeros((1,3),np.float32))
        self.furniture.set_joint_positions(np.array([[spec['initial_q']]],np.float32));self.furniture.set_joint_velocities(np.zeros((1,1),np.float32))
        if list(self.robot.dof_names)!=['drive_x','drive_y','drive_z'] or list(self.furniture.dof_names)!=['target_joint']:
            raise RuntimeError('Unexpected articulation DOF mapping')
        self.sim=omni.physx.get_physx_simulation_interface();self.contact_impulse=0.;self.peak_contact=0.
        self.move(self.command,1.,'initial_settle');self.initial=copy.deepcopy(self.frames[-1])
        if abs(self.initial['measurements']['joint_position']['value']-spec['initial_q'])>.01:
            raise RuntimeError('Furniture moved during initial settling')

    def advance(self,q):
        self.robot.set_joint_position_targets(np.asarray(q,np.float32)[None]);self.sim.simulate(self.dt,self.time);self.sim.fetch_results()
        self.time+=self.dt;self.step+=1
        force=float(np.linalg.norm(np.asarray(self.leaf.get_contact_force_matrix(dt=self.dt))))
        self.contact_impulse+=force*self.dt;self.peak_contact=max(self.peak_contact,force)
        if self.step%8==0:
            from interaction_scoring import signal
            pos,quat=self.leaf.get_world_poses();joint=float(self.furniture.get_joint_positions()[0,0]);speed=float(self.furniture.get_joint_velocities()[0,0])
            if not np.isfinite(np.r_[pos.ravel(),quat.ravel(),joint,speed,force]).all():raise RuntimeError('Nonfinite physics measurement')
            self.frames.append(dict(t=self.time,measurements={'joint_position':signal(joint,self.spec['unit'])}))
            self.trace.append(dict(t=self.time,phase=self.phase,robot_q=self.robot.get_joint_positions()[0].tolist(),joint_position=joint,joint_velocity=speed,
                leaf_position=pos[0].tolist(),leaf_quaternion_wxyz=quat[0].tolist(),tool_contact_N=force))

    def move(self,target,seconds,phase):
        self.phase=phase;start=self.robot.get_joint_positions()[0].copy();target=np.asarray(target,np.float32)
        steps=max(1,round(seconds/self.dt))
        for i in range(steps):
            w=(i+1)/steps;w=w*w*(3-2*w);self.advance(start*(1-w)+target*w)
        self.command=target.copy()

    def check(self):
        from interaction_scoring import score
        return score(self.spec,self.spec['config'],self.initial,self.frames)

    def observe(self):
        return dict(time_s=self.time,clip_id=self.args.clip,source_sample=self.spec['source_sample'],persona=PERSONA,scope=SCOPE,
            joint_position=self.trace[-1]['joint_position'],joint_unit=self.spec['unit'],joint_velocity=self.trace[-1]['joint_velocity'],
            finished_task_checker=self.check()[0],tool_contact_N=self.trace[-1]['tool_contact_N'],
            control='open_step/close_step physically contacts the handle and moves at most 0.12 m for a drawer or 0.40 rad for a door. Observe to inspect settling. done ends the episode.',
            remaining_sim_seconds=max(0.,100.-self.time),remaining_decisions=self.args.max_decisions-len(self.planner.decisions) if hasattr(self,'planner') else self.args.max_decisions)

    def execute(self,action):
        skill=action['skill']
        if skill=='done':return dict(status='success',finished=True,task_checker=self.check()[0])
        if skill=='observe':
            self.move(self.command,float(action['duration_s']),'observe');return dict(status='success')
        if skill not in ('open_step','close_step') or action['object']!='furniture' or action['target']!='handle':
            return dict(status='failed',reason='Unsupported action or target')
        direction=1 if skill=='open_step' else -1;side=-direction;speed=float(action['speed_scale'])
        q0=float(self.furniture.get_joint_positions()[0,0]);step=.12 if self.spec['kind']=='drawer' else .40
        q1=float(np.clip(q0+direction*step,0.,.34 if self.spec['kind']=='drawer' else 1.6))
        if abs(q1-q0)<.005:return dict(status='failed',reason='Mechanical travel limit reached')
        start=handle_point(self.spec,q0,side)
        clearance=max(self.spec['pivot'][2]+self.spec['leaf_height']/2+.12,1.15)
        current=ORIGIN+self.command
        self.move(np.array([current[0],current[1],clearance])-ORIGIN,.5/speed,'retract')
        self.move(np.array([start[0],start[1],clearance])-ORIGIN,.7/speed,'align')
        self.move(start-ORIGIN,.6/speed,'engage')
        self.phase=skill;steps=round(3./speed/self.dt)
        for i in range(steps):
            w=(i+1)/steps;w=w*w*(3-2*w)
            self.advance(handle_point(self.spec,q0*(1-w)+q1*w,side)-ORIGIN)
        self.command=handle_point(self.spec,q1,side)-ORIGIN
        current=ORIGIN+self.command
        self.move(np.array([current[0],current[1],clearance])-ORIGIN,.6/speed,'release')
        self.move(self.command,.6,'settle')
        q=float(self.furniture.get_joint_positions()[0,0]);change=direction*(q-q0)
        return dict(status='success' if change>step*.5 else 'failed',joint_position=q,measured_change=change,contact_impulse_Ns=self.contact_impulse)

    def record(self,events):
        self.events=events;write_json(self.args.out/'execution_events.json',events)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--clip',type=int,choices=ARTICULATED_IDS,required=True)
    p.add_argument('--mode',choices=['astra','reference','no-action','wrong-action'],required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--planner-spool',type=Path);p.add_argument('--max-decisions',type=int,default=12)
    a=p.parse_args();a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=False);spec=make_spec(a.clip);write_json(a.out/'scene.json',spec)
    from isaacsim import SimulationApp
    gpu=int(os.environ.get('ISAAC_GPU_INDEX','0'));app=SimulationApp(dict(headless=True,multi_gpu=False,active_gpu=gpu,physics_gpu=gpu,limit_cpu_threads=8,create_new_stage=False,
        extra_args=['--/app/vulkan=true','--/renderer/multiGpu/enabled=false','--/renderer/asyncInit=false']))
    env=planner=None
    report=dict(clip_id=a.clip,parameters={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},source_sample=spec['source_sample'],scope=SCOPE,
        persona_evaluation_scope='task_only_no_persona_checker',source_persona_evaluation='N/A',persona_checker={'outcome':'N/A','reason':PERSONA['reason']},
        source_motion_status='NOT_RECONSTRUCTED',sample_acceptance='IN_PROGRESS',seed=None,seed_note='Unseeded deterministic authored initial state',
        target_joint_commands_after_reset=0,object_pose_updates_after_reset=0,external_object_forces=0,robot_object_constraints=0,status='FAILED')
    try:
        import omni.usd
        build_scene(a.out/'initial.usda',spec);omni.usd.get_context().open_stage(str(a.out/'initial.usda'))
        for _ in range(8):app.update()
        env=Environment(a,spec)
        if a.mode=='astra':
            from v2d_autonomous_policy import AutonomousPlanner,schema,run_loop
            if a.planner_spool is None:raise ValueError('--planner-spool is required')
            task=dict(key=component_key(a.clip),clip_id=a.clip,source_sample=spec['source_sample'],instruction=spec['source_sample']['action'],
                persona=PERSONA,scope=SCOPE,assumptions=spec['assumptions'],success_criteria=spec['config'],skill_contract=env.observe()['control'])
            from component_source_context import load_context, attach_context
            task = attach_context(task, load_context(Path(__file__).resolve().parents[1], a.clip))
            planner=AutonomousPlanner(a.planner_spool,task,schema(['open_step','close_step','observe','done'],['furniture'],['handle']),max_decisions=a.max_decisions)
            env.planner=planner;report['loop']=run_loop(env,planner,max_actions=30,max_sim_seconds=100.)
        elif a.mode=='reference':
            skill='close_step' if spec['task_group'].startswith('close') else 'open_step'
            for _ in range(3 if skill=='close_step' else 2):
                action=dict(skill=skill,object='furniture',target='handle',speed_scale=1.)
                start=env.time;result=env.execute(action);env.events.append(dict(start_s=start,end_s=env.time,action=action,result=result))
                print('ARTICULATED_ACTION',json.dumps(result),flush=True)
        elif a.mode=='wrong-action':
            env.move([0.,-.1,0.],3.,'wrong_action_away_from_handle');env.move([0.,0.,0.],3.,'wrong_action_away_from_handle')
        env.move(env.command,1.,'completion_window');report['status']='EXECUTED'
    except Exception as exc:
        report.update(error=repr(exc),traceback=traceback.format_exc());print(report['traceback'],flush=True)
    finally:
        if planner:
            report['astra_decisions']=planner.decisions;planner.close('failed' if report.get('error') else 'completed')
        if env and env.trace:
            result,bound,data=env.check();report.update(task_checker=result,final_joint_position=env.trace[-1]['joint_position'],
                max_joint_speed=max(abs(r['joint_velocity']) for r in env.trace),peak_tool_contact_N=env.peak_contact,contact_impulse_Ns=env.contact_impulse,
                physics_validation='PASS' if max(abs(r['joint_velocity']) for r in env.trace)<10 else 'FAIL_RUNAWAY_DYNAMICS',final_sim_seconds=env.time)
            for name,value in [('trace.json',env.trace),('measurements.json',env.frames),('checker_config.json',bound),('checker_input.json',data),('execution_events.json',env.events)]:write_json(a.out/name,value)
        write_json(a.out/'verification.json',report);print('ARTICULATED_RESULT',json.dumps({k:v for k,v in report.items() if k not in ('loop','astra_decisions')}),flush=True);app.close()
    return 1 if report.get('error') else 0


if __name__=='__main__':raise SystemExit(main())
