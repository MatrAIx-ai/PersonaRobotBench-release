"""Explicit 501 auxiliary native G1 cupboard probe; no model admission.

The original passive cupboard and task checker remain authoritative. This
pitched rigid tool is an authored controller experiment, not source motion.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import traceback

import numpy as np
from scipy.spatial.transform import Rotation
import components_articulated as fixture
from components_articulated_g1 import NativeEnvironment, matrix
from components_g1_mounted_tool import PALM, plan_joint_path, palm_for_tool, tool_from_palm, sample_joint_path

ROOT = Path(__file__).resolve().parents[1]
SCOPE = 'AUTHORED_501_FIXED_BASE_G1_PITCHED_PALM_CONTACT_PROBE'

def build_native_scene(path, spec):
    """Explicit501 geometry; retain all furniture and original checker properties."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
    from interaction_geometry import joint_graph, forward_kinematics, palm_ik, author_pose
    robot_x, robot_y, mount_length, park_idle = .85, .12, .30, True
    if spec["number"] != 501:
        raise ValueError("Native articulated adapter is scoped to501 only")
    fixture.build_scene(path, spec)
    stage = Usd.Stage.Open(str(path))
    baseline = {str(p.GetPath()): {a.GetName(): str(a.Get()) for a in p.GetAttributes()}
                for p in stage.Traverse() if str(p.GetPath()).startswith(('/World/Furniture', '/World/Housing', '/World/Floor'))}
    stage.RemovePrim('/World/ToolRobot')
    source = ROOT/'motion_player/task_models/shared/environment.usda'
    robot = UsdGeom.Xform.Define(stage, '/World/Robot')
    robot.GetPrim().GetReferences().AddReference(str(source), '/World/Robot')
    for _ in range(5):
        for prim in Usd.PrimRange(robot.GetPrim()):
            if prim.IsInstanceable(): prim.SetInstanceable(False)
    r = Rotation.from_euler('z', np.pi).as_matrix()
    placement = matrix(r, [robot_x, robot_y, .22])
    original = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(robot.GetPrim())).T
    robot.MakeMatrixXform().Set(Gf.Matrix4d((placement@original).T.tolist()))
    anchor = UsdPhysics.FixedJoint(stage.GetPrimAtPath('/World/Robot/TaskBaseAnchor'))
    anchor.CreateLocalPos0Attr(Gf.Vec3f(*(placement@np.r_[np.array(anchor.GetLocalPos0Attr().Get()), 1.])[:3]))
    anchor.CreateLocalRot0Attr(Gf.Quatf(0., Gf.Vec3f(0, 0, 1)))
    names = [p.GetName() for p in Usd.PrimRange(robot.GetPrim()) if p.IsA(UsdPhysics.RevoluteJoint)]
    q = {p.GetName(): math.radians(p.GetAttribute('state:angular:physics:position').Get())
         for p in Usd.PrimRange(robot.GetPrim()) if p.IsA(UsdPhysics.RevoluteJoint)}
    assert len(q) == 43
    graph = joint_graph(stage)
    initial_palm = forward_kinematics(*graph, q)[PALM]
    home = np.array([.65, -.05, 1.15])
    offset = np.array([0., 0., -mount_length])
    q, error = palm_ik(stage, q, 'left', home-offset, initial_palm[:3, :3], graph, movable_waist=True)
    if error['position_m'] > .001 or error['rotation_rad'] > .01:
        raise RuntimeError('Initial native home infeasible: '+str(error))
    idle = None
    if park_idle:
        right = forward_kinematics(*graph, q)['/World/Robot/right_hand/right_hand_palm_link']
        idle = dict(position=np.array([robot_x,robot_y+.35,1.22]),rotation=right[:3,:3])
        q,park_error=palm_ik(stage,q,'right',idle['position'],idle['rotation'],graph,movable_waist=False)
        if park_error['position_m']>.001 or park_error['rotation_rad']>.01:
            raise RuntimeError('Idle arm park infeasible: '+str(park_error))
    poses = forward_kinematics(*graph, q); palm = poses[PALM]
    author_pose(stage, poses)
    for prim in Usd.PrimRange(robot.GetPrim()):
        if not prim.IsA(UsdPhysics.RevoluteJoint): continue
        degrees = math.degrees(q[prim.GetName()])
        UsdPhysics.DriveAPI.Get(prim, 'angular').CreateTargetPositionAttr(degrees)
        prim.GetAttribute('state:angular:physics:position').Set(degrees)
    tool = UsdGeom.Xform.Define(stage, '/World/NativeContactTool')
    tool.AddTranslateOp().Set(Gf.Vec3d(*home)); tool.AddOrientOp().Set(Gf.Quatf(1.))
    UsdPhysics.RigidBodyAPI.Apply(tool.GetPrim())
    UsdPhysics.MassAPI.Apply(tool.GetPrim()).CreateMassAttr(.10)
    tip = UsdGeom.Sphere.Define(stage, '/World/NativeContactTool/tip')
    tip.CreateRadiusAttr(.012); tip.CreateDisplayColorAttr([Gf.Vec3f(.9,.25,.12)])
    UsdPhysics.CollisionAPI.Apply(tip.GetPrim())
    shaft = UsdGeom.Cylinder.Define(stage, '/World/NativeContactTool/shaft')
    shaft.CreateRadiusAttr(.005); shaft.CreateHeightAttr(mount_length-.012); shaft.CreateAxisAttr('Z')
    shaft.AddTranslateOp().Set(Gf.Vec3d(0,0,(mount_length+.012)/2))
    shaft.CreateDisplayColorAttr([Gf.Vec3f(.3,.35,.4)])
    UsdPhysics.CollisionAPI.Apply(shaft.GetPrim())
    for prim in (tip.GetPrim(), shaft.GetPrim()):
        prim.CreateAttribute('physxCollision:contactOffset', Sdf.ValueTypeNames.Float).Set(.0002)
        prim.CreateAttribute('physxCollision:restOffset', Sdf.ValueTypeNames.Float).Set(0.)
    local = palm[:3, :3].T@(home-palm[:3, 3]); mount_rotation = palm[:3, :3].T
    mount = UsdPhysics.FixedJoint.Define(stage, '/World/NativeContactToolMount')
    mount.CreateBody0Rel().SetTargets([PALM]); mount.CreateBody1Rel().SetTargets([tool.GetPath()])
    mount.CreateLocalPos0Attr(Gf.Vec3f(*local))
    quat = Rotation.from_matrix(mount_rotation).as_quat()
    mount.CreateLocalRot0Attr(Gf.Quatf(float(quat[3]), Gf.Vec3f(*quat[:3])))
    mount.CreateExcludeFromArticulationAttr(False)
    rotation = Rotation.from_euler('y',25,degrees=True).as_matrix(); home = np.array([.65,-.05,1.15])
    old_palm = forward_kinematics(*graph,q)[PALM]
    q,error = palm_ik(stage,q,'left',home+rotation@np.array([0.,0.,.30]),old_palm[:3,:3],graph,movable_waist=True)
    if error['position_m']>.0002 or error['rotation_rad']>.002:
        raise RuntimeError('Pitched home infeasible: '+str(error))
    q,idle_error = palm_ik(stage,q,'right',idle['position'],idle['rotation'],graph,movable_waist=False)
    if idle_error['position_m']>.001 or idle_error['rotation_rad']>.01:
        raise RuntimeError('Pitched idle park infeasible: '+str(idle_error))
    poses = forward_kinematics(*graph,q); palm = poses[PALM]; author_pose(stage,poses)
    for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')):
        if prim.IsA(UsdPhysics.RevoluteJoint):
            degrees=math.degrees(q[prim.GetName()]); UsdPhysics.DriveAPI.Get(prim,'angular').CreateTargetPositionAttr(degrees)
            prim.GetAttribute('state:angular:physics:position').Set(degrees)
    tool=UsdGeom.Xformable(stage.GetPrimAtPath('/World/NativeContactTool'))
    tool_matrix=np.eye(4);tool_matrix[:3,:3]=rotation;tool_matrix[:3,3]=home
    tool.MakeMatrixXform().Set(Gf.Matrix4d(tool_matrix.T.tolist()))
    local=palm[:3,:3].T@(home-palm[:3,3]); mount_rotation=palm[:3,:3].T@rotation
    joint=UsdPhysics.FixedJoint(stage.GetPrimAtPath('/World/NativeContactToolMount'))
    joint.CreateLocalPos0Attr(Gf.Vec3f(*local));quat=Rotation.from_matrix(mount_rotation).as_quat()
    joint.CreateLocalRot0Attr(Gf.Quatf(float(quat[3]),Gf.Vec3f(*quat[:3])))
    after = {str(p.GetPath()): {a.GetName(): str(a.Get()) for a in p.GetAttributes()}
             for p in stage.Traverse() if str(p.GetPath()).startswith(('/World/Furniture', '/World/Housing', '/World/Floor'))}
    assert baseline == after
    stage.GetRootLayer().Save()
    metadata = dict(
        robot_source=str(source), authored_robot_origin_m=[robot_x, robot_y, .22], robot_yaw_rad=np.pi,
        mounted_tool_offset_world_m=offset.tolist(), tool_mass_kg=.10, shaft_radius_m=.005,
        tip_radius_m=.012, initial_tool_position_m=home.tolist(), initial_ik_error=error,
        native_joint_count=len(q), unchanged_furniture_housing_floor_properties=True,
        idle_arm_pose_compensation=None if idle is None else {k:v.tolist() for k,v in idle.items()},
        source_motion_loaded=False, original_checker_unchanged=True,
        mount_position_palm=local.tolist(), mount_rotation_palm=mount_rotation.tolist())


    metadata.update(tool_world_rotation=rotation.tolist(), explicit_pitch_degrees=25,
        idle_arm_policy='parked_joint_targets_held', clearance_tip_z_m=1.12,
        mounted_tool_offset_world_m=(-rotation@np.array([0.,0.,.30])).tolist())
    metadata['initial_joint_positions_rad'] = q
    metadata['tool_body_path'] = '/World/NativeContactTool'
    metadata['native_joint_rate_bound_rad_s'] = .45
    metadata['velocity_feedforward'] = True
    metadata['scope'] = SCOPE
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prim.AddAppliedSchema('PhysxContactReportAPI')
            prim.CreateAttribute('physxContactReport:threshold', Sdf.ValueTypeNames.Float).Set(0.)
    stage.GetRootLayer().Save()
    spec['fixture_scope'] = spec['scope']
    spec['scope'] = SCOPE
    spec['native_g1'] = metadata
    return stage


def planning_seed(names, measured, previous):
    """Measure the IK coordinates; retain legal targets for every inactive DOF."""
    measured=np.asarray(measured,float);previous=np.asarray(previous,float)
    if len(names)!=43 or measured.shape!=(43,) or previous.shape!=(43,) or not np.isfinite(np.r_[measured,previous]).all():
        raise ValueError('Invalid native planning seed')
    active={name for name in names if (name.startswith('left_') and any(part in name for part in ('shoulder','elbow','wrist')))
        or name in ('waist_yaw_joint','waist_pitch_joint')}
    seed=measured.copy()
    for i,name in enumerate(names):
        if name not in active:seed[i]=previous[i]
    return seed,active


def _finish_path(stage, names, keys, previous, errors, binding):
    """Hold inactive motor targets and bound the complete issued target path."""
    from pxr import Usd, UsdPhysics
    keys=np.asarray(keys,float).copy();previous=np.asarray(previous,float)
    if keys.ndim!=2 or len(keys)<2 or keys.shape[1]!=43 or previous.shape!=(43,) or not np.isfinite(np.r_[keys.ravel(),previous]).all():
        raise ValueError('Invalid complete native path')
    if max(e['tool_position_m'] for e in errors)>.0002 or max(e['tool_rotation_rad'] for e in errors)>.002:
        raise RuntimeError('Native cupboard IK exceeds reviewed residual bounds')
    _,active=planning_seed(names,keys[0],previous)
    for i,name in enumerate(names):
        if name not in active:keys[:,i]=previous[i]
    # The first planner knot is a measured observation, not a constrained IK
    # solution. Keep it for Cartesian planning only: measurements may include
    # native solver excursions. Motor commands start at the prior legal target
    # and then use only solved knots, without modifying any raw observation.
    keys=np.vstack([previous,keys[1:]])
    limits={p.GetName():np.deg2rad([UsdPhysics.RevoluteJoint(p).GetLowerLimitAttr().Get(),
        UsdPhysics.RevoluteJoint(p).GetUpperLimitAttr().Get()]) for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot'))
        if p.IsA(UsdPhysics.RevoluteJoint)}
    if set(names)!=set(limits):raise ValueError('Native joint inventory mismatch')
    for i,name in enumerate(names):
        if np.any(keys[:,i]<limits[name][0]-1e-8) or np.any(keys[:,i]>limits[name][1]+1e-8):
            raise RuntimeError('Cupboard path exceeds native joint limit: '+name)
    minimum=1.5*float(np.abs(np.diff(keys,axis=0)).max())*(len(keys)-1)/.45
    return keys,minimum,errors


def plan_cupboard_line(stage,names,measured,previous,target,graph,binding):
    rotation=np.asarray(binding['tool_world_rotation'])
    seed,_=planning_seed(names,measured,previous)
    keys,_,errors=plan_joint_path(stage,names,seed,target,0.,binding['mount_position_palm'],
        binding['mount_rotation_palm'],graph,target_rotation=rotation)
    return _finish_path(stage,names,keys,previous,errors,binding)


def plan_cupboard_arc(stage,spec,names,measured,previous,q0,q1,graph,binding):
    """Rigid-pose IK follows the original handle arc; furniture stays passive."""
    from interaction_geometry import palm_ik,forward_kinematics
    validate_opening(spec,q0,q1)
    rotation=np.asarray(binding['tool_world_rotation']);mount=binding['mount_position_palm'];mount_rotation=binding['mount_rotation_palm']
    seed,_=planning_seed(names,measured,previous)
    current=dict(zip(names,seed));keys=[seed.copy()];errors=[]
    for angle in np.linspace(q0,q1,25)[1:]:
        target=fixture.handle_point(spec,angle,-1);pos,rot=palm_for_tool(target,rotation,mount,mount_rotation)
        current,_=palm_ik(stage,current,'left',pos,rot,graph,movable_waist=True)
        actual,actual_rotation=tool_from_palm(forward_kinematics(*graph,current)[PALM],mount,mount_rotation)
        errors.append(dict(tool_position_m=float(np.linalg.norm(actual-target)),
            tool_rotation_rad=float(Rotation.from_matrix(rotation.T@actual_rotation).magnitude())))
        keys.append([current[n] for n in names])
    return _finish_path(stage,names,keys,previous,errors,binding)


def validate_opening(spec,q0,q1):
    if spec['number']!=501 or spec['kind']!='door' or not np.isfinite([q0,q1]).all():
        raise ValueError('Explicit 501 door source and finite angle required')
    if not 0<=q0<q1<=.6 or q1-q0>.400001:
        raise ValueError('Auxiliary opening must increase by at most 0.4 rad and end at or below 0.6 rad')


class CupboardEnvironment(NativeEnvironment):
    """501-only mechanics, sharing unchanged native actuation/measurement code."""
    def __init__(self,args,spec,stage):
        if spec['number']!=501:raise ValueError('Explicit 501 native environment required')
        self.full_body_file=gzip.open(args.out/'native_bodies_480hz.jsonl.gz','wt',compresslevel=3)
        self.full_body_samples=0
        super().__init__(args,spec,stage)

    def advance_native(self,target,velocity):
        super().advance_native(target,velocity)
        positions,quaternions=self.bodies.get_world_poses();tool_pos,tool_quat=self.tool.get_world_poses()
        positions=np.asarray(positions);quaternions=np.asarray(quaternions)
        if positions.shape!=(len(self.body_paths),3) or quaternions.shape!=(len(self.body_paths),4) or not np.isfinite(np.r_[positions.ravel(),quaternions.ravel()]).all():
            raise RuntimeError('Invalid full-rate native body observation')
        i=self.body_paths.index(PALM);palm=matrix(Rotation.from_quat(quaternions[i][[1,2,3,0]]).as_matrix(),positions[i])
        b=self.spec['native_g1'];predicted,rotation=tool_from_palm(palm,b['mount_position_palm'],b['mount_rotation_palm'])
        actual_rotation=Rotation.from_quat(tool_quat[0][[1,2,3,0]]).as_matrix()
        self.full_body_file.write(json.dumps(dict(kind='body_step',step=self.step,t=self.time,phase=self.phase,
            native_body_paths=self.body_paths,native_body_positions_m=positions.tolist(),native_body_quaternions_wxyz=quaternions.tolist(),
            tool_position_m=tool_pos[0].tolist(),tool_quaternion_wxyz=tool_quat[0].tolist(),
            mount_position_residual_m=float(np.linalg.norm(predicted-tool_pos[0])),
            mount_rotation_residual_rad=float(Rotation.from_matrix(rotation.T@actual_rotation).magnitude())))+'\n')
        self.full_body_samples+=1

    def follow_path(self,planned,target,seconds,phase,**metadata):
        keys,minimum,errors=planned;target=np.asarray(target,float)
        if target.shape!=(3,) or not np.isfinite(target).all() or not math.isfinite(seconds) or seconds<=0:
            raise ValueError('Invalid native cupboard tool path')
        ticks=math.ceil(max(seconds,minimum)/self.dt);duration=ticks*self.dt;self.phase=phase
        rotation=np.asarray(self.spec['native_g1']['tool_world_rotation'])
        row=dict(phase=phase,start_s=self.time,requested_duration_s=seconds,executed_duration_s=duration,
            target_tool_position_m=target.tolist(),target_tool_rotation=rotation.tolist(),joint_names=self.names,
            joint_target_keyframes_rad=keys.tolist(),ik_errors=errors,idle_arm_policy='parked_joint_targets_held',
            max_commanded_joint_rate_rad_s=.45,velocity_feedforward=True,**metadata)
        row['inactive_joint_policy']='Retain previous legal motor targets; measured observations remain unchanged'
        self.paths.append(row)
        for i in range(ticks):
            q,qd=sample_joint_path(keys,(i+1)*self.dt,duration);self.advance_native(q,qd)
        actual,quat=self.tool.get_world_poses()
        row['measured_endpoint']=dict(position_m=actual[0].tolist(),quaternion_wxyz=quat[0].tolist(),
            position_error_m=float(np.linalg.norm(actual[0]-target)),
            orientation_error_rad=float(Rotation.from_matrix(rotation.T@Rotation.from_quat(quat[0][[1,2,3,0]]).as_matrix()).magnitude()))
        self.command=target.copy()

    def move(self,target,seconds,phase):
        measured=np.asarray(self.robot.get_joint_positions()[0])
        planned=plan_cupboard_line(self.stage,self.names,measured,self.commanded,target,self.graph,self.spec['native_g1'])
        self.follow_path(planned,target,seconds,phase)

    def open_to(self,q1):
        q0=float(self.furniture.get_joint_positions()[0,0]);validate_opening(self.spec,q0,q1)
        start=fixture.handle_point(self.spec,q0,-1);end=fixture.handle_point(self.spec,q1,-1)
        current=self.tool.get_world_poses()[0][0]
        self.move(np.r_[current[:2],1.12],.5,'retract')
        self.move(np.r_[start[:2],1.12],.7,'align')
        self.move(start,.6,'engage')
        planned=plan_cupboard_arc(self.stage,self.spec,self.names,self.robot.get_joint_positions()[0],self.commanded,
            q0,q1,self.graph,self.spec['native_g1'])
        self.follow_path(planned,end,3.,'open_step',nominal_door_start_rad=q0,nominal_door_target_rad=q1,
            path_kind='original_handle_arc',door_control='passive_contact_only')
        self.move(np.r_[end[:2],1.12],.6,'release');self.hold(.6,'settle')
        measured=float(self.furniture.get_joint_positions()[0,0])
        return dict(status='EXECUTED',joint_position=measured,measured_change=measured-q0,
            auxiliary_target_rad=q1,original_step_change_check=bool(measured-q0>.2),sphere_handle_impulse_Ns=self.contact_impulse)

    def execute(self,action):
        # No model route or unreviewed primitive dispatch is exposed here.
        if action.get('skill')=='auxiliary_open_to':return self.open_to(float(action['target_rad']))
        if action.get('skill')=='observe':self.hold(float(action['duration_s']),'observe');return dict(status='EXECUTED')
        raise ValueError('Unqualified cupboard action')

    def observe(self):
        pos,quat=self.tool.get_world_poses()
        value=dict(time_s=self.time,clip_id=501,source_sample=self.spec['source_sample'],persona=fixture.PERSONA,
            joint_position=self.trace[-1]['joint_position'],joint_unit='rad',joint_velocity=self.trace[-1]['joint_velocity'],
            finished_task_checker=self.check()[0],tool_contact_N=self.trace[-1]['tool_contact_N'],
            remaining_sim_seconds=max(0.,100.-self.time),model_admitted=False)
        value.update(scope=SCOPE,native_joint_names=self.names,native_joint_positions_rad=self.robot.get_joint_positions()[0].tolist(),
            tool_position_m=pos[0].tolist(),tool_quaternion_wxyz=quat[0].tolist(),source_clip_id=501,
            control='Auxiliary 501 opening diagnostic only; no model admission; passive original door and handle.')
        return value


def close_with_status(app,report):
    """Preserve error status through the installed SDK's fast shutdown."""
    code=1 if report.get('error') or report.get('status')!='EXECUTED' else 0
    app.close(exit_code=code)
    return code


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clip',type=int,choices=[501],required=True)
    parser.add_argument('--mode',choices=['reference','no-action','wrong-action'],required=True)
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--control-horizon-s',type=float,default=0.)
    args=parser.parse_args()
    if not math.isfinite(args.control_horizon_s) or not 0<=args.control_horizon_s<=100:
        parser.error('Auxiliary control horizon must be in [0,100] seconds')
    args.out=args.out.resolve();args.out.mkdir(parents=True,exist_ok=False)
    spec=fixture.make_spec(args.clip)
    from isaacsim import SimulationApp
    gpu=int(os.environ.get('ISAAC_GPU_INDEX','0'))
    app=SimulationApp(dict(headless=True,multi_gpu=False,active_gpu=gpu,physics_gpu=gpu,limit_cpu_threads=8,create_new_stage=False,
        extra_args=['--/app/vulkan=true','--/renderer/multiGpu/enabled=false','--/renderer/asyncInit=false',
                    '--/physics/updateToUsd=true','--/physics/updateVelocitiesToUsd=true','--/physics/enableUSDNoticeHandler=true']))
    env=None
    report=dict(clip_id=501,source_clip_id=501,parameters={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},status='FAILED',
        scope=SCOPE,source_sample=spec['source_sample'],source_motion_status='NOT_RECONSTRUCTED',source_persona_evaluation='N/A',
        persona_evaluation_scope='task_only_no_persona_checker',persona_checker={'outcome':'N/A','reason':fixture.PERSONA['reason']},
        model_calls=0,model_admitted=False,target_joint_commands_after_reset=0,object_pose_updates_after_reset=0,
        external_object_forces=0,robot_object_constraints=0,auxiliary_nominal_door_targets_rad=[.4,.6],
        required_next_gate='Independent 501 positive/contact/tracking audit and matched no-action/wrong-action controls')
    try:
        import omni.usd
        build_native_scene(args.out/'initial.usda',spec);fixture.write_json(args.out/'scene.json',spec)
        omni.usd.get_context().open_stage(str(args.out/'initial.usda'))
        for _ in range(8):app.update()
        stage=omni.usd.get_context().get_stage()
        # Retain partial diagnostics if reset/initial settling raises.
        env=CupboardEnvironment.__new__(CupboardEnvironment);env.__init__(args,spec,stage)
        if args.mode=='reference':
            for q1 in (.4,.6):
                action=dict(skill='auxiliary_open_to',target_rad=q1)
                start=env.time;result=env.execute(action);env.events.append(dict(start_s=start,end_s=env.time,action=action,result=result))
                print('CUPBOARD_G1_ACTION',json.dumps(result),flush=True)
        elif args.mode=='wrong-action':
            env.move([.60,-.05,1.15],3.,'wrong_action_air');env.move([.65,-.05,1.15],3.,'wrong_action_air')
        env.hold(max(1.,args.control_horizon_s-env.time),'completion_window');report['status']='EXECUTED'
    except Exception as exc:
        report.update(error=repr(exc),traceback=traceback.format_exc());print(report['traceback'],flush=True)
    finally:
        if env is not None:
            for name in ('steps_file','full_body_file'):
                if hasattr(env,name):getattr(env,name).close()
            if getattr(env,'trace',None) and hasattr(env,'initial'):
                result,bound,data=env.check()
                report.update(task_checker=result,final_joint_position=env.trace[-1]['joint_position'],final_sim_seconds=env.time,
                    peak_tool_contact_N=env.peak_contact,contact_impulse_Ns=env.contact_impulse,
                    max_joint_speed=max(abs(x['joint_velocity']) for x in env.trace),native_live_settings=env.live_settings,
                    physics_validation='PASS' if max(abs(x['joint_velocity']) for x in env.trace)<10 else 'FAIL_RUNAWAY_DYNAMICS',
                    mechanical_quality='NOT_YET_AUDITED',raw_contact_pairs=list(env.contact_pairs.values()),
                    native_joint_count=len(env.names),native_body_paths=env.body_paths,contact_report_error=env.contact_error,mount_break=env.mount_break,
                    full_rate_body_samples=env.full_body_samples,full_rate_body_trace='native_bodies_480hz.jsonl.gz')
                for name,value in [('trace.json',env.trace),('measurements.json',env.frames),('checker_config.json',bound),('checker_input.json',data),
                                   ('execution_events.json',env.events),('native_paths.json',env.paths)]:fixture.write_json(args.out/name,value)
            elif hasattr(env,'trace'):
                report['partial_diagnostics_only']=True
                for name,value in [('trace.json',env.trace),('measurements.json',env.frames),('execution_events.json',env.events),('native_paths.json',env.paths)]:
                    fixture.write_json(args.out/name,value)
                report.update(final_sim_seconds=env.time,raw_contact_pairs=list(env.contact_pairs.values()),
                    mount_break=env.mount_break,contact_report_error=env.contact_error,full_rate_body_samples=env.full_body_samples)
        report['implementation_sha256']={name:hashlib.sha256((ROOT/'scripts'/name).read_bytes()).hexdigest() for name in
            ('components_articulated.py','components_articulated_g1.py','components_cupboard_g1.py','components_g1_mounted_tool.py','interaction_geometry.py')}
        fixture.write_json(args.out/'verification.json',report)
        print('CUPBOARD_G1_RESULT',json.dumps({k:v for k,v in report.items() if k not in ('native_live_settings','raw_contact_pairs')}),flush=True)
        close_with_status(app,report)
    return 1 if report.get('error') else 0


if __name__=='__main__':raise SystemExit(main())
