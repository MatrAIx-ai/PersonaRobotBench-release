"""Independent512 native G1 closing contact controller; auxiliary controls only.

Original closing source, passive furniture, reset and checker remain unchanged.
Opening qualification is not used as a closing outcome or admission gate.
"""
from __future__ import annotations
import argparse,gzip,hashlib,json,math,os,traceback
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import components_articulated as fixture
from components_articulated_g1 import NativeEnvironment,matrix
import components_cupboard_g1 as opening
from components_g1_mounted_tool import PALM,palm_for_tool,tool_from_palm
ROOT=Path(__file__).resolve().parents[1]
SCOPE='AUTHORED_512_FIXED_BASE_G1_REVERSE_CONTACT_FRIDGE'
NOMINAL_TARGETS=(.70,.35,.04)
def validate_source_spec(spec):
    original=fixture.make_spec(512)
    for name in ('number','source_sample','task_group','config','kind','unit','pivot','initial_q','leaf_height','leaf_mass'):
        if spec.get(name)!=original[name]:raise ValueError('Exact512 original closing source/scene/checker required: '+name)


def build_native_scene(path, spec):
    """Explicit512 closing geometry; retain all furniture and original checker properties."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
    from interaction_geometry import joint_graph, forward_kinematics, palm_ik, author_pose
    validate_source_spec(spec)
    robot_x, robot_y, mount_length, park_idle = 1.0, .22, .30, True
    if spec["number"] != 512:
        raise ValueError("Native articulated adapter is scoped to512 only")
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
    # Robot-only authored reset on the handle's front side. The original taller
    # fridge door and1.05rad furniture reset are unchanged. This IK seed path is
    # never actuated or counted as a task action.
    home=fixture.handle_point(spec,spec['initial_q'],1);home[2]=1.12
    initial=np.array([q[name]for name in names]);keys,_,errors=opening.plan_cupboard_line(stage,names,initial,initial,home,graph,metadata)
    q=dict(zip(names,keys[-1]));poses=forward_kinematics(*graph,q);author_pose(stage,poses)
    for prim in Usd.PrimRange(robot.GetPrim()):
        if prim.IsA(UsdPhysics.RevoluteJoint):
            degrees=math.degrees(q[prim.GetName()]);UsdPhysics.DriveAPI.Get(prim,'angular').CreateTargetPositionAttr(degrees)
            prim.GetAttribute('state:angular:physics:position').Set(degrees)
    transform=np.eye(4);transform[:3,:3]=rotation;transform[:3,3]=home
    UsdGeom.Xformable(stage.GetPrimAtPath('/World/NativeContactTool')).MakeMatrixXform().Set(Gf.Matrix4d(transform.T.tolist()))
    metadata.update(initial_joint_positions_rad=q,initial_tool_position_m=home.tolist(),
        explicit_robot_reset='Own512 front-of-open-door approach; original1.05rad furniture reset unchanged',
        reset_ik_residual=errors[-1],reset_solver_seed='Legal authored home; seed path not executed or scored')
    stage.GetRootLayer().Save()
    return stage


def validate_closing(spec,q0,q1):
    if spec.get('number')!=512 or spec.get('kind')!='door' or spec.get('task_group')!='close_fridge' or not np.isfinite([q0,q1]).all():
        raise ValueError('Explicit512 closing source and finite angle required')
    if not 0<=q1<q0<=1.06 or q0-q1>.400001:
        raise ValueError('Closing must decrease by at most0.4rad within original reset/travel envelope')


def plan_closing_arc(stage,spec,names,measured,previous,q0,q1,graph,binding):
    from interaction_geometry import palm_ik,forward_kinematics
    validate_closing(spec,q0,q1)
    rotation=np.asarray(binding['tool_world_rotation']);mount=binding['mount_position_palm'];mount_rotation=binding['mount_rotation_palm']
    seed,_=opening.planning_seed(names,measured,previous)
    current=dict(zip(names,seed));keys=[seed.copy()];errors=[]
    for angle in np.linspace(q0,q1,25)[1:]:
        target=fixture.handle_point(spec,angle,1);pos,rot=palm_for_tool(target,rotation,mount,mount_rotation)
        current,_=palm_ik(stage,current,'left',pos,rot,graph,movable_waist=True)
        actual,actual_rotation=tool_from_palm(forward_kinematics(*graph,current)[PALM],mount,mount_rotation)
        errors.append(dict(tool_position_m=float(np.linalg.norm(actual-target)),tool_rotation_rad=float(Rotation.from_matrix(rotation.T@actual_rotation).magnitude())))
        keys.append([current[n]for n in names])
    return opening._finish_path(stage,names,keys,previous,errors,binding)


class CloseFridgeEnvironment(opening.CupboardEnvironment):
    def __init__(self,args,spec,stage):
        validate_source_spec(spec)
        if spec.get('number')!=512 or spec.get('task_group')!='close_fridge' or spec.get('initial_q')!=1.05:
            raise ValueError('Exact512 original closing reset required')
        self.full_body_file=gzip.open(args.out/'native_bodies_480hz.jsonl.gz','wt',compresslevel=3);self.full_body_samples=0
        NativeEnvironment.__init__(self,args,spec,stage)

    def open_to(self,*args):
        raise ValueError('Opening is outside the independent closing interface')

    def close_to(self,q1):
        q0=float(self.furniture.get_joint_positions()[0,0]);validate_closing(self.spec,q0,q1)
        start=fixture.handle_point(self.spec,q0,1);end=fixture.handle_point(self.spec,q1,1)
        current=self.tool.get_world_poses()[0][0]
        self.move(np.r_[current[:2],1.12],.5,'retract')
        self.move(np.r_[start[:2],1.12],.7,'align')
        self.move(start,.6,'engage')
        planned=plan_closing_arc(self.stage,self.spec,self.names,self.robot.get_joint_positions()[0],self.commanded,q0,q1,self.graph,self.spec['native_g1'])
        self.follow_path(planned,end,3.,'close_step',nominal_door_start_rad=q0,nominal_door_target_rad=q1,path_kind='original_reverse_handle_arc',door_control='passive_contact_only',contact_side=1)
        self.move(np.r_[end[:2],1.12],.6,'release');self.hold(.6,'settle')
        measured=float(self.furniture.get_joint_positions()[0,0])
        return dict(status='EXECUTED',joint_position=measured,measured_change=q0-measured,auxiliary_target_rad=q1,
            original_step_change_check=bool(q0-measured>.2),sphere_handle_impulse_Ns=self.contact_impulse)

    def execute(self,action):
        if action.get('skill')=='auxiliary_close_to':return self.close_to(float(action['target_rad']))
        if action.get('skill')=='observe':self.hold(float(action['duration_s']),'observe');return dict(status='EXECUTED')
        raise ValueError('Unqualified closing action')

    def observe(self):
        pos,quat=self.tool.get_world_poses()
        return dict(time_s=self.time,clip_id=512,source_clip_id=512,source_sample=self.spec['source_sample'],persona=fixture.PERSONA,
            joint_position=self.trace[-1]['joint_position'],joint_unit='rad',joint_velocity=self.trace[-1]['joint_velocity'],
            finished_task_checker=self.check()[0],tool_contact_N=self.trace[-1]['tool_contact_N'],remaining_sim_seconds=max(0.,100.-self.time),
            model_admitted=False,scope=SCOPE,native_joint_names=self.names,native_joint_positions_rad=self.robot.get_joint_positions()[0].tolist(),
            tool_position_m=pos[0].tolist(),tool_quaternion_wxyz=quat[0].tolist(),control='Independent512 auxiliary closing only; passive original door/handle; no model admission')


def finalize_auxiliary(args,env,report,app):
    """Retain primary/secondary errors and always attempt native app cleanup."""
    errors=report.setdefault('finalization_errors',[])
    def failed(label,error):
        errors.append(dict(stage=label,error=repr(error)))
        if not report.get('error'):report['error']='FinalizationError['+label+']: '+repr(error)
        report['status']='FAILED'
    def attempt(label,function):
        try:return function()
        except BaseException as error:failed(label,error);return None
    def write(name,value):return attempt('write:'+name,lambda:fixture.write_json(args.out/name,value))
    def measurements():
        result,bound,data=env.check()
        report.update(task_checker=result,final_joint_position=env.trace[-1]['joint_position'],final_sim_seconds=env.time,
            peak_tool_contact_N=env.peak_contact,contact_impulse_Ns=env.contact_impulse,
            max_joint_speed=max(abs(x['joint_velocity'])for x in env.trace),native_live_settings=env.live_settings,
            physics_validation='PASS'if max(abs(x['joint_velocity'])for x in env.trace)<10 else'FAIL_RUNAWAY_DYNAMICS',
            mechanical_quality='NOT_YET_AUDITED',raw_contact_pairs=list(env.contact_pairs.values()),
            native_joint_count=len(env.names),native_body_paths=env.body_paths,contact_report_error=env.contact_error,
            mount_break=env.mount_break,full_rate_body_samples=env.full_body_samples,full_rate_body_trace='native_bodies_480hz.jsonl.gz')
        return bound,data
    try:
        if env is not None:
            for name in ('steps_file','full_body_file'):
                stream=getattr(env,name,None)
                if stream is not None:attempt('close:'+name,stream.close)
            checked=None
            if getattr(env,'trace',None)and hasattr(env,'initial'):checked=attempt('check_and_native_summary',measurements)
            else:report['partial_diagnostics_only']=True
            for name,attribute in (('trace.json','trace'),('measurements.json','frames'),('execution_events.json','events'),('native_paths.json','paths')):
                if hasattr(env,attribute):write(name,getattr(env,attribute))
            if checked is not None:
                write('checker_config.json',checked[0]);write('checker_input.json',checked[1])
            def partial():
                report.update(final_sim_seconds=env.time,raw_contact_pairs=list(env.contact_pairs.values()),mount_break=env.mount_break,
                    contact_report_error=env.contact_error,full_rate_body_samples=env.full_body_samples)
            attempt('partial_native_summary',partial)
        def implementation():
            report['implementation_sha256']={name:hashlib.sha256((ROOT/'scripts'/name).read_bytes()).hexdigest()for name in
                ('components_articulated.py','components_articulated_g1.py','components_cupboard_g1.py','components_fridge_close_g1.py','components_g1_mounted_tool.py','interaction_geometry.py')}
        attempt('implementation_hashes',implementation)
    except BaseException as error:failed('unexpected_finalization',error)
    finally:
        try:
            write('verification.json',report)
            attempt('print_final_report',lambda:print('FRIDGE_CLOSE_G1_RESULT',json.dumps({k:v for k,v in report.items()if k not in ('native_live_settings','raw_contact_pairs')}),flush=True))
        finally:
            code=1 if report.get('error')or report.get('status')!='EXECUTED'else 0
            try:app.close(exit_code=code)
            except BaseException as error:
                failed('app.close',error)
                write('verification.json',report)
                code=1
    return code


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clip',type=int,choices=[512],required=True)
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
    report=dict(clip_id=512,source_clip_id=512,parameters={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},status='FAILED',
        scope=SCOPE,source_sample=spec['source_sample'],source_motion_status='NOT_RECONSTRUCTED',source_persona_evaluation='N/A',
        persona_evaluation_scope='task_only_no_persona_checker',persona_checker={'outcome':'N/A','reason':fixture.PERSONA['reason']},
        model_calls=0,model_admitted=False,target_joint_commands_after_reset=0,object_pose_updates_after_reset=0,
        external_object_forces=0,robot_object_constraints=0,auxiliary_nominal_door_targets_rad=list(NOMINAL_TARGETS),
        required_next_gate='Independent512 positive/contact/tracking audit and matched no-action/wrong-action controls')
    try:
        import omni.usd
        build_native_scene(args.out/'initial.usda',spec);fixture.write_json(args.out/'scene.json',spec)
        omni.usd.get_context().open_stage(str(args.out/'initial.usda'))
        for _ in range(8):app.update()
        stage=omni.usd.get_context().get_stage()
        # Retain partial diagnostics if reset/initial settling raises.
        env=CloseFridgeEnvironment.__new__(CloseFridgeEnvironment);env.__init__(args,spec,stage)
        if args.mode=='reference':
            for q1 in NOMINAL_TARGETS:
                action=dict(skill='auxiliary_close_to',target_rad=q1)
                start=env.time;result=env.execute(action);env.events.append(dict(start_s=start,end_s=env.time,action=action,result=result))
                print('FRIDGE_CLOSE_G1_ACTION',json.dumps(result),flush=True)
        elif args.mode=='wrong-action':
            start=np.asarray(spec['native_g1']['initial_tool_position_m']);turn=Rotation.from_euler('z',spec['initial_q']).as_matrix()
            env.move(start+turn@np.array([0.,.04,0.]),3.,'wrong_action_air');env.move(start,3.,'wrong_action_air')
        env.hold(max(1.,args.control_horizon_s-env.time),'completion_window');report['status']='EXECUTED'
    except BaseException as exc:
        report.update(error=repr(exc),traceback=traceback.format_exc());print(report['traceback'],flush=True)
    finally:
        code=finalize_auxiliary(args,env,report,app)
    return code


if __name__=='__main__':raise SystemExit(main())
