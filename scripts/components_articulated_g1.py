"""Explicit505-only native G1 mounted contact probe, pending physical controls.

The fixture baseline and original source checker are preserved. Only native
joint drive targets move the probe after reset; furniture remains passive.
"""
from __future__ import annotations

import argparse
import copy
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
from components_g1_mounted_tool import PALM, plan_joint_path, sample_joint_path

ROOT = Path(__file__).resolve().parents[1]
SCOPE = 'AUTHORED_FIXED_BASE_G1_RIGID_PALM_CONTACT_PROBE'

def matrix(rotation, position):
    m = np.eye(4); m[:3,:3] = rotation; m[:3,3] = position
    return m

def build_native_scene(path, spec):
    """Explicit505 geometry; retain all furniture and original checker properties."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
    from interaction_geometry import joint_graph, forward_kinematics, palm_ik, author_pose
    robot_x, robot_y, mount_length, park_idle = .85, .12, .30, True
    if spec["number"] != 505:
        raise ValueError("Native articulated adapter is scoped to505 only")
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


def plan_native_line(stage, names, measured, previous_target, target, graph, binding):
    """Complete43DOF path, including a stationary idle palm and target continuity."""
    from interaction_geometry import palm_ik
    keys, _, errors = plan_joint_path(stage, names, measured, target, 0.,
        binding['mount_position_palm'], binding['mount_rotation_palm'], graph)
    if max(e['tool_position_m'] for e in errors) > .0002 or max(e['tool_rotation_rad'] for e in errors) > .002:
        raise RuntimeError('Native tool IK exceeds reviewed residual bounds')
    idle = binding['idle_arm_pose_compensation']; idle_errors = []
    for key in keys:
        fitted, error = palm_ik(stage, dict(zip(names, key)), 'right',
            np.asarray(idle['position']), np.asarray(idle['rotation']), graph, movable_waist=False)
        if error['position_m'] > .001 or error['rotation_rad'] > .01:
            raise RuntimeError('Native idle-palm compensation failed: '+str(error))
        key[:] = [fitted[n] for n in names]; idle_errors.append(error)
    previous = np.asarray(previous_target, float)
    if previous.shape != (43,) or not np.isfinite(previous).all():
        raise ValueError('Invalid previous native target')
    # The prior command and measured state can differ. Include the transition
    # rather than jumping the commanded target at a new path boundary.
    keys = np.vstack([previous, keys])
    minimum = 1.5*float(np.abs(np.diff(keys, axis=0)).max())*(len(keys)-1)/.45
    return keys, minimum, errors, idle_errors


def contact_category(pair):
    pair = set(pair)
    if pair == {'/World/NativeContactTool/tip', '/World/Furniture/leaf/handle'}:
        return 'sphere_handle'
    if '/World/Floor' in pair and any('/ankle_roll_link/' in p or '_ankle_roll_link/' in p for p in pair):
        return 'native_foot_support'
    return 'unintended'


def drawer_motion_targets(spec, q0, direction, current_tool, speed):
    """Original passive-drawer contact geometry, expressed as world tool goals."""
    if spec['number']!=505 or direction not in (-1,1) or not np.isfinite([q0,speed]).all() or not .1<=speed<=1.:
        raise ValueError('Invalid native drawer request')
    current=np.asarray(current_tool,float)
    if current.shape!=(3,) or not np.isfinite(current).all():raise ValueError('Invalid actual tool pose')
    q1=float(np.clip(q0+direction*.12,0.,.34))
    if abs(q1-q0)<.005:return q1,[]
    start=fixture.handle_point(spec,q0,-direction);end=fixture.handle_point(spec,q1,-direction)
    clearance=max(spec['pivot'][2]+spec['leaf_height']/2+.12,1.15)
    return q1,[('retract',np.r_[current[:2],clearance],.5/speed),('align',np.r_[start[:2],clearance],.7/speed),
        ('engage',start,.6/speed),('open_step' if direction>0 else 'close_step',end,3./speed),
        ('release',np.r_[end[:2],clearance],.6/speed)]


class NativeEnvironment(fixture.Environment):
    """Same source checker/action semantics; real native robot drives and reads."""
    def __init__(self, args, spec, stage):
        import omni.physx
        from omni.physx.bindings._physx import SimulationEvent
        from pxr import PhysicsSchemaTools, Usd, UsdPhysics
        from isaacsim.core.api import World
        from isaacsim.core.prims import Articulation, RigidPrim
        from interaction_geometry import joint_graph
        self.args, self.spec, self.stage = args, spec, stage
        self.dt, self.time, self.step, self.phase = 1/480, 0., 0, 'initial_settle'
        self.trace, self.frames, self.events, self.paths = [], [], [], []
        self.contact_pairs, self.contact_error, self.mount_break = {}, None, None
        self.contact_impulse = self.peak_contact = self.current_contact_N = 0.
        self.world = World(physics_dt=self.dt, rendering_dt=self.dt, physics_prim_path='/World/Physics', device='cpu')
        self.robot = self.world.scene.add(Articulation('/World/Robot', name='native_g1'))
        self.furniture = self.world.scene.add(Articulation('/World/Furniture', name='furniture'))
        self.tool = self.world.scene.add(RigidPrim('/World/NativeContactTool', name='probe', reset_xform_properties=False))
        self.leaf = self.world.scene.add(RigidPrim('/World/Furniture/leaf', name='leaf', reset_xform_properties=False))
        self.body_paths = [str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        self.bodies = self.world.scene.add(RigidPrim(self.body_paths, name='native_readbacks', reset_xform_properties=False))
        self.sim = omni.physx.get_physx_simulation_interface()
        def on_contacts(headers, data):
            try:
                for header in headers:
                    pair = tuple(sorted(str(PhysicsSchemaTools.intToSdfPath(x)) for x in (header.collider0, header.collider1)))
                    if not any(x.startswith(('/World/Robot/', '/World/NativeContactTool/')) for x in pair): continue
                    contacts = data[header.contact_data_offset:header.contact_data_offset+header.num_contact_data]
                    if not len(contacts): continue
                    impulse = sum(float(np.linalg.norm(x.impulse)) for x in contacts)
                    if not math.isfinite(impulse): raise RuntimeError('Nonfinite contact impulse')
                    category = contact_category(pair)
                    row = self.contact_pairs.setdefault('|'.join(pair), dict(colliders=list(pair), category=category,
                        samples=0, peak_force_N=0., impulse_sum_Ns=0., first_time_s=self.time, last_time_s=self.time))
                    row['samples'] += 1; row['last_time_s'] = self.time
                    row['peak_force_N'] = max(row['peak_force_N'], impulse/self.dt); row['impulse_sum_Ns'] += impulse
                    if category == 'sphere_handle':
                        self.contact_impulse += impulse; self.peak_contact = max(self.peak_contact, impulse/self.dt)
                        self.current_contact_N += impulse/self.dt
                    self.steps_file.write(json.dumps(dict(kind='contact', t=self.time, phase=self.phase,
                        category=category, colliders=list(pair), impulse_Ns=impulse))+'\n')
            except Exception as exc: self.contact_error = repr(exc)
        def on_event(event):
            if event.type == int(SimulationEvent.JOINT_BREAK):
                path = str(PhysicsSchemaTools.decodeSdfPath(*event.payload['jointPath']))
                if path == '/World/NativeContactToolMount': self.mount_break = dict(t=self.time, path=path)
        self.events_subscription = omni.physx.get_physx_interface().get_simulation_event_stream_v2().create_subscription_to_pop(on_event)
        self.steps_file = gzip.open(args.out/'native_steps.jsonl.gz', 'wt', compresslevel=3)
        self.world.reset()
        self.names = list(self.robot.dof_names)
        if len(self.names) != 43 or set(self.names) != set(spec['native_g1']['initial_joint_positions_rad']):
            raise RuntimeError('Native G1 must expose the exact43 joints')
        if list(self.furniture.dof_names) != ['target_joint']: raise RuntimeError('Furniture DOF mismatch')
        self.contacts_subscription = self.sim.subscribe_contact_report_events(on_contacts)
        self.graph = joint_graph(stage)
        self.commanded = np.array([spec['native_g1']['initial_joint_positions_rad'][n] for n in self.names], np.float32)
        self.robot.set_joint_positions(self.commanded[None]); self.robot.set_joint_velocities(np.zeros((1,43),np.float32))
        self.furniture.set_joint_positions(np.array([[spec['initial_q']]],np.float32))
        self.furniture.set_joint_velocities(np.zeros((1,1),np.float32))
        self.robot.set_joint_position_targets(self.commanded[None]); self.robot.set_joint_velocity_targets(np.zeros((1,43),np.float32))
        gains = self.robot.get_gains()
        self.live_settings = dict(joint_names=self.names, stiffness=np.asarray(gains[0]).tolist(), damping=np.asarray(gains[1]).tolist(),
            max_efforts=np.asarray(self.robot.get_max_efforts()).tolist(), gain_units='SDK live angular stiffness/damping in radians')
        self.command = np.array(spec['native_g1']['initial_tool_position_m'])
        self.hold(1., 'initial_settle'); self.initial = copy.deepcopy(self.frames[-1])
        if abs(self.initial['measurements']['joint_position']['value']-spec['initial_q']) > .01:
            raise RuntimeError('Furniture moved during initial settling')

    def advance_native(self, target, velocity):
        if self.time+self.dt>100.+1e-8:raise RuntimeError('Original100second episode budget reached')
        target, velocity = np.asarray(target,np.float32), np.asarray(velocity,np.float32)
        if target.shape != (43,) or velocity.shape != (43,) or not np.isfinite(np.r_[target,velocity]).all():
            raise ValueError('Invalid native43DOF command')
        if np.max(abs(velocity))>.450001 or np.max(abs(target-self.commanded))>.45*self.dt+2e-7:
            raise RuntimeError('Native commanded rate exceeded0.45rad/s')
        self.robot.set_joint_position_targets(target[None]); self.robot.set_joint_velocity_targets(velocity[None])
        accepted = self.robot.get_applied_actions()
        if accepted is None or not np.array_equal(np.asarray(accepted.joint_positions),target[None]) or not np.array_equal(np.asarray(accepted.joint_velocities),velocity[None]):
            raise RuntimeError('Native target readback mismatch')
        self.commanded=target.copy(); self.current_contact_N=0.;self.sim.simulate(self.dt,self.time); self.sim.fetch_results()
        self.time+=self.dt;self.step+=1
        if self.contact_error or self.mount_break: raise RuntimeError(str(self.contact_error or self.mount_break))
        q=np.asarray(self.robot.get_joint_positions()[0]);qd=np.asarray(self.robot.get_joint_velocities()[0])
        pos,quat=self.tool.get_world_poses();joint=float(self.furniture.get_joint_positions()[0,0]);speed=float(self.furniture.get_joint_velocities()[0,0])
        if not np.isfinite(np.r_[q,qd,pos.ravel(),quat.ravel(),joint,speed]).all(): raise RuntimeError('Nonfinite native state')
        self.steps_file.write(json.dumps(dict(kind='step',t=self.time,step=self.step,phase=self.phase,
            joint_positions_rad=q.tolist(),joint_velocities_rad_s=qd.tolist(),commanded_joint_positions_rad=target.tolist(),
            commanded_joint_velocities_rad_s=velocity.tolist(),tool_position_m=pos[0].tolist(),tool_quaternion_wxyz=quat[0].tolist(),
            furniture_position=joint,furniture_velocity=speed,sphere_handle_contact_N=self.current_contact_N,target_readback_verified=True))+'\n')
        if self.step%8==0:
            from interaction_scoring import signal
            leaf_pos,leaf_quat=self.leaf.get_world_poses();body_pos,body_quat=self.bodies.get_world_poses()
            self.frames.append(dict(t=self.time,measurements={'joint_position':signal(joint,self.spec['unit'])}))
            self.trace.append(dict(t=self.time,phase=self.phase,robot_q=q.tolist(),robot_qd=qd.tolist(),joint_position=joint,joint_velocity=speed,
                leaf_position=leaf_pos[0].tolist(),leaf_quaternion_wxyz=leaf_quat[0].tolist(),
                native_body_paths=self.body_paths,native_body_positions_m=body_pos.tolist(),native_body_quaternions_wxyz=body_quat.tolist(),
                native_tool_position_m=pos[0].tolist(),native_tool_quaternion_wxyz=quat[0].tolist(),tool_contact_N=self.current_contact_N))

    def hold(self, seconds, phase):
        self.phase=phase
        for _ in range(max(1,math.ceil(seconds/self.dt))): self.advance_native(self.commanded,np.zeros(43))

    def move(self, target, seconds, phase):
        target=np.asarray(target,float)
        if target.shape!=(3,) or not np.isfinite(target).all() or not math.isfinite(seconds) or seconds<=0:
            raise ValueError('Invalid native tool path')
        measured=np.asarray(self.robot.get_joint_positions()[0])
        keys,minimum,errors,idle_errors=plan_native_line(self.stage,self.names,measured,self.commanded,target,self.graph,self.spec['native_g1'])
        ticks=math.ceil(max(seconds,minimum)/self.dt);duration=ticks*self.dt;self.phase=phase
        row=dict(phase=phase,start_s=self.time,requested_duration_s=seconds,executed_duration_s=duration,
            target_tool_position_m=target.tolist(),target_tool_rotation=np.eye(3).tolist(),joint_names=self.names,
            joint_target_keyframes_rad=keys.tolist(),ik_errors=errors,idle_ik_errors=idle_errors,
            max_commanded_joint_rate_rad_s=.45,velocity_feedforward=True)
        self.paths.append(row)
        for i in range(ticks):
            q,qd=sample_joint_path(keys,(i+1)*self.dt,duration);self.advance_native(q,qd)
        actual,quat=self.tool.get_world_poses()
        row['measured_endpoint']=dict(position_m=actual[0].tolist(),quaternion_wxyz=quat[0].tolist(),
            position_error_m=float(np.linalg.norm(actual[0]-target)),
            orientation_error_rad=float(Rotation.from_quat(quat[0][[1,2,3,0]]).magnitude()))
        self.command=target.copy()

    def execute(self, action):
        skill=action['skill']
        if skill=='done':return dict(status='success',finished=True,task_checker=self.check()[0])
        if skill=='observe':self.hold(float(action['duration_s']),'observe');return dict(status='success')
        if skill not in ('open_step','close_step') or action.get('object')!='furniture' or action.get('target')!='handle':
            return dict(status='failed',reason='Unsupported action/target')
        direction=1 if skill=='open_step' else -1;speed=float(action['speed_scale'])
        q0=float(self.furniture.get_joint_positions()[0,0])
        current=self.tool.get_world_poses()[0][0]
        q1,targets=drawer_motion_targets(self.spec,q0,direction,current,speed)
        if not targets:return dict(status='failed',reason='Mechanical travel limit reached')
        for label,target,seconds in targets:self.move(target,seconds,label)
        self.hold(.6,'settle')
        measured=float(self.furniture.get_joint_positions()[0,0]);change=direction*(measured-q0)
        return dict(status='success' if change>.06 else 'failed',joint_position=measured,measured_change=change,
            sphere_handle_impulse_Ns=self.contact_impulse)

    def observe(self):
        value=super().observe();pos,quat=self.tool.get_world_poses()
        value.update(scope=SCOPE,native_joint_names=self.names,native_joint_positions_rad=self.robot.get_joint_positions()[0].tolist(),
            tool_position_m=pos[0].tolist(),tool_quaternion_wxyz=quat[0].tolist(),
            control='open_step/close_step: native G1 mounted sphere contacts the passive drawer handle for at most0.12m; observe measures settling; done ends.')
        return value


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clip',type=int,choices=[505],required=True)
    parser.add_argument('--mode',choices=['reference','no-action','wrong-action'],required=True)
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--control-horizon-s',type=float,default=0.)
    parser.add_argument('--max-decisions',type=int,default=12)
    args=parser.parse_args();args.out=args.out.resolve();args.out.mkdir(parents=True,exist_ok=False)
    if not math.isfinite(args.control_horizon_s) or not 0<=args.control_horizon_s<=100:
        parser.error('Auxiliary control horizon must be in[0,100]seconds')
    spec=fixture.make_spec(args.clip)
    from isaacsim import SimulationApp
    gpu=int(os.environ.get('ISAAC_GPU_INDEX','0'))
    app=SimulationApp(dict(headless=True,multi_gpu=False,active_gpu=gpu,physics_gpu=gpu,limit_cpu_threads=8,create_new_stage=False,
        extra_args=['--/app/vulkan=true','--/renderer/multiGpu/enabled=false','--/renderer/asyncInit=false',
                    '--/physics/updateToUsd=true','--/physics/updateVelocitiesToUsd=true','--/physics/enableUSDNoticeHandler=true']))
    env=None
    report=dict(clip_id=args.clip,parameters={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},status='FAILED',
        scope=SCOPE,source_sample=spec['source_sample'],source_motion_status='NOT_RECONSTRUCTED',source_persona_evaluation='N/A',
        persona_evaluation_scope='task_only_no_persona_checker',persona_checker={'outcome':'N/A','reason':fixture.PERSONA['reason']},
        model_calls=0,model_admitted=False,target_joint_commands_after_reset=0,object_pose_updates_after_reset=0,
        external_object_forces=0,robot_object_constraints=0)
    try:
        import omni.usd
        stage=build_native_scene(args.out/'initial.usda',spec);fixture.write_json(args.out/'scene.json',spec)
        omni.usd.get_context().open_stage(str(args.out/'initial.usda'))
        for _ in range(8):app.update()
        stage=omni.usd.get_context().get_stage();env=NativeEnvironment(args,spec,stage)
        if args.mode=='reference':
            for _ in range(2):
                action=dict(skill='open_step',object='furniture',target='handle',speed_scale=1.)
                start=env.time;result=env.execute(action);env.events.append(dict(start_s=start,end_s=env.time,action=action,result=result))
                print('ARTICULATED_G1_ACTION',json.dumps(result),flush=True)
        elif args.mode=='wrong-action':
            # Explicit auxiliary negative: active native motion above the drawer.
            env.move([.60,-.05,1.15],3.,'wrong_action_air');env.move([.65,-.05,1.15],3.,'wrong_action_air')
        env.hold(max(1.,args.control_horizon_s-env.time),'completion_window');report['status']='EXECUTED'
    except Exception as exc:
        report.update(error=repr(exc),traceback=traceback.format_exc());print(report['traceback'],flush=True)
    finally:
        if env is not None:
            env.steps_file.close()
            if env.trace:
                result,bound,data=env.check()
                report.update(task_checker=result,final_joint_position=env.trace[-1]['joint_position'],final_sim_seconds=env.time,
                    peak_tool_contact_N=env.peak_contact,contact_impulse_Ns=env.contact_impulse,
                    max_joint_speed=max(abs(x['joint_velocity']) for x in env.trace),native_live_settings=env.live_settings,
                    physics_validation='PASS' if max(abs(x['joint_velocity']) for x in env.trace)<10 else 'FAIL_RUNAWAY_DYNAMICS',
                    mechanical_quality='NOT_YET_AUDITED',raw_contact_pairs=list(env.contact_pairs.values()),
                    native_joint_count=len(env.names),native_body_paths=env.body_paths,contact_report_error=env.contact_error,mount_break=env.mount_break)
                for name,value in [('trace.json',env.trace),('measurements.json',env.frames),('checker_config.json',bound),('checker_input.json',data),
                                   ('execution_events.json',env.events),('native_paths.json',env.paths)]:fixture.write_json(args.out/name,value)
        report['implementation_sha256']={name:hashlib.sha256((ROOT/'scripts'/name).read_bytes()).hexdigest() for name in
            ('components_articulated.py','components_articulated_g1.py','components_g1_mounted_tool.py')}
        fixture.write_json(args.out/'verification.json',report)
        print('ARTICULATED_G1_RESULT',json.dumps({k:v for k,v in report.items() if k not in ('native_live_settings','raw_contact_pairs')}),flush=True)
        app.close()
    return 1 if report.get('error') else 0


if __name__=='__main__':raise SystemExit(main())
