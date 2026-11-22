"""Bounded, measured Astra signing diagnostic; scoped manual-form evaluation is external and never owner-waived.

Uses the released robot ASSETS, never a query motion or a reference replay as
policy input or motor output. This is a fixed-base, authored G1/Sharpa assembly.
"""
import argparse
from b13_signing_ids import B13_IDS
from b12_signing_ids import B12_IDS
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import traceback

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def response_schema(names):
    def obj(p):
        return dict(type='object', properties=p, required=list(p), additionalProperties=False)
    return obj(dict(
        request_id=dict(type='string'), model=dict(type='string', enum=['gpt-6-astra']),
        reasoning_effort=dict(type='string', enum=['medium']), rationale=dict(type='string'),
        steps=dict(type='array', minItems=1, maxItems=8, items=obj(dict(
            action=obj(dict(skill=dict(type='string', enum=['move_joints', 'move_hand_pose', 'probe_hand_pose', 'hold', 'done']),
                            joint_targets=dict(type='array', maxItems=len(names), items=obj(dict(
                                joint=dict(type='string', enum=names), position_rad=dict(type='number')))),
                            duration_s=dict(type='number', minimum=.2, maximum=3.),
                            hand_goals=dict(type='array', maxItems=2, items=obj(dict(side=dict(type='string', enum=['left','right']),
                                palm_position_widths=dict(type='array',items=dict(type='number'),minItems=3,maxItems=3),
                                palm_normal_body=dict(type='array',items=dict(type='number'),minItems=3,maxItems=3),
                                palm_distal_body=dict(type='array',items=dict(type='number'),minItems=3,maxItems=3)))))),
            when=obj(dict(last_status=dict(type='string', enum=['any']),
                          object_held=dict(type='null'), object_not_held=dict(type='null'))),
            on_failure=dict(type='string', enum=['replan']))))))


def target_vector(action, names, limits, current):
    target = np.asarray(current, dtype=float).copy()
    seen = set()
    if action['skill'] != 'move_joints' and action['joint_targets']:
        raise ValueError('hold/done must not contain joint targets')
    for item in action['joint_targets']:
        name, value = item['joint'], float(item['position_rad'])
        if name in seen or name not in limits or name not in names:
            raise ValueError('Duplicate or uncontrolled joint')
        if not math.isfinite(value) or not limits[name][0] <= value <= limits[name][1]:
            raise ValueError('Nonfinite or out-of-limit target; no silent clipping')
        seen.add(name)
        target[names.index(name)] = value
    if action['skill'] == 'move_joints' and not seen:
        raise ValueError('move_joints requires at least one target')
    return target


def build_scene(destination, assets):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics
    stage = Usd.Stage.CreateNew(str(destination))
    UsdGeom.SetStageUpAxis(stage, 'Z'); UsdGeom.SetStageMetersPerUnit(stage, 1.)
    world = UsdGeom.Xform.Define(stage, '/World'); stage.SetDefaultPrim(world.GetPrim())
    scene = UsdPhysics.Scene.Define(stage, '/World/Physics')
    scene.CreateGravityMagnitudeAttr(0.)  # Declared microgravity/fixed-base diagnostic, not balance.
    scene.GetPrim().CreateAttribute('physxScene:timeStepsPerSecond', Sdf.ValueTypeNames.Int).Set(240)
    robot = UsdGeom.Xform.Define(stage, '/World/Robot')
    body = UsdGeom.Xform.Define(stage, '/World/Robot/Body')
    body.GetPrim().GetReferences().AddReference(str(assets/'00_g1_29dof_rev_1_0.usda'))
    body.AddTranslateOp().Set(Gf.Vec3d(0, 0, 1.05))
    entries = {'left': '08_left_sharpa_wave.usda', 'right': '25_right_sharpa_wave.usda'}
    for side, name in entries.items():
        hand = UsdGeom.Xform.Define(stage, '/World/Robot/'+side.capitalize()+'Hand')
        hand.GetPrim().GetReferences().AddReference(str(assets/name))
    links = {p.GetName(): str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.ArticulationRootAPI):
            p.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            p.CreateAttribute('physxRigidBody:disableGravity', Sdf.ValueTypeNames.Bool).Set(True)
            p.CreateAttribute('physxRigidBody:solverPositionIterationCount', Sdf.ValueTypeNames.Int).Set(32)
            p.CreateAttribute('physxRigidBody:solverVelocityIterationCount', Sdf.ValueTypeNames.Int).Set(8)
    cache = UsdGeom.XformCache()
    for side in entries:
        palm = stage.GetPrimAtPath(links[side+'_hand_C_MC'])
        wrist = stage.GetPrimAtPath(links[side+'_wrist_yaw_link'])
        palm_world = cache.GetLocalToWorldTransform(palm)
        wrist_world = cache.GetLocalToWorldTransform(wrist)
        hand = UsdGeom.Xformable(stage.GetPrimAtPath('/World/Robot/'+side.capitalize()+'Hand'))
        # Independent released flange geometry, never fitted to a sign trajectory.
        from signing_mount_v19 import specification
        mount_spec=specification(side)
        w,x,y,z=mount_spec['rotation_hand_to_wrist_wxyz']
        mount_rotation=Gf.Quatf(w,Gf.Vec3f(x,y,z))
        mount_position=Gf.Vec3f(*mount_spec['translation_in_wrist_m'])
        mount=Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Quatd(w,Gf.Vec3d(x,y,z))))
        mount.SetTranslateOnly(Gf.Vec3d(*mount_spec['translation_in_wrist_m']))
        hand.MakeMatrixXform().Set(palm_world.GetInverse()*mount*wrist_world)
        joint = UsdPhysics.FixedJoint.Define(stage, '/World/Mount_'+side)
        joint.CreateBody0Rel().SetTargets([wrist.GetPath()]); joint.CreateBody1Rel().SetTargets([palm.GetPath()])
        joint.CreateLocalPos0Attr(mount_position);joint.CreateLocalRot0Attr(mount_rotation)
    pelvis = stage.GetPrimAtPath(links['pelvis'])
    anchor = UsdPhysics.FixedJoint.Define(stage, '/World/PelvisAnchor')
    anchor.CreateBody1Rel().SetTargets([pelvis.GetPath()])
    cache = UsdGeom.XformCache(); pose = cache.GetLocalToWorldTransform(pelvis)
    anchor.CreateLocalPos0Attr(pose.ExtractTranslation()); anchor.CreateLocalRot0Attr(Gf.Quatf(pose.ExtractRotationQuat()))
    UsdPhysics.ArticulationRootAPI.Apply(robot.GetPrim())
    robot.GetPrim().AddAppliedSchema('PhysxArticulationAPI')
    robot.GetPrim().CreateAttribute('physxArticulation:enabledSelfCollisions', Sdf.ValueTypeNames.Bool).Set(False)
    limits = {}; axes = {}; joint_frames = {}
    for p in stage.Traverse():
        if p.IsA(UsdPhysics.RevoluteJoint):
            j = UsdPhysics.RevoluteJoint(p); name = p.GetName()
            lo, hi = float(j.GetLowerLimitAttr().Get()), float(j.GetUpperLimitAttr().Get())
            limits[name] = [math.radians(lo), math.radians(hi)]
            axes[name] = str(j.GetAxisAttr().Get())
            if True:
                rot=j.GetLocalRot0Attr().Get();pos=j.GetLocalPos0Attr().Get()
                joint_frames[name]=dict(parent=Path(str(j.GetBody0Rel().GetTargets()[0])).name,local_position_m=list(pos),local_rotation_wxyz=[rot.GetReal(),*rot.GetImaginary()],axis=axes[name])
            hand = any(x in name for x in ['thumb_', 'index_', 'middle_', 'ring_', 'pinky_'])
            drive = UsdPhysics.DriveAPI.Apply(p, 'angular')
            drive.CreateTypeAttr('force'); drive.CreateStiffnessAttr(12. if hand else 500.)
            drive.CreateDampingAttr(1. if hand else 50.); drive.CreateMaxForceAttr(2. if hand else 100.)
            drive.CreateTargetPositionAttr(math.degrees(np.clip(0., *limits[name])))
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render']).ComputeWorldBound(robot.GetPrim()).ComputeAlignedRange()
    lower, upper = np.array(bounds.GetMin()), np.array(bounds.GetMax())
    center = (lower+upper)/2
    distance = max(3., float(np.linalg.norm(upper-lower))*1.7)
    eye = center+distance*np.array([1., -.5, .15])/np.linalg.norm([1., -.5, .15])
    backdrop = UsdGeom.Cube.Define(stage, '/World/VisualBackdrop'); backdrop.CreateSizeAttr(1.)
    backdrop.AddTranslateOp().Set(Gf.Vec3d(float(lower[0]-2.), 0, float(center[2])))
    backdrop.AddScaleOp().Set(Gf.Vec3f(.05, 12., 10.))
    backdrop.CreateDisplayColorAttr([Gf.Vec3f(.12, .15, .18)])
    light = UsdLux.DomeLight.Define(stage, '/World/Light'); light.CreateIntensityAttr(500.)
    camera = UsdGeom.Camera.Define(stage, '/World/Camera')
    camera.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*center), Gf.Vec3d(0, 0, 1)).GetInverse())
    camera.CreateFocalLengthAttr(24.); camera.CreateClippingRangeAttr((.01, 100.))
    stage.GetRootLayer().Save()
    return dict(links=links, limits=limits, axes=axes, thumb_joint_frames=joint_frames, joint_frames=joint_frames, gravity_m_s2=0., self_collision=False,
                base='pelvis fixed to world', hand_mount={side:__import__('signing_mount_v19').specification(side) for side in entries},
                source_motion_used=False, camera_center_m=center.tolist(), camera_eye_m=eye.tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clip', type=int, choices=B13_IDS + B12_IDS, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--assets', type=Path, required=True)
    p.add_argument('--mode', choices=['control', 'no_action', 'astra'], required=True)
    p.add_argument('--planner-spool', type=Path)
    p.add_argument('--thumb-validation', type=Path)
    p.add_argument('--arm-validation', type=Path)
    p.add_argument('--public-goal', type=Path)
    p.add_argument('--sequence', type=Path)
    p.add_argument('--max-decisions', type=int, choices=[1, 2], default=2)
    a = p.parse_args()
    a.out = a.out.resolve(); a.out.mkdir(parents=True, exist_ok=False)
    if a.mode=='astra':
        if a.thumb_validation is None or a.public_goal is None:raise ValueError('physical thumb validation and public goal required')
        public_goal=json.loads(a.public_goal.read_text())
        thumb_validation=json.loads(a.thumb_validation.read_text())
        if a.arm_validation is None:raise ValueError('physical arm metrology required')
        arm_validation=json.loads(a.arm_validation.read_text())
        from signing_arm_kinematics_v6 import __file__ as arm_module
        if arm_validation['status']!='PASS' or arm_validation['module_sha256']!=hashlib.sha256(Path(arm_module).read_bytes()).hexdigest():raise ValueError('missing/stale arm calibration')
        from signing_thumb_kinematics_v4 import __file__ as thumb_module
        if thumb_validation['status']!='PASS' or thumb_validation['module_sha256']!=hashlib.sha256(Path(thumb_module).read_bytes()).hexdigest():raise ValueError('missing/stale thumb calibration')
    report = dict(clip=a.clip, mode=a.mode, status='FAIL', task_success='NOT_EVALUATED',
                  source_persona_success='N/A', owner_acceptance='FAIL', automatic_task_success='NOT_EVALUATED',
                  acceptance_note='Strict semantic policy: diagnostics alone never grant acceptance; calibrated semantic checker required.',
                  scope='AUTHORED_FIXED_BASE_G1_DUAL_SHARPA_PHYSX_JOINT_ACTION_DIAGNOSTIC',
                  original_scene_or_motion_reconstruction=False, source_motion_used=False,
                  model='gpt-6-astra' if a.mode == 'astra' else None, effort='medium' if a.mode == 'astra' else None,
                  seed='UNSEEDED', implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    import osqp
    from isaacsim import SimulationApp
    app = SimulationApp(dict(headless=True, width=960, height=720, multi_gpu=False, active_gpu=0,
                             physics_gpu=0, limit_cpu_threads=6, create_new_stage=False,
                             extra_args=['--/app/vulkan=true', '--/renderer/asyncInit=false']))
    trace = []; events = []; planner = None; encoder = None
    try:
        import omni.usd, omni.physx, omni.replicator.core as rep
        import subprocess
        from isaacsim.core.api import World
        from isaacsim.core.prims import Articulation, RigidPrim
        spec = build_scene(a.out/'initial.usda', a.assets.resolve()); write(a.out/'scene.json', spec)
        omni.usd.get_context().open_stage(str(a.out/'initial.usda'))
        for _ in range(8): app.update()
        world = World(physics_dt=1/240, rendering_dt=1/30, physics_prim_path='/World/Physics', device='cpu')
        robot = world.scene.add(Articulation('/World/Robot', name='signing_robot'))
        paths = sorted(spec['links'].values())
        bodies = world.scene.add(RigidPrim(paths, name='signing_links', reset_xform_properties=False))
        world.reset(); names = list(robot.dof_names)
        if len(names) != 73 or len(set(names)) != 73: raise RuntimeError(f'Expected 29+22+22 DOFs, got {names}')
        current = np.array([np.clip(0., *spec['limits'][n]) for n in names], dtype=np.float32)
        robot.set_joint_positions(current[None]); robot.set_joint_velocities(np.zeros((1, len(names)), np.float32))
        robot.set_joint_position_targets(current[None])
        controlled = [n for n in names if any(s in n for s in ['waist_', 'shoulder_', 'elbow_', 'wrist_', 'thumb_', 'index_', 'middle_', 'ring_', 'pinky_'])]
        limits = {n: spec['limits'][n] for n in controlled}
        sim = omni.physx.get_physx_simulation_interface(); clock = 0.; tick = 0
        product = rep.create.render_product('/World/Camera', (960, 720)); rgb = rep.AnnotatorRegistry.get_annotator('rgb'); rgb.attach([product])
        encoder = subprocess.Popen(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin', '-n', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '960x720', '-r', '30', '-i', '-', '-an', '-c:v', 'libx264', '-preset', 'fast', '-crf', '20', '-pix_fmt', 'yuv420p', str(a.out/'replay.mp4')], stdin=subprocess.PIPE)
        def advance(target, seconds, phase):
            nonlocal current, clock, tick
            from signing_actuator_v4 import bounded_steps
            start = current.copy()
            caps=np.array([1.8 if any(s in n for s in ['wrist_','thumb_','index_','middle_','ring_','pinky_']) else .8 for n in names])
            steps=bounded_steps(start,target,seconds,caps,1/240)
            if a.mode=='astra' and tick+steps>4800:raise ValueError('Quantized action exceeds remaining simulation budget')
            for i in range(steps):
                from signing_actuator_v4 import cubic_command
                command,velocity_command=cubic_command(start,target,i+1,steps,1/240)
                robot.set_joint_position_targets(command[None])
                robot.set_joint_velocity_targets(velocity_command[None])
                sim.simulate(1/240, clock); sim.fetch_results(); clock += 1/240; tick += 1
                if tick % 8 == 0:
                    pos, rot = bodies.get_world_poses(); q = robot.get_joint_positions()[0]
                    if not all(np.isfinite(x).all() for x in [pos, rot, q]): raise RuntimeError('Nonfinite measured state')
                    trace.append(dict(t=clock, phase=phase, joint_positions_rad=q.tolist(), commanded_joint_positions_rad=command.tolist(), commanded_joint_velocities_rad_s=velocity_command.tolist(), link_positions_m=pos.tolist(), link_quaternions_wxyz=rot.tolist()))
                    world.render(); rep.orchestrator.step(rt_subframes=1, delta_time=0.)
                    frame = np.asarray(rgb.get_data(), dtype=np.uint8)
                    if frame.shape[:2] == (720, 960): encoder.stdin.write(np.ascontiguousarray(frame[..., :3]).tobytes())
            current = np.asarray(target, dtype=np.float32).copy()
        def measured_snapshot():
            pos,rot=bodies.get_world_poses()
            return dict(t=clock,joint_positions_rad=robot.get_joint_positions()[0].tolist(),link_positions_m=pos.tolist(),link_quaternions_wxyz=rot.tolist())
        def pose_probe(action):
            if action['joint_targets']:raise ValueError('Probe cannot contain joint targets')
            from signing_pose_probe_v14 import probe
            return probe(measured_snapshot(),report,action.get('hand_goals',[]))
        def resolve_action(action):
            if action['skill']=='move_hand_pose':
                if action['joint_targets']:raise ValueError('Cartesian action cannot also specify joint targets')
                from signing_cartesian_v14 import solve
                before=measured_snapshot();solution=solve(before,report,action.get('hand_goals',[]))
                target=target_vector(dict(skill='move_joints',joint_targets=solution['joint_targets']),names,limits,current)
                return target,dict(pre_action_measured_state=before,solution=solution)
            if action.get('hand_goals'):raise ValueError('Hand goals only valid for move_hand_pose')
            return target_vector(action,names,limits,current),None
        def cartesian_readback(action,resolution):
            if resolution is None:return None
            from signing_cartesian_v14 import readback
            after=measured_snapshot();rows=readback(after,report,action['hand_goals'])
            resolution.update(post_action_measured_state=after,readback=rows)
            return rows
        advance(current, .5, 'initial_settle')
        initial = robot.get_joint_positions()[0].copy()
        report.update(joint_names=names, controlled_joint_names=controlled, link_paths=paths, physical_spec=spec)
        if a.sequence is not None:
            for step in json.loads(a.sequence.read_text()):
                action = dict(skill=step.get('skill') or ('move_hand_pose' if step.get('hand_goals') else ('move_joints' if step.get('targets') else 'hold')), joint_targets=[dict(joint=k, position_rad=v) for k,v in step.get('targets',{}).items()],hand_goals=step.get('hand_goals',[]))
                if action['skill']=='probe_hand_pose':
                    events.append(dict(action=action,result=dict(status='success',pose_probe=pose_probe(action)),phase=step['name']))
                    continue
                target,resolution = resolve_action(action)
                speed = np.array([1.8 if any(s in n for s in ['wrist_','thumb_','index_','middle_','ring_','pinky_']) else .8 for n in names])
                seconds = max(step['seconds'], float(np.max(abs(target-current)/speed))*1.5)
                advance(target, seconds, step['name'])
                readback=cartesian_readback(action,resolution)
                passed=np.max(abs(robot.get_joint_positions()[0]-target))<.2 and (readback is None or all(x['passed'] for x in readback.values()))
                events.append(dict(action=action,result=dict(status='success' if passed else 'failed',cartesian_resolution=resolution),phase=step['name']))
        elif a.mode == 'control':
            target = current.copy(); target[names.index('left_shoulder_roll_joint')] = .2
            advance(target, 1., 'positive_control_left_shoulder')
            measured = robot.get_joint_positions()[0]
            report['actuation_control'] = dict(requested_delta_rad=.2, measured_delta_rad=float(measured[names.index('left_shoulder_roll_joint')]-initial[names.index('left_shoulder_roll_joint')]), max_joint_error_rad=float(np.max(abs(measured-target))))
        elif a.mode == 'no_action':
            advance(current, 1., 'no_action_control')
            report['no_action_max_drift_rad'] = float(np.max(abs(robot.get_joint_positions()[0]-initial)))
        else:
            from v2d_autonomous_policy import AutonomousPlanner
            row = next(r for r in json.loads((ROOT/'motion_player/index.json').read_text())['samples'] if r['number'] == a.clip)
            language = 'Turkish Sign Language (TID)' if row['dataset'] == 'autsl' else 'American Sign Language (ASL)'
            task = dict(key=f'v2d_clip{a.clip}_signing_diagnostic', clip_id=a.clip,
                        instruction=f"Perform the selected {language} '{row['action']}' authored manual variant specified completely in public_robot_manual_goal. Hand participation, posture, location, path, repetitions and temporal tolerances are defined there. Choose your own bounded physical joint motions using measured observations and generic local differentials. Current collision surfaces and shape-dependent support bounds are measured in the observation; maintain safe separation during preparation as well as the requested motion, since a later correction cannot erase earlier interpenetration. No motor recipe or reference trajectory is available.",
                        public_robot_manual_goal=public_goal, source_user_id=row['user_id'], source_persona_fields={}, source_persona_checker='N/A',
                        allowed_skills=['move_joints', 'move_hand_pose', 'probe_hand_pose', 'hold', 'done'], robot_embodiment='fixed-base G1 29 DOF plus two 22-DOF Sharpa hands with declared flange-aligned mount19: hand distal +Z mapped to wrist distal +X, base beyond measured flange with 1mm authored fixed connector clearance; gravity disabled and self collision disabled',
                        joint_limits_rad=limits, joint_axes_in_local_frames={n: spec['axes'][n] for n in controlled},
                        action_contract='Sparse absolute joint targets in radians. Unmentioned joints hold their targets. move_hand_pose instead takes empty joint_targets and one or two hand_goals: side, palm_position_widths relative to pelvis in measured body forward/left/up axes, unit orthogonal palm_normal_body and palm_distal_body. Generic bounded IK solves arm/wrist endpoints only, fingers unchanged. Endpoint accuracy <=0.02 shoulder widths and <=0.03 axis-vector norm. The path remains cubic JOINT interpolation, not a Cartesian straight path; choose intermediate goals if needed. It does not automatically avoid collision and contains no sign recipe. Unreachable goals fail without clipping. probe_hand_pose is a read-only planning query with the same hand_goals and empty joint_targets; it consumes one action and yields immediately to your next decision without advancing simulation. It reports requested feasibility, a nearby predicted reachable pose, predicted hand-mesh intersections, fingertip-to-opposite-palm surface distances, and three intermediate joint-path collision samples. All are kinematic predictions for the CURRENT finger shape, not measurements or task acceptance. Sparse samples do not certify continuous collision safety. No alternative pose is automatically executed. It is not a task recipe. Use it before committing an uncertain endpoint. It does not execute or automatically accept its suggested goal. move_hand_pose still rejects goals outside unchanged accuracy and does not clip. Other non-Cartesian actions must have empty hand_goals. hold/done use an empty joint_targets list. Targets outside limits are rejected. Controller uses cubic position interpolation plus its analytic velocity feedforward (same joint speed caps), with speed limits (body 0.8 rad/s, wrists and fingers 1.8 rad/s), minimum duration 0.2 s. Duration is quantized UP to240Hz ticks while verifying the continuous cubic peak against every joint speed cap. Actual interpolation duration is max(requested duration, 1.5 * max(abs(target-current)/joint_speed)); include settling time in your timing plan. No reference motion is available. Feet/legs remain fixed.',
                        budget=dict(max_model_decisions=a.max_decisions, max_actions=12, max_sim_seconds=20),
                        success_checker='Independently frozen source-grounded authored manual-form criterion. Full benchmark acceptance and persona remain separate.')
            planner = AutonomousPlanner(a.planner_spool, task, response_schema(controlled), max_decisions=a.max_decisions)
            done = False
            for _ in range(a.max_decisions):
                observation = dict(time_s=clock, robot=dict(joint_names=names, joint_positions_rad=robot.get_joint_positions()[0].tolist()),
                                   links={Path(p).name: trace[-1]['link_positions_m'][i] for i,p in enumerate(paths) if any(s in Path(p).name for s in ['hand_C_MC','fingertip','wrist_yaw','pelvis'])},
                                   execution_history=events[-8:], remaining_sim_seconds=20-clock)
                from signing_hand_geometry_v8 import observe
                observation['measured_signing_geometry'] = observe(trace[-15:], report)[-1]
                from signing_thumb_kinematics_v4 import differential
                observation['generic_thumb_local_differential'] = differential(trace[-1],report)
                for effect in observation['generic_thumb_local_differential'].values():
                    effect['local_validity'].update(calibration_status='PHYSICALLY_VALIDATED_LOCAL_DIFFERENTIAL',heldout_max_feature_error=thumb_validation['heldout_max_error'],limitation='Analytic derivative recomputed at current measured state. Local small-displacement approximation, not a globally linear offline map; at most L1=0.15 rad per prediction. Sampled neutral/curled/flexed physical validation does not certify all joint configurations.')
                from signing_arm_kinematics_v6 import differential as arm_differential
                observation['generic_arm_local_differential']=arm_differential(trace[-1],report)
                for effect in observation['generic_arm_local_differential'].values():
                    effect['local_validity'].update(status='PHYSICALLY_VALIDATED_LOCAL_ANALYTIC_DIFFERENTIAL',heldout_max_feature_error=arm_validation['heldout_max_error'],limitation='Current-state rigid-joint derivative; only local L1 <= 0.12 rad perturbations. Relinearize after movement. Neutral/bent calibration is not a certificate for arbitrarily large moves or all configurations.')
                actions = planner.decide(observation)
                for action in actions:
                    if len(events) >= 12 or clock >= 20: done = True; break
                    start = clock
                    try:
                        if action['skill']=='probe_hand_pose':
                            result=dict(status='success',pose_probe=pose_probe(action),actual_duration_s=0.)
                        else:
                            target,resolution = resolve_action(action)
                            speed = np.array([1.8 if any(s in n for s in ['wrist_','thumb_','index_','middle_','ring_','pinky_']) else .8 for n in names])
                            seconds = max(float(action['duration_s']), float(np.max(abs(target-current)/speed))*1.5)
                            if clock+seconds > 20: raise ValueError('Action exceeds remaining simulation budget')
                            advance(target, seconds, 'astra:'+action['skill'])
                            err = float(np.max(abs(robot.get_joint_positions()[0]-target)))
                            readback=cartesian_readback(action,resolution)
                            passed=err<.2 and (readback is None or all(x['passed'] for x in readback.values()))
                            result = dict(status='success' if passed else 'failed', max_joint_target_error_rad=err, actual_duration_s=clock-start,cartesian_resolution=resolution)
                    except ValueError as e: result = dict(status='failed', reason=str(e))
                    events.append(dict(request_id=planner.decisions[-1]['request_id'], start_s=start, end_s=clock, action=action, result=result))
                    write(a.out/'autonomous_events.json', events)
                    if action['skill'] == 'done': done = True; break
                    if result['status'] != 'success' or action['skill']=='probe_hand_pose': break
                if done: break
            report['astra_decisions'] = planner.decisions
        if any(e['result']['status'] != 'success' for e in events):
            raise RuntimeError('One or more physical actions failed; diagnostics cannot accept action failure')
        report.update(status='EXECUTED', owner_acceptance='NOT_ACCEPTED_DIAGNOSTIC_ONLY', simulated_seconds=clock,
                      measured_max_joint_excursion_rad=float(np.max(abs(np.array([r['joint_positions_rad'] for r in trace])-initial))),
                      physical_state_finite=True, pose_updates_after_reset=0)
    except Exception as e:
        report.update(error=repr(e), traceback=traceback.format_exc()); print(report['traceback'], flush=True)
    finally:
        if planner is not None: planner.close('failed' if report.get('error') else 'completed')
        if encoder is not None:
            encoder.stdin.close(); report['video_encoder_exit'] = encoder.wait(timeout=60)
        write(a.out/'trace.json', trace); write(a.out/'autonomous_events.json', events)
        write(a.out/'verification.json', report); print('SIGNING_DIAGNOSTIC_RESULT', json.dumps(report), flush=True)
        app.close()
    return int(bool(report.get('error')))


if __name__ == '__main__':
    raise SystemExit(main())
