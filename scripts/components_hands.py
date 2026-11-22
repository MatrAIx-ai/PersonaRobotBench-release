"""PhysX-controlled Sharpa Wave gesture adapter; no human finger labels are invented.

Reuses the existing AutonomousPlanner/run_loop. The thumb checker receives live
rigid-body landmarks, not commanded joint targets. Authored A/B preferences are
explicitly separate from the preserved NTU performer identity.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import traceback

import numpy as np
from scipy.spatial.transform import Rotation
from component_assets import DEFAULT_HAND_ASSET, resolve_hand_asset

ROOT = Path(__file__).resolve().parents[1]
FINGERS = ('thumb', 'index', 'middle', 'ring', 'little')
ASSET = ROOT / DEFAULT_HAND_ASSET


def geometry(points):
    result = {}
    for name, p in points.items():
        a = np.asarray(p['middle']) - p['base']
        b = np.asarray(p['tip']) - p['middle']
        a /= np.linalg.norm(a); b /= np.linalg.norm(b)
        result[name] = {'bend_rad': float(np.arccos(np.clip(a @ b, -1, 1))),
                        'upward_alignment': float(a[2])}
    return result


def profile(variant):
    return {'id': variant, 'source': 'designed_explicit_preference_not_source_identity',
            'instruction': ('Pause deliberately for at least 2 seconds before the first finger movement, then form the thumbs-up and hold it.'
                            if variant == 'A' else 'Start finger motion without a deliberate initial pause, then form the thumbs-up and hold it.'),
            'initial_pause_min_s': 2. if variant == 'A' else None,
            'initial_pause_max_s': .5 if variant == 'B' else None}


def build_scene(path, asset=None):
    asset = resolve_hand_asset(asset, root=ROOT)
    from pxr import Usd, UsdGeom, UsdPhysics, UsdLux, Gf, Sdf
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(stage, 1.)
    root = UsdGeom.Xform.Define(stage, '/World'); stage.SetDefaultPrim(root.GetPrim())
    scene = UsdPhysics.Scene.Define(stage, '/World/Physics')
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1)); scene.CreateGravityMagnitudeAttr(9.81)
    scene.GetPrim().CreateAttribute('physxScene:timeStepsPerSecond', Sdf.ValueTypeNames.Int).Set(240)
    hand = UsdGeom.Xform.Define(stage, '/World/Hand')
    hand.GetPrim().GetReferences().AddReference(str(asset))
    cache = UsdGeom.XformCache()
    links = {p.GetName(): str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    base = links['right_thumb_PP']; mid = links['right_thumb_DP']
    xyz = lambda p: np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(p)).ExtractTranslation())
    axis = xyz(mid) - xyz(base); axis /= np.linalg.norm(axis)
    orient = Rotation.align_vectors([[0., 0., 1.]], [axis])[0]
    q = orient.as_quat()
    hand.AddTranslateOp().Set(Gf.Vec3d(0, 0, .55))
    hand.AddOrientOp().Set(Gf.Quatf(float(q[3]), Gf.Vec3f(*map(float, q[:3]))))
    cache = UsdGeom.XformCache()
    palm = links['right_hand_C_MC']
    pose = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(palm))
    joint = UsdPhysics.FixedJoint.Define(stage, '/World/WristFixture')
    joint.CreateBody1Rel().SetTargets([palm]); joint.CreateLocalPos0Attr(pose.ExtractTranslation())
    joint.CreateLocalRot0Attr(Gf.Quatf(pose.ExtractRotationQuat()))
    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            p.CreateAttribute('physxRigidBody:solverPositionIterationCount', Sdf.ValueTypeNames.Int).Set(32)
            p.CreateAttribute('physxRigidBody:solverVelocityIterationCount', Sdf.ValueTypeNames.Int).Set(8)
        if p.HasAPI(UsdPhysics.ArticulationRootAPI):
            p.AddAppliedSchema('PhysxArticulationAPI')
            p.CreateAttribute('physxArticulation:enabledSelfCollisions', Sdf.ValueTypeNames.Bool).Set(False)
        if p.IsA(UsdPhysics.RevoluteJoint):
            d = UsdPhysics.DriveAPI.Apply(p, 'angular')
            d.CreateTypeAttr('force'); d.CreateStiffnessAttr(12.); d.CreateDampingAttr(1.)
            d.CreateMaxForceAttr(2.); d.CreateTargetPositionAttr(0.)
    # Use the actual rigid-body segment origins and a fixed distal-tip offset.
    binding = {}
    for finger in FINGERS:
        key = 'pinky' if finger == 'little' else finger
        b = links[f'right_{key}_PP']; m = links[f'right_{key}_DP' if finger == 'thumb' else f'right_{key}_MP']
        tip = links[f'right_{key}_fingertip'] if finger == 'thumb' else links[f'right_{key}_DP']
        tip_parent = links[f'right_{key}_DP']
        local = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(tip_parent)).GetInverse().Transform(Gf.Vec3d(*xyz(tip)))
        binding[finger] = {'base': b, 'middle': m, 'tip_body': tip_parent, 'tip_local': list(local)}
    # Background and wrist fixture are authored, not an NTU scene reconstruction.
    floor = UsdGeom.Cube.Define(stage, '/World/Table'); floor.CreateSizeAttr(1.)
    floor.AddTranslateOp().Set((0, 0, .40)); floor.AddScaleOp().Set((.8, .8, .03))
    floor.CreateDisplayColorAttr([(0.2, .23, .27)])
    UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
    light = UsdLux.DomeLight.Define(stage, '/World/Light'); light.CreateIntensityAttr(1600.)
    camera = UsdGeom.Camera.Define(stage, '/World/Camera')
    center = np.mean([xyz(links[n]) for n in ('right_thumb_PP', 'right_index_PP', 'right_pinky_PP')], axis=0)
    eye = center + orient.apply([.38, -.45, .28])
    camera.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*center), Gf.Vec3d(0, 0, 1)).GetInverse())
    camera.CreateFocalLengthAttr(44.); camera.CreateClippingRangeAttr((.01, 100.))
    stage.GetRootLayer().Save()
    return {'links': links, 'bindings': binding, 'asset': str(asset),
            'asset_entrypoint_sha256': hashlib.sha256(asset.read_bytes()).hexdigest(), 'camera_center': center.tolist()}


def measured_pause(trace, events):
    """Longest actual stationary deliberate hold before first measured movement.

    Initial settling never counts. A redundant extend command is not movement;
    separate holds separated by motion are not added together.
    """
    field = 'joint_positions_rad' if trace and 'joint_positions_rad' in trace[0] else 'joint_positions_m'
    motion_threshold = .04 if field == 'joint_positions_rad' else .0004
    velocity_threshold = .03 if field == 'joint_positions_rad' else .001
    initial = [f for f in trace if f['phase'] == 'initial_settle']
    reference = np.asarray(initial[-1][field]) if initial else np.asarray(trace[0][field])
    cutoff = initial[-1]['t'] if initial else trace[0]['t']
    movement = next((f['t'] for f in trace if f['t'] > cutoff and np.max(np.abs(np.asarray(f[field])-reference)) > motion_threshold), None)
    end = movement if movement is not None else trace[-1]['t']
    holds = [(e['start_s'], e['end_s']) for e in events if e['action']['skill'] == 'hold']
    longest = current = 0.
    for left, right in zip(trace[:-1], trace[1:]):
        dt = right['t'] - left['t']
        deliberate = any(a-1e-8 <= left['t'] and right['t'] <= b+1e-8 for a,b in holds)
        speed = np.max(np.abs(np.asarray(right[field])-left[field])) / max(dt, 1e-9)
        if left['t'] >= cutoff-1e-8 and right['t'] <= end+1e-8 and deliberate and speed <= velocity_threshold:
            current += dt; longest = max(longest, current)
        else:
            current = 0.
    return {'continuous_stationary_deliberate_hold_s': longest, 'first_measured_movement_s': movement,
            'motion_threshold': motion_threshold, 'stationary_velocity_threshold': velocity_threshold,
            'measurement_field': field, 'measurement_version': 'measured_continuous_pre_motion_v2'}


class HandEnvironment:
    def __init__(self, robot, bodies, spec, advance, sample, trace, out, variant, source):
        self.robot, self.bodies, self.spec = robot, bodies, spec
        self.advance, self.sample, self.out = advance, sample, out
        self.trace = trace
        self.profile, self.source = profile(variant), source
        self.names = list(robot.dof_names)
        self.command = robot.get_joint_positions()[0].copy()
        self.events = []

    def observe(self):
        f = self.sample()
        pause = measured_pause(self.trace, self.events)
        return {'time_s': f['t'], 'finger_joints': f['finger_joints'], 'finger_geometry': geometry(f['finger_joints']),
                'robot': {'joint_names': self.names, 'joint_positions_rad': f['joint_positions_rad']},
                'qualifying_initial_deliberate_hold_s': pause['continuous_stationary_deliberate_hold_s'], 'persona_pause_measurement': pause, 'persona': self.profile,
                'source_user': self.source, 'finger_landmarks_provenance': 'measured_robot_rigid_body_poses_not_NTU_finger_annotation'}

    def execute(self, a):
        skill = a['skill']; target = self.command.copy()
        if skill in ('fold', 'extend'):
            finger = a['object']
            if finger not in FINGERS: return {'status': 'failed', 'reason': 'Choose a named finger.'}
            key = 'pinky' if finger == 'little' else finger
            for i, name in enumerate(self.names):
                if f'right_{key}_' not in name: continue
                if name.endswith(('PIP', 'MCP_FE', 'IP', 'DIP')):
                    target[i] = (1.25 if name.endswith(('PIP', 'IP')) else .65 if name.endswith('DIP') else .3) if skill == 'fold' else 0.
            duration = 1. / a['speed_scale']
        else:
            duration = a['duration_s'] if skill == 'hold' else 1. if skill == 'done' else .025
        start = self.command.copy()
        for i in range(max(1, round(duration * 240))):
            w = min(1., (i+1) / (duration * 240)); w = w*w*(3-2*w)
            self.advance(start*(1-w)+target*w, 'policy:'+skill)
        self.command = target
        obs = self.observe()
        error = float(np.max(np.abs(np.array(obs['robot']['joint_positions_rad'])-target)))
        return {'status': 'success' if error < .12 else 'failed', 'max_joint_target_error_rad': error,
                'finger_geometry': obs['finger_geometry'], 'finished': skill == 'done'}

    def record(self, events):
        self.events = copy.deepcopy(events)
        (self.out/'autonomous_events.json').write_text(json.dumps(events, indent=2))


def persona_score(trace, events, variant, task_pass):
    measured = measured_pause(trace, events)
    before = measured['continuous_stationary_deliberate_hold_s']
    passes = measured['first_measured_movement_s'] is not None and (before >= 1.98 if variant == 'A' else before <= .5)
    return {'outcome': 'PASS' if passes and task_pass else 'FAIL', 'deliberate_initial_pause_s': before, 'measured_pause': measured,
            'constraint_pass': passes, 'task_success_required': True, 'profile': profile(variant)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--number', type=int, choices=[649, 651], required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--persona', choices=['A', 'B'], default='A')
    p.add_argument('--mode', choices=['positive', 'no_action', 'wrong_thumb', 'wrong_persona', 'astra'], default='positive')
    p.add_argument('--planner-spool', type=Path)
    p.add_argument('--hand-asset', type=Path, help='Converted right Sharpa Wave USD; alternatively PERSONA_SHARPA_USD')
    a = p.parse_args(); a.hand_asset = resolve_hand_asset(a.hand_asset, root=ROOT)
    a.out.mkdir(parents=True, exist_ok=False)
    source = next(x for x in json.loads((ROOT/'motion_player/index.json').read_text())['samples'] if x['number'] == a.number)
    config = json.loads((ROOT/'success_check/configs/task_configs/ntu120'/f"{source['sample_id']}.json").read_text())
    report = {'clip_id': a.number, 'source_sample': source, 'parameters': vars(a).copy(),
              'scope': 'AUTHORED_SHARPA_WAVE_GESTURE_SCENE_PHYSX_EXECUTION', 'source_finger_labels_available': False,
              'source_body_to_hand_fidelity_claim': False, 'task_outcome': 'NOT_EVALUABLE',
              'control': 'joint_position_drive_targets_only', 'implementation_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    report['parameters'] = {k: str(v) if isinstance(v, Path) else v for k,v in report['parameters'].items()}
    import osqp
    from isaacsim import SimulationApp
    gpu = int(os.getenv('ISAAC_GPU_INDEX', '0'))
    app = SimulationApp({'headless': True, 'multi_gpu': False, 'active_gpu': gpu, 'physics_gpu': gpu,
                         'limit_cpu_threads': 8, 'create_new_stage': False, 'extra_args': ['--/renderer/multiGpu/enabled=false']})
    trace = []; frames = []; planner = None
    try:
        import omni.usd, omni.physx
        from isaacsim.core.api import World
        from isaacsim.core.prims import Articulation, RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager
        from interaction_scoring import score, signal
        spec = build_scene(a.out/'initial.usda',a.hand_asset); (a.out/'scene.json').write_text(json.dumps(spec, indent=2))
        SimulationManager.enable_usd_notice_handler(True)
        omni.usd.get_context().open_stage(str(a.out/'initial.usda'))
        for _ in range(8): app.update()
        world = World(physics_dt=1/240, rendering_dt=1/240, physics_prim_path='/World/Physics', device='cpu')
        robot = world.scene.add(Articulation('/World/Hand', name='hand'))
        paths = sorted(spec['links'].values())
        bodies = world.scene.add(RigidPrim(paths, name='measured_finger_links', reset_xform_properties=False))
        world.reset(); names = list(robot.dof_names)
        q = np.zeros((1, len(names)), np.float32)
        robot.set_joint_positions(q); robot.set_joint_velocities(q); robot.set_joint_position_targets(q)
        report['joint_names'] = names
        clock = 0.; phase = 'initial_settle'; tick = 0
        sim = omni.physx.get_physx_simulation_interface()
        def sample():
            pos, quat = bodies.get_world_poses(); body_poses = {n: {'position': p.tolist(), 'quaternion_wxyz': q.tolist()} for n,p,q in zip(paths,pos,quat)}
            points = {}
            for finger, binding in spec['bindings'].items():
                j = paths.index(binding['tip_body']); rot = Rotation.from_quat(quat[j,[1,2,3,0]])
                points[finger] = {'base': pos[paths.index(binding['base'])].tolist(), 'middle': pos[paths.index(binding['middle'])].tolist(),
                                  'tip': (pos[j]+rot.apply(binding['tip_local'])).tolist()}
            f = {'t': clock, 'phase': phase, 'joint_positions_rad': robot.get_joint_positions()[0].tolist(),
                 'finger_joints': points, 'bodies': body_poses}
            if not trace or clock > trace[-1]['t'] + 1e-9:
                trace.append(f); frames.append({'t': clock, 'measurements': {'finger_joints': signal(points, 'm')}})
            return f
        def advance(command, label):
            nonlocal clock, tick, phase
            phase = label; robot.set_joint_position_targets(np.array([command], np.float32))
            sim.simulate(1/240, clock); sim.fetch_results(); clock += 1/240; tick += 1
            if tick % 4 == 0: sample()
        for _ in range(240): advance(q[0], 'initial_settle')
        sample(); initial = frames[0]
        env = HandEnvironment(robot, bodies, spec, advance, sample, trace, a.out, a.persona, source)
        if a.mode == 'astra':
            if not a.planner_spool: raise ValueError('--planner-spool required for Astra')
            from v2d_autonomous_policy import AutonomousPlanner, schema, run_loop
            skills = {'fold': 'Curl one named finger with physical joint drives.', 'extend': 'Extend one named finger with physical joint drives.',
                      'hold': 'Deliberately maintain current drive targets; physics continues.', 'observe': 'Read fresh measured finger geometry.',
                      'done': 'Finish and settle; success is scored independently.'}
            task = {'key': f'v2d_clip{a.number}_thumb_up', 'clip_id': a.number, 'instruction': config['task_group_id'],
                    'allowed_skills': list(skills), 'skill_interface': skills, 'persona': profile(a.persona),
                    'source_user': source, 'criteria': config,
                    'execution_contract': 'Choose fingers and order yourself. Extend thumb upwards; fold the other four fingers. All fingers must meet the supplied geometry thresholds for final 0.5 seconds. Initial settling is NOT a deliberate persona pause. Observe qualifying_initial_deliberate_hold_s. No reference playback.',
                    'scope': report['scope'], 'budget': {'max_actions': 30, 'max_decisions': 8, 'max_sim_seconds': 60}}
            planner = AutonomousPlanner(a.planner_spool, task, schema(list(skills), list(FINGERS), []), max_decisions=8)
            outcome = run_loop(env, planner, max_actions=30, max_sim_seconds=60)
            report['autonomous_status'] = outcome['status']; report['astra_decisions'] = planner.decisions
        else:
            actions = []
            def act(skill, obj='none', duration=1.):
                return {'skill': skill, 'object': obj, 'target': 'none', 'duration_s': duration, 'speed_scale': 1., 'grip_scale': 1.}
            if a.mode != 'no_action':
                if a.persona == 'A' and a.mode != 'wrong_persona': actions.append(act('hold', duration=2.1))
                actions += [act('fold', finger) for finger in FINGERS[1:]]
                if a.mode == 'wrong_thumb': actions.append(act('fold', 'thumb'))
            actions.append(act('done'))
            for action in actions:
                before = clock; result = env.execute(action)
                env.record(env.events+[{'index': len(env.events), 'start_s': before, 'end_s': clock, 'action': action, 'result': result,
                                       'request_id': 'scripted_control_not_Astra'}])
            report['autonomous_status'] = 'SCRIPTED_COMPONENT_VALIDATION_NOT_ASTRA'
        scored, bound, data = score({'number': a.number, 'goals': {}, 'checker': 'hand_gesture'}, config, initial, frames)
        report.update(physics_validation='PASS', task_outcome=scored['outcome'], scoring=scored,
                      final_geometry=geometry(trace[-1]['finger_joints']), persona=persona_score(trace, env.events, a.persona, scored['outcome']=='PASS'))
        (a.out/'bound_config.json').write_text(json.dumps(bound, indent=2)); (a.out/'scorer_input.json').write_text(json.dumps(data))
    except Exception as exc:
        report.update(error=repr(exc), traceback=traceback.format_exc(), physics_validation='FAIL'); print(report['traceback'], flush=True)
    finally:
        (a.out/'trace.json').write_text(json.dumps(trace)); (a.out/'measurements.json').write_text(json.dumps(frames))
        (a.out/'verification.json').write_text(json.dumps(report, indent=2))
        if planner: planner.close(report.get('autonomous_status', 'failed'))
        print('HANDS_RESULT', json.dumps(report), flush=True); app.close()
    return 0 if report.get('physics_validation') == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
