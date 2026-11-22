"""Free-base Unitree G1 walking driver; scripted controls or planner episodes.

Physics, observation and action contract come from Isaac Lab's
`Isaac-Velocity-Flat-G1-v0` (velocity_env_cfg.py, g1/rough_env_cfg.py,
g1/flat_env_cfg.py, isaaclab_assets/robots/unitree.py) and are cross-checked
against the live env dump written by v2d_g1_isaaclab_reference.py.

The only thing commanding the joints is the pretrained policy. The root is set
once at initialization; there is no root or joint write after that, no fixed
base and no reference motion. A fall stays a fall.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import traceback
import numpy as np

# name: (lin_vel_x, lin_vel_y, ang_vel_z)
# `noaction` never calls the policy after settle: joints hold their last targets.
SCRIPTED = {'forward': (.6, 0., 0.), 'forward_slow': (.3, 0., 0.), 'stand': (0., 0., 0.), 'backward': (-.6, 0., 0.),
            'sideways': (0., .5, 0.), 'spin': (0., 0., 1.), 'noaction': None}
# Accepted planner command box. Lateral and yaw are the flat task's trained
# ranges. speed_m_s keeps the H1 skill's +-0.6 interface; the policy was trained
# on 0..1 m/s only, so a negative speed is accepted but untrained, and the
# measured wrong_backward control falls, as H1's backward control did.
COMMAND_LIMITS = dict(speed_m_s=(-.6, .6), lateral_m_s=(-.5, .5), yaw_rate_rad_s=(-1., 1.))
PHYSICS_DT = .005
DECIMATION = 4
SETTLE_S = 2.
MAX_SIM_S = 22.
ACTION_SCALE = .5
ROOT_HEIGHT_INIT = .74
USD_RELATIVE = 'tree/6.0/Isaac/IsaacLab/Robots/Unitree/G1/g1_minimal.usd'
POLICY_RELATIVE = 'policy/5.1/checkpoint.pt'
# Policy joint order: PhysX articulation order read from the live Isaac Lab env.
POLICY_JOINTS = [
    'left_hip_pitch_joint', 'right_hip_pitch_joint', 'torso_joint', 'left_hip_roll_joint', 'right_hip_roll_joint',
    'left_shoulder_pitch_joint', 'right_shoulder_pitch_joint', 'left_hip_yaw_joint', 'right_hip_yaw_joint',
    'left_shoulder_roll_joint', 'right_shoulder_roll_joint', 'left_knee_joint', 'right_knee_joint',
    'left_shoulder_yaw_joint', 'right_shoulder_yaw_joint', 'left_ankle_pitch_joint', 'right_ankle_pitch_joint',
    'left_elbow_pitch_joint', 'right_elbow_pitch_joint', 'left_ankle_roll_joint', 'right_ankle_roll_joint',
    'left_elbow_roll_joint', 'right_elbow_roll_joint', 'left_five_joint', 'left_three_joint', 'left_zero_joint',
    'right_five_joint', 'right_three_joint', 'right_zero_joint', 'left_six_joint', 'left_four_joint',
    'left_one_joint', 'right_six_joint', 'right_four_joint', 'right_one_joint', 'left_two_joint', 'right_two_joint']
# First matching pattern wins. Values transcribed from G1_CFG in unitree.py.
DEFAULT_POSE = [(r'.*_hip_pitch_joint', -.20), (r'.*_knee_joint', .42), (r'.*_ankle_pitch_joint', -.23),
                (r'.*_elbow_pitch_joint', .87), (r'left_shoulder_roll_joint', .16), (r'left_shoulder_pitch_joint', .35),
                (r'right_shoulder_roll_joint', -.16), (r'right_shoulder_pitch_joint', .35), (r'left_one_joint', 1.),
                (r'right_one_joint', -1.), (r'left_two_joint', .52), (r'right_two_joint', -.52), (r'.*', 0.)]
# pattern, stiffness, damping, effort limit, armature
ACTUATORS = [(r'.*_hip_yaw_joint|.*_hip_roll_joint', 150., 5., 300., .01),
             (r'.*_hip_pitch_joint|.*_knee_joint|torso_joint', 200., 5., 300., .01),
             (r'.*_ankle_pitch_joint|.*_ankle_roll_joint', 20., 2., 20., .01),
             (r'.*_shoulder_.*|.*_elbow_.*', 40., 10., 300., .01),
             (r'.*_(zero|one|two|three|four|five|six)_joint', 40., 10., 300., .001)]
KEY_BODIES = {'pelvis': 'pelvis', 'torso': 'torso_link', 'left_foot': 'left_ankle_roll_link',
              'right_foot': 'right_ankle_roll_link', 'left_wrist': 'left_palm_link', 'right_wrist': 'right_palm_link'}


def per_joint(table, name):
    return next(row[1:] for row in table if re.fullmatch(row[0], name))


def load_actor(path, torch):
    """Deterministic actor mean from an rsl_rl checkpoint (either state layout)."""
    raw = torch.load(path, map_location='cpu', weights_only=True)
    state = raw.get('model_state_dict') or raw['actor_state_dict']
    prefix = 'actor.' if 'actor.0.weight' in state else 'mlp.'
    layers = []
    for index in (0, 2, 4, 6):
        weight, bias = state[f'{prefix}{index}.weight'], state[f'{prefix}{index}.bias']
        linear = torch.nn.Linear(weight.shape[1], weight.shape[0])
        linear.weight.data.copy_(weight)
        linear.bias.data.copy_(bias)
        layers.append(linear)
        if index != 6:
            layers.append(torch.nn.ELU())
    return torch.nn.Sequential(*layers).eval(), raw['iter']


def rotation(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])


def command_error(action):
    for key, (low, high) in COMMAND_LIMITS.items():
        if not low <= action.get(key, 0.) <= high:
            return f'{key}={action[key]} outside accepted range [{low}, {high}]'
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--mode', choices=[*SCRIPTED, 'astra'], required=True)
    p.add_argument('--clip', type=int)
    p.add_argument('--planner-spool')
    p.add_argument('--assets', type=Path)
    p.add_argument('--policy', type=Path, help='override the checkpoint under --assets')
    p.add_argument('--seconds', type=float, default=10., help='scripted command duration after settle')
    p.add_argument('--device', default='cpu')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    assets = a.assets or root/'outputs/v2d_tasks/_g1_walk_dev/assets'
    usd, policy_path = assets/USD_RELATIVE, a.policy or assets/POLICY_RELATIVE

    from isaacsim import SimulationApp
    app = SimulationApp({'headless': True, 'multi_gpu': False, 'active_gpu': 0, 'physics_gpu': 0,
                         'limit_cpu_threads': 8, 'extra_args': ['--/renderer/multiGpu/enabled=false']})
    sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
    report = {'scope': 'physical controller qualification only; no Astra inference', 'mode': a.mode, 'seed': 'unseeded',
              'status': 'RUNNING', 'policy_sha256': sha(policy_path), 'usd_sha256': sha(usd), 'device': a.device}
    trace = []
    planner = None
    try:
        import torch
        import omni.usd
        from isaacsim.core.api import World
        from isaacsim.core.experimental.prims import Articulation
        from isaacsim.core.prims import RigidPrim
        from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade

        actor, policy_iteration = load_actor(policy_path, torch)
        world = World(physics_dt=PHYSICS_DT, rendering_dt=PHYSICS_DT, device=a.device)
        stage = omni.usd.get_context().get_stage()

        # Scene values: PhysxCfg defaults plus MySceneCfg terrain material.
        scene = next(prim for prim in stage.Traverse() if prim.IsA(UsdPhysics.Scene))
        scene_api = PhysxSchema.PhysxSceneAPI.Apply(scene)
        scene_api.CreateSolverTypeAttr().Set('TGS')
        scene_api.CreateEnableStabilizationAttr().Set(False)
        scene_api.CreateEnableCCDAttr().Set(False)
        scene_api.CreateBounceThresholdAttr().Set(.5)
        scene_api.CreateFrictionOffsetThresholdAttr().Set(.04)
        scene_api.CreateFrictionCorrelationDistanceAttr().Set(.025)
        scene_api.CreateTimeStepsPerSecondAttr().Set(round(1/PHYSICS_DT))
        UsdPhysics.Scene(scene).CreateGravityDirectionAttr().Set(Gf.Vec3f(0, 0, -1))
        UsdPhysics.Scene(scene).CreateGravityMagnitudeAttr().Set(9.81)

        def material(path, static, dynamic):
            shade = UsdShade.Material.Define(stage, path)
            api = UsdPhysics.MaterialAPI.Apply(shade.GetPrim())
            api.CreateStaticFrictionAttr().Set(static)
            api.CreateDynamicFrictionAttr().Set(dynamic)
            api.CreateRestitutionAttr().Set(0.)
            return shade

        def bind(prim, shade):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(shade, UsdShade.Tokens.weakerThanDescendants, 'physics')

        ground = UsdGeom.Plane.Define(stage, '/World/ground')
        ground.CreateAxisAttr().Set('Z')
        UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
        ground_material = material('/World/PhysicsMaterials/ground', 1., 1.)
        ground_physx = PhysxSchema.PhysxMaterialAPI.Apply(ground_material.GetPrim())
        ground_physx.CreateFrictionCombineModeAttr().Set('multiply')
        ground_physx.CreateRestitutionCombineModeAttr().Set('multiply')
        bind(ground.GetPrim(), ground_material)

        robot_prim = stage.DefinePrim('/World/G1', 'Xform')
        robot_prim.GetReferences().AddReference(str(usd))
        UsdGeom.XformCommonAPI(robot_prim).SetTranslate(Gf.Vec3d(0, 0, ROOT_HEIGHT_INIT))
        bodies_usd = [prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
        # physics_material startup event: every robot shape gets 0.8/0.6/0.
        robot_material = material('/World/PhysicsMaterials/robot', .8, .6)
        for prim in bodies_usd:  # G1_CFG rigid_props
            api = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
            api.CreateDisableGravityAttr().Set(False)
            api.CreateRetainAccelerationsAttr().Set(False)
            api.CreateLinearDampingAttr().Set(0.)
            api.CreateAngularDampingAttr().Set(0.)
            api.CreateMaxLinearVelocityAttr().Set(1000.)
            api.CreateMaxAngularVelocityAttr().Set(1000.)
            api.CreateMaxDepenetrationVelocityAttr().Set(1.)
        colliders = [prim for prim in stage.Traverse()
                     if prim.HasAPI(UsdPhysics.CollisionAPI) and str(prim.GetPath()).startswith('/World/G1/')]
        for prim in colliders:
            bind(prim, robot_material)
        root_prim = stage.GetPrimAtPath('/World/G1/pelvis')
        articulation_api = PhysxSchema.PhysxArticulationAPI.Apply(root_prim)  # G1_CFG articulation_props
        articulation_api.CreateEnabledSelfCollisionsAttr().Set(False)
        articulation_api.CreateSolverPositionIterationCountAttr().Set(8)
        articulation_api.CreateSolverVelocityIterationCountAttr().Set(4)

        robot = Articulation('/World/G1/pelvis')
        body_paths = [str(prim.GetPath()) for prim in bodies_usd]
        feet_paths = ['/World/G1/left_ankle_roll_link', '/World/G1/right_ankle_roll_link']
        # PhysX 6 needs a filter group per sensor pattern, including net-force sensors.
        feet = world.scene.add(RigidPrim(feet_paths, name='feet', reset_xform_properties=False,
                                         track_contact_forces=True, contact_filter_prim_paths_expr=[[], []]))
        bodies = world.scene.add(RigidPrim(body_paths, name='saved_bodies', reset_xform_properties=False))
        world.reset()
        feet.initialize()
        bodies.initialize()

        names = list(robot.dof_names)
        if sorted(names) != sorted(POLICY_JOINTS):
            raise ValueError(f'G1 DoF set differs from the policy: {names}')
        order = np.array([names.index(name) for name in POLICY_JOINTS])  # policy index -> sim DoF
        default = np.array([per_joint(DEFAULT_POSE, name)[0] for name in POLICY_JOINTS], dtype=np.float32)
        gains = np.array([per_joint(ACTUATORS, name) for name in POLICY_JOINTS], dtype=np.float32)
        in_sim = lambda values: np.asarray(values, dtype=np.float32)[np.argsort(order)][None]
        robot.set_dof_gains(in_sim(gains[:, 0]), in_sim(gains[:, 1]))
        robot.set_dof_max_efforts(in_sim(gains[:, 2]))
        robot.set_dof_armatures(in_sim(gains[:, 3]))
        # Reset write, the single root/joint state write of the episode.
        robot.set_world_poses(positions=[[0., 0., ROOT_HEIGHT_INIT]], orientations=[[1., 0., 0., 0.]])
        robot.set_velocities(linear_velocities=[[0., 0., 0.]], angular_velocities=[[0., 0., 0.]])
        robot.set_dof_positions(in_sim(default))
        robot.set_dof_velocities(in_sim(np.zeros_like(default)))
        robot.set_dof_position_targets(in_sim(default))

        read = lambda values: np.asarray(values.numpy() if hasattr(values, 'numpy') else values)
        stiffness, damping = robot.get_dof_gains()
        report.update(
            feet_paths=feet_paths, joint_names=names, policy_joint_names=POLICY_JOINTS,
            gravity_m_s2=round(float(UsdPhysics.Scene(scene).GetGravityMagnitudeAttr().Get()), 4),
            world_anchored_joints=sum(prim.IsA(UsdPhysics.Joint) and not (
                UsdPhysics.Joint(prim).GetBody0Rel().GetTargets() and UsdPhysics.Joint(prim).GetBody1Rel().GetTargets())
                for prim in stage.Traverse()),
            root_pose_writes_after_initialization=0, physics_dt=PHYSICS_DT, policy_dt=PHYSICS_DT*DECIMATION,
            decimation=DECIMATION, action_scale=ACTION_SCALE, body_paths=body_paths,
            key_bodies={key: body_paths.index('/World/G1/'+name) for key, name in KEY_BODIES.items()},
            policy_path=str(policy_path), policy_iteration=policy_iteration, usd_path=str(usd),
            observation_layout=['base_lin_vel:3', 'base_ang_vel:3', 'projected_gravity:3', 'velocity_commands:3',
                                'joint_pos_rel:37', 'joint_vel_rel:37', 'last_action:37'],
            default_joint_positions=default.tolist(), readback=dict(
                stiffness=read(stiffness)[0, order].tolist(), damping=read(damping)[0, order].tolist(),
                max_effort=read(robot.get_dof_max_efforts())[0, order].tolist(),
                armature=read(robot.get_dof_armatures())[0, order].tolist(),
                max_velocity=read(robot.get_dof_max_velocities())[0, order].tolist(),
                total_mass_kg=float(read(robot.get_link_masses()).sum()),
                solver_iterations=[read(x).ravel().tolist() for x in robot.get_solver_iteration_counts()],
                self_collisions=read(robot.get_enabled_self_collisions()).ravel().tolist(),
                solver_type=scene_api.GetSolverTypeAttr().Get(),
                enable_gpu_dynamics=scene_api.GetEnableGPUDynamicsAttr().Get()))
        print('PHYSICAL_CONTROL_READY', flush=True)

        tick = 0
        calls = 0
        last_action = np.zeros(37, dtype=np.float32)
        targets = default.copy()

        def base_state():
            position, quaternion = (read(x)[0] for x in robot.get_world_poses())
            linear, angular = (read(x)[0] for x in robot.get_velocities())
            transposed = rotation(quaternion).T
            return position, quaternion, linear, angular, transposed@linear, transposed@angular, transposed

        def policy_step(command):
            nonlocal calls, last_action, targets
            _, _, _, _, linear_b, angular_b, transposed = base_state()
            joint_positions = read(robot.get_dof_positions())[0][order]
            joint_velocities = read(robot.get_dof_velocities())[0][order]
            observation = np.concatenate([linear_b, angular_b, transposed@np.array([0., 0., -1.]), command,
                                          joint_positions-default, joint_velocities, last_action]).astype(np.float32)
            with torch.inference_mode():
                last_action = actor(torch.from_numpy(observation)).numpy().copy()
            targets = default+ACTION_SCALE*last_action
            robot.set_dof_position_targets(in_sim(targets))
            calls += 1

        def record(command):
            position, quaternion, linear, angular, linear_b, angular_b, _ = base_state()
            foot_positions, foot_quaternions = feet.get_world_poses()
            body_positions, body_quaternions = bodies.get_world_poses()
            trace.append(dict(
                t=tick*PHYSICS_DT, root_position=position.tolist(), root_quaternion_wxyz=quaternion.tolist(),
                root_linear_velocity=linear.tolist(), root_angular_velocity=angular.tolist(),
                joint_positions=read(robot.get_dof_positions())[0].tolist(),
                joint_velocities=read(robot.get_dof_velocities())[0].tolist(),
                joint_position_targets=targets[np.argsort(order)].tolist(), action=last_action.tolist(),
                foot_positions=np.asarray(foot_positions).tolist(),
                foot_quaternions_wxyz=np.asarray(foot_quaternions).tolist(),
                foot_contact_forces=np.asarray(feet.get_net_contact_forces(dt=PHYSICS_DT)).tolist(),
                body_positions=np.asarray(body_positions).tolist(),
                body_quaternions_wxyz=np.asarray(body_quaternions).tolist(), command=list(map(float, command)),
                measured_base_velocity=[float(linear_b[0]), float(linear_b[1]), float(angular_b[2])], policy_calls=calls))

        def advance(command, seconds):
            nonlocal tick
            active = command is not None
            command = np.asarray(command if active else (0., 0., 0.), dtype=np.float32)
            for _ in range(round(seconds/PHYSICS_DT)):
                if active and tick % DECIMATION == 0:
                    policy_step(command)
                world.step(render=False)
                tick += 1
                if tick % DECIMATION == 0:
                    record(command)

        advance((0., 0., 0.), SETTLE_S)
        if a.mode != 'astra':
            advance(SCRIPTED[a.mode], a.seconds)
        else:
            assert a.clip in (*range(1, 49), 99, 100) and a.planner_spool
            from v2d_autonomous_policy import AutonomousPlanner, run_loop
            from v2d_g1_walk_score import THRESHOLDS

            def obj(props):
                return dict(type='object', properties=props, required=list(props), additionalProperties=False)

            def bounded(key):
                return {'type': 'number', 'minimum': COMMAND_LIMITS[key][0], 'maximum': COMMAND_LIMITS[key][1]}

            schema = obj(dict(
                request_id={'type': 'string'}, model={'type': 'string', 'enum': ['gpt-6-astra']},
                reasoning_effort={'type': 'string', 'enum': ['medium']}, rationale={'type': 'string'},
                steps=dict(type='array', minItems=1, maxItems=4, items=obj(dict(action=obj(dict(
                    skill={'type': 'string', 'enum': ['walk', 'stand', 'done']},
                    speed_m_s=bounded('speed_m_s'), lateral_m_s=bounded('lateral_m_s'),
                    yaw_rate_rad_s=bounded('yaw_rate_rad_s'),
                    duration_s={'type': 'number', 'minimum': .1, 'maximum': 5.})))))))
            row = next(r for r in json.loads((root/'motion_player/index.json').read_text())['samples']
                       if r['number'] == a.clip)
            task = dict(
                key=f'v2d_g1_clip{a.clip}_walking', clip_id=a.clip,
                instruction='Walk forward continuously on level ground, upright with alternating steps for at least '
                            '8 seconds and at least 1 metre forward displacement. Then finish.',
                source_identity=dict(sample_id=row['sample_id'], user_id=row['user_id']),
                scope='Free-base articulated Unitree G1 forward walking. No Gait3D query motion, source video fidelity '
                      'or source-persona evaluation.',
                allowed_skills={
                    'walk': 'Run the vetted closed-loop G1 policy at base-frame command (speed_m_s forward, lateral_m_s '
                            'left, yaw_rate_rad_s) for duration_s; measured contacts and state continue. The policy was '
                            'trained on forward speeds 0 to 1 m/s; negative speed_m_s is accepted but untrained.',
                    'stand': 'Run the same balance controller at zero command for duration_s.',
                    'done': 'Finish the episode without additional movement; never grants success.'},
                execution_contract='Choose velocities and durations yourself, up to 4 steps per plan, 3 decisions and '
                                   '6 actions total, 20 simulated seconds after initial settle. Each action lasts at '
                                   'most 5 seconds. No reference replay. The checker requires sustained measured '
                                   'locomotion; standing alone fails.',
                thresholds=THRESHOLDS)
            planner = AutonomousPlanner(a.planner_spool, task, schema, max_decisions=3)
            report.update(scope=task['scope'], clip=a.clip, source_identity=task['source_identity'],
                          source_persona='NOT_VALIDATED', designed_persona='N/A', source_reference_motion_used=False,
                          astra_decisions=planner.decisions)

            class Environment:
                def observe(self):
                    f = trace[-1]
                    return dict(time_s=f['t'], root_position=f['root_position'],
                                root_quaternion_wxyz=f['root_quaternion_wxyz'], root_linear_velocity=f['root_linear_velocity'],
                                command=f['command'], measured_base_velocity=f['measured_base_velocity'],
                                foot_positions=f['foot_positions'], foot_contact_forces=f['foot_contact_forces'],
                                joint_positions=f['joint_positions'], elapsed_task_s=f['t']-SETTLE_S,
                                remaining_sim_seconds=MAX_SIM_S-f['t'])

                def execute(self, action):
                    if action['skill'] == 'done':
                        return dict(status='success', finished=True)
                    error = command_error(action)
                    if error:
                        return dict(status='failed', reason=error)
                    if tick*PHYSICS_DT+action['duration_s'] > MAX_SIM_S:
                        return dict(status='failed', reason='Remaining simulation budget too small')
                    command = ((action['speed_m_s'], action['lateral_m_s'], action['yaw_rate_rad_s'])
                               if action['skill'] == 'walk' else (0., 0., 0.))
                    advance(command, action['duration_s'])
                    return dict(status='success',
                                reason='Bounded controller execution completed; semantic result is independently checked')

                def record(self, events):
                    report['autonomous_events'] = events
                    (a.out/'autonomous_events.json').write_text(json.dumps(events, indent=2))

            outcome = run_loop(Environment(), planner, max_actions=6, max_sim_seconds=20)
            report['autonomous_status'] = outcome['status']
        report['status'] = 'MEASURED_CONTROL_COMPLETED'
    except BaseException:
        report.update(status='FAIL', error=traceback.format_exc())
        print(report['error'], flush=True)
    finally:
        if planner is not None:
            planner.close(report['status'])
        (a.out/'trace.json').write_text(json.dumps(trace))
        (a.out/'verification.json').write_text(json.dumps(report, indent=2))
        app.close()


if __name__ == '__main__':
    main()
