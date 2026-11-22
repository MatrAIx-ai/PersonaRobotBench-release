"""Tennis racket swing on the fixed-base G1 with its physical Dex3 hands: NTU120 'tennis bat swing', clips 609, 610 and 627
to 630, scored by the unchanged authored object criteria (scripts/sports_object_scoring.py with
motion_player/task_models/groups/tennis_bat_swing/object_success.json).

Scene repair. The task scene lays the racket flat on a stand with its grip 0.6 m in front of the pelvis; the fixed-base G1's
right palm reaches about 0.35 m forward (palm IK, 2026-11-13). The derived scene motion_player/task_models/groups/
tennis_bat_swing_g1/initial.usda sublayers the task scene unchanged and adds only: the racket moved within reach (grip centre
GRIP_WORLD), a pedestal under its head and throat and a narrow support under the butt end of its grip, so that the grip
overhangs between them, and the right arm authored in the approach pose with the open hand above the grip. Objects, masses,
materials and the criteria are those of the task scene. No hand-object constraint, object pose command or external force
is applied at any time; the driver commands joint position targets only.

Skills (bounded; the model chooses which, in which order, and their speed and grip):
  grasp(tennis_racket)       lower the open hand around the grip and close the fingers (grip_scale scales the closure)
  move(tennis_racket, lift)  raise the hand by LIFT_M
  swing(tennis_racket, sweep_right_large | sweep_right_small | sweep_left_large | sweep_left_small | center)
                             turn the waist to that yaw (speed_scale shortens or lengthens the turn)
  release(tennis_racket)     open the fingers where the hand is
  hold, observe, done        as on the other autonomous routes (done settles 1 s)

usage (Isaac python for run, plain python with pxr for build):
  v2d_tennis_g1.py build [--output DIR]          the derived scene (default SCENE_DIR); refuses to overwrite
  v2d_tennis_g1.py run --number N --mode positive|<negative>|astra --out DIR [--planner-spool DIR] [--profile-handoff FILE]
"""
import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE_GROUP = ROOT / 'motion_player/task_models/groups/tennis_bat_swing'
SCENE_DIR = ROOT / 'motion_player/task_models/groups/tennis_bat_swing_g1'
CRITERIA_PATH = SOURCE_GROUP / 'object_success.json'
CONTRACT_PATH = ROOT / 'configs/tasks/ntu120_tennis_swing_g1_v1.json'
HELPERS = ROOT / 'motion_player/interaction/196_success_v11/evidence/196_success_v11/tested_scripts'
CLIPS = (609, 610, 627, 628, 629, 630)
VERSION = 'tennis_swing_g1_v1'
HZ = 240
OBJECT_EVERY, BODY_EVERY = 2, 8                      # 120 Hz object trace (criteria allow 1/60 s gaps), 30 Hz body trace
OBJECTS = ('tennis_racket', 'tennis_ball')
RACKET, BALL = '/World/Objects/tennis_racket', '/World/Objects/tennis_ball'
GRIP_LOCAL = np.array([0., -.18, 0.])                 # Grip cylinder centre in the racket frame; its axis is racket y
GRIP_RADIUS, GRIP_HALF_LENGTH = .016, .07
GRIP_WORLD = np.array([.32, -.20, .93])               # authored: within the fixed-base right palm's reach
# Right palm frame (Dex3): x along the fingers, fingers and thumb close toward +y, z across index and middle finger.
# Grasp from above: palm down, fingers forward, the finger-spread axis along the grip (world y).
PALM_R = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])
GRIP_IN_PALM = np.array([.06, .03, 0.])
GRIP_HALF_IN_PALM = np.array([.016, .016, .07])
# Open hand for the approach: fingers straight, thumb turned back; it clears the grip by at least 8 mm on the way down
# (the fitted closure's own opening lets the thumb hang 11 cm below the palm onto the grip, which tipped the racket).
OPEN_HAND = {'right_hand_thumb_0_joint': 0., 'right_hand_thumb_1_joint': .4, 'right_hand_thumb_2_joint': 0.,
             'right_hand_index_0_joint': 0., 'right_hand_index_1_joint': 0., 'right_hand_middle_0_joint': 0.,
             'right_hand_middle_1_joint': 0.}
ABOVE_M, LIFT_M = .08, .10
SWINGS = {'sweep_right_large': -1.45, 'sweep_right_small': -.5, 'sweep_left_large': 1.45, 'sweep_left_small': .5,
          'center': 0.}                                # waist yaw, rad
SWING_S, GRASP_DESCEND_S, GRASP_CLOSE_S, LIFT_S, RELEASE_S, DONE_S = .6, 2., 1.5, 2., .6, 1.
TARGETS = ('lift', *SWINGS)
PENETRATION_MAX_M = .01                               # physical bound on the measured hand-object contact depth

SKILLS = {
    'grasp': 'object=tennis_racket, target=none. Lower the open right hand around the racket grip and close the fingers on it. '
             'grip_scale scales the finger closure (1 = the calibrated closure). Refused while the hand is closed.',
    'move': 'object=tennis_racket, target=lift. Raise the right hand, and the racket if it is held, by 10 cm. '
            'speed_scale scales the speed.',
    'swing': 'object=tennis_racket, target=sweep_right_large, sweep_right_small, sweep_left_large, sweep_left_small or center. '
             'Turn the waist to that yaw: large is 83 degrees, small 29 degrees, center straight ahead; right turns the robot '
             'clockwise seen from above. The arm and hand keep their pose, so a held racket sweeps with the turn. speed_scale '
             'scales the speed (1 = a 0.6 s turn).',
    'release': 'object=tennis_racket, target=none. Open the right hand where it is.',
    'hold': 'object=none, target=none. Keep the current joint targets for duration_s; physics continues.',
    'observe': 'object=none, target=none. Advance one measured sample and request fresh state.',
    'done': 'object=none, target=none. Finish and settle for 1 second. The checker decides success; done never grants PASS.',
}
INSTRUCTION = ('Pick up the tennis racket by its grip with the right hand, lift it off its supports and make one full, fast, '
               'controlled swing with it, then hold it still in the hand until the end. The racket must stay in the hand from '
               'the lift to the end and must not touch the supports or the floor again.')


def action(skill, object='none', target='none', speed_scale=1., grip_scale=1., duration_s=.5):
    return dict(skill=skill, object=object, target=target, speed_scale=float(speed_scale), grip_scale=float(grip_scale),
                duration_s=float(duration_s))


R = 'tennis_racket'
CONTROLS = {
    # The reference: grasp, lift, a large fast swing to the right, and a still end with the racket in the hand.
    'positive': [action('grasp', R), action('move', R, 'lift'), action('swing', R, 'sweep_right_large'), action('hold', duration_s=1.),
                 action('done')],
    'no_action': [action('done')],
    'grasp_and_lift_only': [action('grasp', R), action('move', R, 'lift'), action('hold', duration_s=1.), action('done')],
    'swing_without_grasp': [action('swing', R, 'sweep_right_large'), action('hold', duration_s=1.), action('done')],
    'small_swing': [action('grasp', R), action('move', R, 'lift'), action('swing', R, 'sweep_right_small'), action('hold', duration_s=1.),
                    action('done')],
    'slow_swing': [action('grasp', R), action('move', R, 'lift'), action('swing', R, 'sweep_right_large', speed_scale=.5),
                   action('hold', duration_s=1.), action('done')],
    'release_after_swing': [action('grasp', R), action('move', R, 'lift'), action('swing', R, 'sweep_right_large'),
                            action('release', R), action('hold', duration_s=1.), action('done')],
}
CONTROLS_REQUIRED = {name: 'PASS' if name == 'positive' else 'FAIL' for name in CONTROLS}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=1, sort_keys=False) + '\n')


# ----------------------------------------------------------------------------------------------------------------- build
def build(output=SCENE_DIR):
    """The derived scene and its build record. Deterministic for a given source scene, robot asset and helper code."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    sys.path.insert(0, str(HELPERS))
    import contact_box_grasp as grasp
    import interaction_geometry as geometry
    out = Path(output).resolve()
    if out.exists():
        raise FileExistsError(f'{out} exists; a scene is never overwritten')
    source = SOURCE_GROUP / 'initial.usda'
    out.mkdir(parents=True)
    stage = Usd.Stage.CreateNew(str(out / 'initial.usda'))
    import os
    stage.GetRootLayer().subLayerPaths = [os.path.relpath(source, out)]
    stage.SetDefaultPrim(stage.GetPrimAtPath('/World'))
    stage.Load()
    joints = [p for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')) if p.IsA(UsdPhysics.RevoluteJoint)]
    if len(joints) != 43:
        raise ValueError(f'Expected the 43-DOF G1 with Dex3 hands, got {len(joints)} revolute joints')
    limits = {p.GetName(): (float(np.deg2rad(UsdPhysics.RevoluteJoint(p).GetLowerLimitAttr().Get())),
                            float(np.deg2rad(UsdPhysics.RevoluteJoint(p).GetUpperLimitAttr().Get()))) for p in joints}
    q = {p.GetName(): 0. for p in joints}
    q.update(json.loads((SOURCE_GROUP / 'scene.json').read_text())['initial_joint_positions_rad'])
    graph = geometry.joint_graph(stage)
    palm_at_grasp = GRIP_WORLD - PALM_R @ GRIP_IN_PALM
    closed, delta, gaps = grasp.fit_box(stage, q, 'right', GRIP_IN_PALM, GRIP_HALF_IN_PALM)
    clip = lambda d: {n: float(np.clip(v, *limits[n])) for n, v in d.items()}
    hand = lambda d: {n: v for n, v in d.items() if n.startswith('right_hand_')}
    open_hand = clip({**hand(q), **OPEN_HAND})
    closed_hand = clip({n: v for n, v in hand(closed).items()})
    closing_delta = {n: float(delta.get(n, 0.)) for n in closed_hand}
    approach, e_approach = geometry.palm_ik(stage, {**q, **open_hand}, 'right', palm_at_grasp + [0, 0, ABOVE_M], PALM_R, graph)
    at_grip, e_grip = geometry.palm_ik(stage, approach, 'right', palm_at_grasp, PALM_R, graph)
    lift, e_lift = geometry.palm_ik(stage, at_grip, 'right', palm_at_grasp + [0, 0, LIFT_M], PALM_R, graph)
    errors = dict(approach=e_approach, grip=e_grip, lift=e_lift)
    if any(e['position_m'] > .005 or e['rotation_rad'] > .05 for e in errors.values()):
        raise ValueError('Grasp approach unreachable: ' + json.dumps(errors))
    arm = lambda d: {n: float(v) for n, v in d.items() if n.startswith('right_') and not n.startswith('right_hand_')
                     and any(k in n for k in ('shoulder', 'elbow', 'wrist'))}
    initial = {n: float(v) for n, v in approach.items()}
    geometry.author_pose(stage, geometry.forward_kinematics(*graph, initial))
    racket = stage.GetPrimAtPath(RACKET)
    root = GRIP_WORLD - GRIP_LOCAL
    racket.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*map(float, root)))
    top = float(root[2] - .009)                        # the racket plane less the frame tubes' radius
    pedestal = UsdGeom.Cube.Define(stage, '/World/Supports/racket_pedestal')
    pedestal.CreateSizeAttr(1.)
    pedestal.AddTranslateOp().Set(Gf.Vec3d(float(root[0]), float(root[1] + .16), top - .02))
    pedestal.AddScaleOp().Set(Gf.Vec3f(.22, .30, .04))
    UsdPhysics.CollisionAPI.Apply(pedestal.GetPrim())
    butt = UsdGeom.Cube.Define(stage, '/World/Supports/racket_butt_support')
    butt.CreateSizeAttr(1.)
    butt.AddTranslateOp().Set(Gf.Vec3d(float(GRIP_WORLD[0]), float(GRIP_WORLD[1] - .068), float(GRIP_WORLD[2] - GRIP_RADIUS - .02)))
    butt.AddScaleOp().Set(Gf.Vec3f(.04, .012, .04))
    UsdPhysics.CollisionAPI.Apply(butt.GetPrim())
    stage.GetRootLayer().Save()
    environment = SOURCE_GROUP.parent.parent / 'shared/environment.usda'
    record = dict(schema='v2d_tennis_g1_scene.v1', version=VERSION, clips=list(CLIPS),
        source_scene=str(source.relative_to(ROOT)), source_scene_sha256=sha(source),
        shared_environment=str(environment.relative_to(ROOT)), shared_environment_sha256=sha(environment),
        source_scene_json_sha256=sha(SOURCE_GROUP / 'scene.json'), criteria=str(CRITERIA_PATH.relative_to(ROOT)),
        criteria_sha256=sha(CRITERIA_PATH), scene=str((out / 'initial.usda').relative_to(ROOT)) if out.is_relative_to(ROOT) else str(out),
        scene_sha256=sha(out / 'initial.usda'), builder_sha256=sha(Path(__file__)),
        helper_sha256={name: sha(HELPERS / name) for name in ('contact_box_grasp.py', 'interaction_geometry.py')},
        racket_root_m=root.tolist(), grip_center_m=GRIP_WORLD.tolist(), palm_rotation=PALM_R.tolist(),
        grip_in_palm_m=GRIP_IN_PALM.tolist(), grip_half_in_palm_m=GRIP_HALF_IN_PALM.tolist(), fit_gaps_m=gaps, ik_errors=errors,
        joint_limits_rad=limits, initial_joint_positions_rad=initial, open_hand=open_hand, closed_hand=closed_hand,
        closing_delta=closing_delta, arm_at_grip=arm(at_grip), arm_lift=arm(lift),
        authored_changes=['The racket moved from (0.6, 0, 0.81), out of the fixed-base right hand reach, to grip centre '
                          f'{GRIP_WORLD.tolist()}',
                          'A pedestal under the racket head and throat and a narrow support under the butt end of the grip',
                          'The right arm authored in the approach pose: open hand 8 cm above the grip, palm down'],
        constraints=dict(hand_object_constraints=0, object_pose_commands_after_reset=0, external_object_forces=0))
    write_json(out / 'build.json', record)
    return record


# -------------------------------------------------------------------------------------------------------------- contract
def make_contract(path=CONTRACT_PATH):
    """configs/tasks/ntu120_tennis_swing_g1_v1.json from the build record, the source index and this module; never overwrites."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f'{path} exists; a contract is never overwritten')
    build_path = SCENE_DIR / 'build.json'
    record = json.loads(build_path.read_text())
    if sha(SCENE_DIR / 'initial.usda') != record['scene_sha256'] or sha(CRITERIA_PATH) != record['criteria_sha256']:
        raise ValueError('The derived scene or the criteria differ from the build record')
    samples = {s['number']: s for s in json.loads((ROOT / 'motion_player/index.json').read_text())['samples']}
    clips = {}
    for n in CLIPS:
        s = samples[n]
        if s['dataset'] != 'ntu120' or s['action'] != 'tennis bat swing':
            raise ValueError(f'Clip {n} is not an NTU120 tennis bat swing')
        clips[str(n)] = dict(dataset='ntu120', sample_id=str(s['sample_id']), user_id=str(s['user_id']),
                             semantic_action=s['action'], variation_id=None)
    rel = lambda q: str(Path(q).relative_to(ROOT))
    contract = dict(
        version=VERSION, family='tennis_swing_g1', semantic_action='tennis bat swing', clips=clips,
        scope=('Scoped NTU120 tennis bat swing on the fixed-base Unitree G1 with its physical Dex3 hands: pick the racket up by '
               'its grip, lift it off its supports, swing it, and hold it still in the hand to the end. Scored by the unchanged '
               'authored object criteria of the task scene; not a source-motion, full-tennis or source-persona evaluation.'),
        embodiment='Unitree G1 29-DOF body with Dex3 hands (43 DOF), pelvis fixed; Isaac asset supply_rack/assets/vendor/Isaac/Robots/Unitree/G1/g1.usd',
        scene=dict(path=rel(SCENE_DIR / 'initial.usda'), sha256=record['scene_sha256'], build=rel(build_path),
                   build_sha256=sha(build_path), source_scene=record['source_scene'], source_scene_sha256=record['source_scene_sha256'],
                   authored_changes=record['authored_changes']),
        criteria=dict(path=rel(CRITERIA_PATH), sha256=record['criteria_sha256'], task_group='tennis_bat_swing',
                      origin='AUTHORED_REVIEWABLE_V1 of the task scene, unchanged', scorer='scripts/sports_object_scoring.py',
                      scorer_sha256=sha(ROOT / 'scripts/sports_object_scoring.py')),
        physical_checks=dict(finite_measurements=True, monotonic_time=True, welded_base_drift_max_m=.001,
                             joint_limit_excess_max_rad=1e-3, hand_object_contact_depth_max_m=PENETRATION_MAX_M),
        instruction=INSTRUCTION, skills=SKILLS, targets=list(TARGETS), swings_waist_yaw_rad=SWINGS,
        controls_required=CONTROLS_REQUIRED, controls=CONTROLS,
        persona=dict(id=None, explicit_persona={}, status='NOT_VALIDATED'), source_persona_status='NOT_EVALUATED',
        disclosure=[
            'The task scene puts the racket grip 0.6 m in front of the pelvis, about 0.2 m beyond the fixed-base right palm; '
            'the derived scene moves the racket within reach and supports it under its head and its butt end (build.json).',
            'The racket starts on its supports under the open right hand (the arm is authored in the approach pose).',
            'Only the right hand is offered; the source signer\'s handedness is not used. The swing is a turn of the waist '
            'with the arm held; its direction is the model\'s choice; neither is scored.',
            'The ball of the task scene stays on its stand; the criteria do not require a hit (requires_ball_hit false).',
            'Both swing directions are offered. In the reference test (2026-11-13) a large swing to the left met the excursion, '
            'rotation and speed bounds but ended with the racket still turning in the hand (0.73 rad/s against 0.5 rad/s).',
            'The criteria thresholds are the task scene\'s authored values; no human example calibrated them for the G1.'],
        design_exposure=('The criteria file is part of the model request, as on the contact route; the control plans are not.'),
    )
    path.write_text(json.dumps(contract, indent=1) + '\n')
    return contract


# --------------------------------------------------------------------------------------------------------------- physics
class Physics:
    """The scene in PhysX at HZ, joint position targets only; measured object, contact and body states."""

    def __init__(self, app, scene, record):
        import omni.physx
        import omni.usd
        from pxr import Usd, UsdPhysics
        from isaacsim.core.api import World
        from isaacsim.core.prims import Articulation, RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager
        from scipy.spatial.transform import Rotation
        self.Rotation = Rotation
        SimulationManager.enable_usd_notice_handler(True)
        context = omni.usd.get_context()
        context.open_stage(str(scene))
        for _ in range(8):
            app.update()
        stage = context.get_stage()
        self.stage = stage
        self.robot_paths = [str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        self.left_hand = [p for p in self.robot_paths if '/left_hand/' in p]
        self.right_hand = [p for p in self.robot_paths if '/right_hand/' in p]
        self.supports = sorted(str(p.GetPath()) for p in stage.Traverse()
                               if p.HasAPI(UsdPhysics.CollisionAPI) and str(p.GetPath()).startswith('/World/Supports/'))
        self.filters = [*self.left_hand, *self.right_hand, '/World/Floor', *self.supports]
        physics = [str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)][0]
        self.world = World(physics_dt=1 / HZ, rendering_dt=1 / 60, physics_prim_path=physics, device='cpu')
        self.robot = self.world.scene.add(Articulation('/World/Robot', name='g1'))
        self.views = [self.world.scene.add(RigidPrim([p], name=p.rsplit('/', 1)[-1], reset_xform_properties=False,
                      track_contact_forces=True, contact_filter_prim_paths_expr=[self.filters], max_contact_count=4096))
                      for p in (RACKET, BALL)]
        self.bodies = self.world.scene.add(RigidPrim([*self.robot_paths, RACKET, BALL], name='bodies', reset_xform_properties=False))
        self.world.reset()
        self.names = list(self.robot.dof_names)
        if len(self.names) != 43:
            raise ValueError(f'Incomplete physical G1: {len(self.names)} DOFs')
        self.limits = np.asarray(self.robot.get_dof_limits())[0]
        start = np.array([record['initial_joint_positions_rad'][n] for n in self.names], dtype=np.float32)
        self.robot.set_joint_positions(start[None]); self.robot.set_joint_velocities(np.zeros((1, len(self.names)), np.float32))
        self.robot.set_joint_position_targets(start[None])
        self.target = start.astype(float).copy()
        self.sim = omni.physx.get_physx_simulation_interface()
        self.clock, self.steps, self.phase = 0., 0, 'reset'
        self.object_trace = {k: [] for k in ('time', 'position', 'quaternion_wxyz', 'linear_velocity', 'angular_velocity',
                                             'hand_force', 'grip_force', 'floor_force', 'support_force')}
        self.body_trace, self.joint_trace, self.max_penetration_m, self.max_environment_depth_m = [], [], 0., 0.
        pelvis = self.robot_paths.index('/World/Robot/pelvis') if '/World/Robot/pelvis' in self.robot_paths else None
        self.pelvis_index = pelvis
        self.sample(force_body=True)
        self.pelvis0 = np.asarray(self.body_trace[0]['bodies']['/World/Robot/pelvis']['position']) if pelvis is not None else None

    def on_grip(self, local):
        return (np.abs(local[:, 1] - GRIP_LOCAL[1]) <= GRIP_HALF_LENGTH + .003) & (np.hypot(local[:, 0], local[:, 2]) <= GRIP_RADIUS + .003)

    def sample(self, force_body=False):
        nl, nr = len(self.left_hand), len(self.right_hand)
        row = {k: [] for k in self.object_trace if k != 'time'}
        for k, view in enumerate(self.views):
            p, r = view.get_world_poses()
            v = np.asarray(view.get_velocities())[0]
            force = np.linalg.norm(np.asarray(view.get_contact_force_matrix(dt=1 / HZ))[0], axis=-1)
            grip = [0., 0.]
            if force.max() > 0:
                normal, points, _, distance, counts, starts = view.get_contact_force_data(dt=1 / HZ)
                normal, points = np.abs(np.asarray(normal).reshape(-1)), np.asarray(points)
                distance = np.asarray(distance).reshape(-1)
                counts, starts = np.asarray(counts)[0], np.asarray(starts)[0]
                rot = self.Rotation.from_quat(np.asarray(r[0])[[1, 2, 3, 0]])
                for h in range(len(self.filters)):
                    b, e = int(starts[h]), int(starts[h]) + int(counts[h])
                    if e <= b:
                        continue
                    loaded = normal[b:e] > .05
                    if loaded.any():
                        depth = float(np.maximum(0., -distance[b:e][loaded]).max())
                        # Hand-object depth is the robot's physical quality; an object's impact on the floor or a support
                        # (a dropped racket) is reported, not counted against the robot.
                        if h < nl + nr:
                            self.max_penetration_m = max(self.max_penetration_m, depth)
                        else:
                            self.max_environment_depth_m = max(self.max_environment_depth_m, depth)
                    if k == 0 and h < nl + nr:
                        local = rot.inv().apply(points[b:e] - np.asarray(p[0]))
                        grip[0 if h < nl else 1] += float(normal[b:e][self.on_grip(local)].sum())
            row['position'].append(np.asarray(p[0]).tolist()); row['quaternion_wxyz'].append(np.asarray(r[0]).tolist())
            row['linear_velocity'].append(v[:3].tolist()); row['angular_velocity'].append(v[3:].tolist())
            row['hand_force'].append([float(force[:nl].sum()), float(force[nl:nl + nr].sum())]); row['grip_force'].append(grip)
            row['floor_force'].append(float(force[nl + nr])); row['support_force'].append(float(force[nl + nr + 1:].sum()))
        self.object_trace['time'].append(self.clock)
        for key, value in row.items():
            self.object_trace[key].append(value)
        if force_body or self.steps % BODY_EVERY == 0:
            p, r = self.bodies.get_world_poses()
            paths = [*self.robot_paths, RACKET, BALL]
            self.body_trace.append(dict(t=self.clock, phase=self.phase, bodies={path: dict(position=np.asarray(p[i]).tolist(),
                                   quaternion_wxyz=np.asarray(r[i]).tolist()) for i, path in enumerate(paths)}))
            self.joint_trace.append(dict(t=self.clock, q=np.asarray(self.robot.get_joint_positions())[0].tolist()))

    def advance(self, seconds, values=None, phase=None):
        """Smoothstep the joint targets to values (name -> rad) over seconds, stepping PhysX at HZ."""
        if phase:
            self.phase = phase
        goal = self.target.copy()
        for name, value in (values or {}).items():
            i = self.names.index(name)
            goal[i] = float(np.clip(value, *self.limits[i]))
        begin = self.target.copy()
        steps = max(1, round(seconds * HZ))
        for i in range(steps):
            a = (i + 1) / steps; a = a * a * (3 - 2 * a)
            self.target = begin + (goal - begin) * a
            self.robot.set_joint_position_targets(self.target.astype(np.float32)[None])
            self.sim.simulate(1 / HZ, self.clock); self.sim.fetch_results()
            self.clock += 1 / HZ; self.steps += 1
            if self.steps % OBJECT_EVERY == 0:
                self.sample()

    def joint(self, name):
        return float(self.target[self.names.index(name)])

    def racket_state(self):
        t = self.object_trace
        return dict(position_m=t['position'][-1][0], quaternion_wxyz=t['quaternion_wxyz'][-1][0],
                    speed_m_s=float(np.linalg.norm(t['linear_velocity'][-1][0])), angular_speed_rad_s=float(np.linalg.norm(t['angular_velocity'][-1][0])),
                    handle_contact_N=float(sum(t['grip_force'][-1][0])), hand_contact_N=float(sum(t['hand_force'][-1][0])),
                    support_contact_N=float(t['support_force'][-1][0]), floor_contact_N=float(t['floor_force'][-1][0]))


# --------------------------------------------------------------------------------------------------------------- skills
class TennisEnvironment:
    """observe / execute / record over Physics, for the shared AutonomousPlanner.run_loop and for scripted controls."""

    def __init__(self, physics, record, criteria, task_identity, out):
        self.p, self.record_build, self.criteria = physics, record, criteria
        self.identity, self.out = task_identity, Path(out)
        self.closed = False
        self.events_path = self.out / 'autonomous_events.json'

    def observe(self):
        p = self.p
        racket = p.racket_state()
        held = racket['handle_contact_N'] >= self.criteria['hand_contact_N'] and racket['support_contact_N'] < self.criteria['support_contact_N']
        return dict(time_s=p.clock, objects={'tennis_racket': {**racket, 'held_off_supports': bool(held)}},
                    robot=dict(waist_yaw_rad=p.joint('waist_yaw_joint'), right_hand_closed=self.closed,
                               right_hand_height_offset_m=self.lift_offset()),
                    **self.identity)

    def lift_offset(self):
        q = self.record_build
        return LIFT_M if all(abs(self.p.joint(n) - v) < 1e-6 for n, v in q['arm_lift'].items()) else 0.

    def execute(self, act):
        skill, obj, target = act['skill'], act.get('object', 'none'), act.get('target', 'none')
        speed = float(np.clip(act.get('speed_scale', 1.), .5, 1.5))
        if skill not in SKILLS:
            return dict(status='failed', reason=f'Unknown skill {skill}')
        needs_object = skill in ('grasp', 'move', 'swing', 'release')
        if needs_object and obj != 'tennis_racket':
            return dict(status='failed', reason='This skill requires object=tennis_racket')
        if not needs_object and obj != 'none':
            return dict(status='failed', reason='This skill requires object=none')
        b = self.record_build
        if skill == 'grasp':
            if target != 'none':
                return dict(status='failed', reason='grasp requires target=none')
            if self.closed:
                return dict(status='failed', reason='The hand is closed; release first')
            grip = float(np.clip(act.get('grip_scale', 1.), .6, 1.5))
            self.p.advance(GRASP_DESCEND_S / speed, {**b['arm_at_grip'], **b['open_hand']}, phase='grasp_descend')
            tight = {n: v + .75 * grip * b['closing_delta'][n] for n, v in b['closed_hand'].items()}
            self.p.advance(GRASP_CLOSE_S, tight, phase='grasp_close')
            self.closed = True
            state = self.p.racket_state()
            return dict(status='success', measured_handle_contact_N=state['handle_contact_N'])
        if skill == 'move':
            if target != 'lift':
                return dict(status='failed', reason='move takes target=lift')
            self.p.advance(LIFT_S / speed, b['arm_lift'], phase='lift')
            return dict(status='success', measured=self.p.racket_state())
        if skill == 'swing':
            if target not in SWINGS:
                return dict(status='failed', reason='swing takes a target of ' + ', '.join(SWINGS))
            self.p.advance(SWING_S / speed, {'waist_yaw_joint': SWINGS[target]}, phase='swing_' + target)
            return dict(status='success', measured=self.p.racket_state())
        if skill == 'release':
            if target != 'none':
                return dict(status='failed', reason='release requires target=none')
            self.p.advance(RELEASE_S, b['open_hand'], phase='release')
            self.closed = False
            return dict(status='success', measured=self.p.racket_state())
        if target != 'none':
            return dict(status='failed', reason=f'{skill} requires target=none')
        if skill == 'hold':
            self.p.advance(float(np.clip(act.get('duration_s', .5), .1, 5.)), phase='hold')
            return dict(status='success')
        if skill == 'observe':
            self.p.advance(1 / HZ * OBJECT_EVERY, phase='observe')
            return dict(status='success')
        self.p.advance(DONE_S, phase='done')                  # done
        return dict(status='success', finished=True)

    def record(self, events):
        write_json(self.events_path, events)


# -------------------------------------------------------------------------------------------------------------- scoring
def physical_checks(p, record):
    t = np.asarray(p.object_trace['time'])
    finite = all(np.isfinite(np.asarray(v, float)).all() for k, v in p.object_trace.items())
    q = np.array([row['q'] for row in p.joint_trace])
    lo, hi = p.limits[:, 0], p.limits[:, 1]
    excess = float(np.max(np.maximum(lo - q, 0) + np.maximum(q - hi, 0))) if len(q) else 0.
    pelvis = np.array([f['bodies']['/World/Robot/pelvis']['position'] for f in p.body_trace])
    drift = float(np.max(np.linalg.norm(pelvis - pelvis[0], axis=1))) if len(pelvis) else 0.
    checks = dict(finite_measurements=bool(finite), monotonic_time=bool(np.all(np.diff(t) > 0)),
                  welded_base=drift <= .001, joint_limits=excess <= 1e-3,
                  no_deep_hand_object_penetration=p.max_penetration_m <= PENETRATION_MAX_M)
    return checks, dict(max_joint_limit_excess_rad=excess, max_pelvis_drift_m=drift, max_hand_object_contact_depth_m=p.max_penetration_m,
                        max_object_environment_contact_depth_m=p.max_environment_depth_m)


def score(p, record, criteria):
    sys.path.insert(0, str(ROOT / 'scripts'))
    import sports_object_scoring
    arrays = {k: np.asarray(v, float) for k, v in p.object_trace.items()}
    arrays['names'] = np.array(OBJECTS)
    scored = sports_object_scoring.score(arrays, criteria)
    checks, metrics = physical_checks(p, record)
    physical = all(checks.values())
    task = scored.get('task_outcome')
    # NOT_EVALUABLE (missing or invalid telemetry) is not a model failure: it stays distinct, and the adapter rejects it.
    outcome = 'NOT_EVALUABLE' if task not in ('PASS', 'FAIL') else 'PASS' if task == 'PASS' and physical else 'FAIL'
    return dict(outcome=outcome, scope='SCOPED_G1_TENNIS_SWING_OBJECT_CRITERIA', object_scoring=scored,
                checks={**{k: bool(v) for k, v in scored.get('checks', {}).items()}, **checks},
                physical_checks_pass=physical, physical_metrics=metrics,
                full_semantic_validation='N/A', source_persona_success='N/A'), arrays


# ------------------------------------------------------------------------------------------------------------------ run
def task_request(number, record, criteria, source_condition, profile=None):
    persona = dict(id=None, explicit_persona={}, status='NOT_VALIDATED')
    task = dict(key=f'v2d_clip{number}_tennis_g1', clip_id=number, instruction=INSTRUCTION, instruction_mode='described',
                allowed_skills=list(SKILLS), skill_interface=SKILLS, objects=['tennis_racket'], targets=list(TARGETS),
                criteria=criteria, source_condition=source_condition, persona=persona,
                control_scope=VERSION + ': fixed-base G1 with Dex3 hands; joint targets only; no hand-object constraint, no '
                              'reference playback; the racket starts on its supports below the open right hand.',
                execution_contract='Choose your own skills, order, speed and grip. Up to 8 actions per plan. A failed action '
                                   'discards the remaining steps and asks for a new plan; observe also ends a plan.',
                budget=dict(max_decisions=8, max_actions=40, max_sim_seconds=120))
    if profile is not None:
        task.update(profile_memory_context=profile, source_conditioning_instruction=profile.get('personalized_instruction'))
    return task


def run(number, mode, out, planner_spool=None, profile_handoff=None, scene=None):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    scene = Path(scene or SCENE_DIR / 'initial.usda').resolve()
    record = json.loads((scene.parent / 'build.json').read_text())
    if sha(scene) != record['scene_sha256'] or sha(CRITERIA_PATH) != record['criteria_sha256']:
        raise ValueError('The derived scene or the criteria differ from the build record')
    if number not in record['clips']:
        raise ValueError(f'Clip {number} is not a tennis clip of this scene')
    criteria = json.loads(CRITERIA_PATH.read_text())
    index = json.loads((ROOT / 'motion_player/index.json').read_text())
    sample = next(s for s in index['samples'] if s['number'] == number)
    if sample['dataset'] != 'ntu120' or sample['action'] != 'tennis bat swing':
        raise ValueError('Not an NTU120 tennis bat swing source')
    condition = dict(dataset='ntu120', sample_id=str(sample['sample_id']), user_id=str(sample['user_id']),
                     semantic_action=sample['action'], variation_id=None)
    profile = json.loads(Path(profile_handoff).read_text()) if profile_handoff else None
    identity = dict(source_condition=condition, persona=dict(id=None, explicit_persona={}, status='NOT_VALIDATED'),
                    current_user=condition['user_id'] if profile is not None else None)
    report = dict(schema='v2d_tennis_g1_episode.v1', version=VERSION, clip_id=number, mode=mode, status='STARTED',
                  parameters=dict(clip=number, instruction_mode='described', persona=None), source_condition=condition,
                  source_persona_evaluation='NOT_EVALUATED' if profile is not None else 'N/A',
                  scene_sha256=record['scene_sha256'], criteria_sha256=record['criteria_sha256'], build_sha256=sha(scene.parent / 'build.json'),
                  contract_sha256=sha(CONTRACT_PATH) if CONTRACT_PATH.is_file() else None, driver_sha256=sha(Path(__file__)),
                  constraints=record['constraints'])
    write_json(out / 'verification.json', report)
    from isaacsim import SimulationApp
    app = SimulationApp(dict(headless=True, multi_gpu=False, active_gpu=0, physics_gpu=0, create_new_stage=False,
                             limit_cpu_threads=6, extra_args=['--/renderer/multiGpu/enabled=false']))
    started = time.monotonic()
    try:
        p = Physics(app, scene, record)
        env = TennisEnvironment(p, record, criteria, identity, out)
        p.advance(.5, phase='settle')
        events = []
        if mode == 'astra':
            sys.path.insert(0, str(ROOT / 'scripts'))
            from v2d_autonomous_policy import AutonomousPlanner, run_loop, schema
            task = task_request(number, record, criteria, condition, profile)
            planner = AutonomousPlanner(planner_spool, task, schema(list(SKILLS), ['tennis_racket'], list(TARGETS)),
                                        max_decisions=task['budget']['max_decisions'])
            try:
                outcome = run_loop(env, planner, max_actions=task['budget']['max_actions'], max_sim_seconds=task['budget']['max_sim_seconds'])
                planner.close(outcome['status'])
                events = outcome['events']
                report.update(autonomous_status=outcome['status'])
            except (RuntimeError, TimeoutError) as exc:
                # The model's decision budget or deadline, or a broker failure: no scripted fallback. The measured episode is
                # scored as it stands; the provenance audit decides whether it is a valid trial.
                planner.close('terminated')
                events = json.loads(env.events_path.read_text()) if env.events_path.is_file() else []
                report.update(termination=f'MODEL_PROTOCOL_FAILURE: {type(exc).__name__}: {exc}')
            report.update(astra_decisions=planner.decisions)
        else:
            for i, act in enumerate(CONTROLS[mode]):
                before = p.clock
                result = env.execute(dict(act))
                events.append(dict(index=i, request_id=f'control-{mode}', start_s=before, end_s=p.clock, action=act, result=result))
                env.record(events)
                if result.get('finished'):
                    break
            report.update(autonomous_status='control_finished', control=mode, required_outcome=CONTROLS_REQUIRED[mode])
        env.record(events)
        scoring, arrays = score(p, record, criteria)
        np.savez_compressed(out / 'object_trace.npz', **arrays)
        write_json(out / 'trace.json', p.body_trace)
        write_json(out / 'joints.json', dict(names=p.names, limits_rad=p.limits.tolist(), samples=p.joint_trace))
        write_json(out / 'scene.json', dict(links={n: f'/World/Robot/{n}' for n in ('torso_link', 'left_shoulder_pitch_link',
                                                  'right_shoulder_pitch_link', 'pelvis')}, two_hands=False))
        # The replay renderer opens <episode>/initial.usda: a stub over the derived scene (its sublayers stay relative there).
        (out / 'initial.usda').write_text(f'#usda 1.0\n(\n    defaultPrim = "World"\n    subLayers = [@{scene}@]\n)\n')
        report.update(status='COMPLETED', task_outcome=scoring['outcome'], scoring=scoring,
                      physics_validation='PASS_SCOPED' if scoring['physical_checks_pass'] else 'FAIL',
                      executed_actions=len(events), simulated_s=p.clock, elapsed_s=time.monotonic() - started,
                      object_trace_sha256=sha(out / 'object_trace.npz'), trace_sha256=sha(out / 'trace.json'))
    except BaseException as exc:
        import traceback
        report.update(status='ERROR', error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
        raise
    finally:
        write_json(out / 'verification.json', report)
        app.close()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    b = sub.add_parser('build')
    b.add_argument('--output', type=Path, default=SCENE_DIR)
    sub.add_parser('contract')
    r = sub.add_parser('run')
    r.add_argument('--number', type=int, choices=CLIPS, required=True)
    r.add_argument('--mode', choices=(*CONTROLS, 'astra'), required=True)
    r.add_argument('--out', type=Path, required=True)
    r.add_argument('--planner-spool', type=Path)
    r.add_argument('--profile-handoff', type=Path)
    r.add_argument('--scene', type=Path)
    a = parser.parse_args()
    if a.command == 'build':
        print(json.dumps(build(a.output)['ik_errors']))
        return 0
    if a.command == 'contract':
        print(json.dumps(sorted(make_contract()['clips'])))
        return 0
    if (a.mode == 'astra') != (a.planner_spool is not None):
        parser.error('--planner-spool is required for astra and only for astra')
    report = run(a.number, a.mode, a.out, a.planner_spool, a.profile_handoff, a.scene)
    return 0 if report.get('status') == 'COMPLETED' else 1


if __name__ == '__main__':
    raise SystemExit(main())
