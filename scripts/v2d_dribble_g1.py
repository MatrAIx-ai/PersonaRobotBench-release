"""Bounce a basketball (dribble) with the physical Dex3 right hand of the fixed-base G1: NTU120 'bounce ball', clips 608 and
623 to 626, scored by the unchanged authored object criteria (scripts/sports_object_scoring.py with
motion_player/task_models/groups/bounce_ball/object_success.json).

Scene repair. The derived scene motion_player/task_models/groups/bounce_ball_g1/initial.usda sublayers the task scene
unchanged and adds only:
  - the floor's own physics material: a copy of /World/Friction (every coefficient as authored) whose restitution combine
    mode is max. The task scene binds the ball to /World/BallMaterial (restitution 0.78) and the floor to /World/Friction
    (0.05); PhysX averages the two by default, 0.415 (measured 0.413 at 4 to 5.4 m/s), so the ball rises to 17 % of its drop
    height, and even a ball thrown down at 4.5 m/s from 0.6 m rises only to a centre height of 0.37 m, far below the lowest
    point the fixed-base hand reaches (0.72 m palm, 0.58 m ball centre). With max, the ball's own 0.78 governs the bounce
    (measured 0.785). B07's floor variant (scripts/adapt_v2d_sports_floor_contact.py) makes the same change;
  - the task scene's stand moved 1.5 m to the robot's left: the ball no longer starts on it and its tray lies in the
    dribble path;
  - the ball at rest just under the right hand's fingertips in front of the right leg, at the moment it is released (as if
    handed over): from the first physics step it falls unless the hand acts;
  - the robot's waist pitched forward 0.50 rad and the right arm palm down above the ball, the hand curled so that the thumb
    tip and the index and middle fingertips touch the ball's top together (a tripod: their contact recentres the ball).
Masses, materials, the ball and the criteria are those of the task scene. No hand-object constraint, object pose command or
external force at any time; the driver commands joint position and velocity targets only.

Skills (bounded; the model chooses which, how many, their order and strength):
  dribble(basketball)   meet the ball at the top of its bounce under the right hand (at once if it is there) and push it
                        down; speed_scale scales the push (1 = up to 3.8 m/s at release, as far as the hand's reach allows)
  hold, observe, done   as on the other autonomous routes (done settles 1 s)

usage (Isaac python for run, plain python with pxr for build):
  v2d_dribble_g1.py build [--output DIR]          the derived scene (default SCENE_DIR); refuses to overwrite
  v2d_dribble_g1.py run --number N --mode positive|<negative>|astra --out DIR [--planner-spool DIR] [--profile-handoff FILE]
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE_GROUP = ROOT / 'motion_player/task_models/groups/bounce_ball'
SCENE_DIR = ROOT / 'motion_player/task_models/groups/bounce_ball_g1'
CRITERIA_PATH = SOURCE_GROUP / 'object_success.json'
CONTRACT_PATH = ROOT / 'configs/tasks/ntu120_bounce_ball_g1_v1.json'
HELPERS = ROOT / 'motion_player/interaction/196_success_v11/evidence/196_success_v11/tested_scripts'
CLIPS = (608, 623, 624, 625, 626)
VERSION = 'bounce_ball_g1_v1'
HZ = 240
BODY_EVERY = 4                      # 60 Hz body trace for the replay; the object trace has every step (an impact lasts one)
OBJECTS = ('basketball',)
BALL, STAND = '/World/Objects/basketball', '/World/Supports/equipment_stand'
PALM = '/World/Robot/right_hand/right_hand_palm_link'
R_BALL, G = .105, 9.81
# Right palm frame (Dex3): x along the fingers, y the closing direction (the palm face), z across the fingers.
PALM_DOWN = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])
WAIST_PITCH = .50                   # inside the 0.52 rad limit: a joint held at its limit is pushed off it
LIMIT_MARGIN = .03
XS = np.round(np.arange(.26, .4201, .04), 3)
YS = np.round(np.arange(-.30, -.1399, .04), 3)
ZS = np.round(np.arange(1.08, .6699, -.02), 3)
ARM = ('right_shoulder_pitch_joint', 'right_shoulder_roll_joint', 'right_shoulder_yaw_joint', 'right_elbow_joint',
       'right_wrist_roll_joint', 'right_wrist_pitch_joint', 'right_wrist_yaw_joint')
HOME_PALM, Z_START = (.30, -.22), 1.04
PALM_X, PALM_Y = (.30, .42), (-.30, -.14)    # the palm box the driver uses (the x = 0.26 columns switch IK branch)
START_GAP_M = .003
STAND_MOVED_TO = (.6, 1.5, .78)
ACCEL, BRAKE, RAMP_S = 40., 60., .03          # push: downward acceleration ramped over RAMP_S; brake to a stop
V_NOMINAL = 3.8                               # release speed at speed_scale 1, where the hand's reach allows
K_LAT, BIAS = 5., np.array([.022, .007])      # measured on this hand (probe, 2026-11-13): see plan_lateral
T_RETURN, V_LAT_MAX, REL_MAX = .6, .15, .02
TRACK_STEP_M = .0015                          # horizontal palm step per physics step (0.36 m/s)
WAIT_MAX_S, REACH_MARGIN_M = 2., .005
PENETRATION_MAX_M = .01

SKILLS = {
    'dribble': 'object=basketball, target=none. Meet the ball at the top of its bounce under the right hand (at once if it is '
               'there; otherwise wait up to 2 s for it to come back) and push it down onto the floor. speed_scale scales the '
               'push (1 = a release of up to 3.8 m/s, as far as the hand can still travel down; 0.5 to 1.5). Refused if the '
               'ball is out of the hand\'s reach.',
    'hold': 'object=none, target=none. Keep the current joint targets for duration_s; physics continues.',
    'observe': 'object=none, target=none. Advance one measured step and request fresh state.',
    'done': 'object=none, target=none. Finish and settle for 1 second. The checker decides success; done never grants PASS.',
}
# The first form (episodes of 2026-11-13, run01) did not say that the last rebound must be met too; three of five models
# stopped after their third push. The bounce is now defined as the checker counts it.
INSTRUCTION = ('Bounce the basketball on the floor with your right hand, at least three times in a row. A bounce counts when '
               'the hand has pushed the ball down, the ball has rebounded from the floor, and the hand meets it again at the '
               'top of the rebound; so after the third rebound the hand must meet the ball once more. Keep it bouncing '
               'without losing it; the ball starts just released under your open right hand.')


def action(skill, object='none', target='none', speed_scale=1., duration_s=.5):
    return dict(skill=skill, object=object, target=target, speed_scale=float(speed_scale), duration_s=float(duration_s))


B = 'basketball'
CONTROLS = {
    # The reference: five pushes (the first from the start, then four at the top of a rebound; three are required).
    'positive': [action('dribble', B), action('dribble', B), action('dribble', B), action('dribble', B), action('dribble', B),
                 action('hold', duration_s=.5), action('done')],
    'no_action': [action('done')],
    'single_dribble': [action('dribble', B), action('hold', duration_s=2.), action('done')],
    'two_dribbles': [action('dribble', B), action('dribble', B), action('hold', duration_s=2.), action('done')],
    'soft_dribbles': [action('dribble', B, speed_scale=.5), action('dribble', B, speed_scale=.5),
                      action('dribble', B, speed_scale=.5), action('dribble', B, speed_scale=.5),
                      action('hold', duration_s=.5), action('done')],
}
CONTROLS_REQUIRED = {name: 'PASS' if name == 'positive' else 'FAIL' for name in CONTROLS}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=1, sort_keys=False) + '\n')


# ----------------------------------------------------------------------------------------------------------------- build
def build(output=SCENE_DIR):
    """The derived scene and its build record. Deterministic for a given source scene, robot asset and helper code."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
    sys.path.insert(0, str(HELPERS))
    import interaction_geometry as geometry
    out = Path(output).resolve()
    if out.exists():
        raise FileExistsError(f'{out} exists; a scene is never overwritten')
    source = SOURCE_GROUP / 'initial.usda'
    out.mkdir(parents=True)
    stage = Usd.Stage.CreateNew(str(out / 'initial.usda'))
    stage.GetRootLayer().subLayerPaths = [os.path.relpath(source, out)]
    stage.SetDefaultPrim(stage.GetPrimAtPath('/World'))
    stage.Load()
    joints = [p for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')) if p.IsA(UsdPhysics.RevoluteJoint)]
    if len(joints) != 43:
        raise ValueError(f'Expected the 43-DOF G1 with Dex3 hands, got {len(joints)} revolute joints')
    limits = {p.GetName(): (float(np.deg2rad(UsdPhysics.RevoluteJoint(p).GetLowerLimitAttr().Get())),
                            float(np.deg2rad(UsdPhysics.RevoluteJoint(p).GetUpperLimitAttr().Get()))) for p in joints}
    inside = lambda n: (limits[n][0] + LIMIT_MARGIN, limits[n][1] - LIMIT_MARGIN)
    q = {n: 0. for n in limits}
    q.update(json.loads((SOURCE_GROUP / 'scene.json').read_text())['initial_joint_positions_rad'])
    q['waist_pitch_joint'] = WAIST_PITCH
    graph = geometry.joint_graph(stage)
    palm_path, _, samples = geometry.hand_collision_samples(stage, 'right')

    def tips(hand):
        """Per finger, the hand's lowest point in the palm frame (largest y, toward the palm face)."""
        poses = geometry.forward_kinematics(*graph, {**q, **hand})
        inv = np.linalg.inv(poses[palm_path])
        out = {}
        for link, pts in samples:
            m = inv @ poses[link]
            local = pts @ m[:3, :3].T + m[:3, 3]
            key = 'thumb' if 'thumb' in link else 'index' if 'index' in link else 'middle'
            k = int(np.argmax(local[:, 1]))
            if local[k, 1] > out.get(key, [0., -1.])[1]:
                out[key] = [float(v) for v in local[k]]
        return out
    # The thumb as flat as it folds (its least protrusion beyond the palm face), then index and middle curled to the depth of
    # its tip, as far ahead of it along the fingers as they reach.
    straight = {f'right_hand_{f}_joint': 0. for f in ('index_0', 'index_1', 'middle_0', 'middle_1')}
    thumbs = []
    for t0 in np.linspace(*inside('right_hand_thumb_0_joint'), 7):
        for t1 in np.linspace(*inside('right_hand_thumb_1_joint'), 7):
            for t2 in np.linspace(*inside('right_hand_thumb_2_joint'), 7):
                hand = {**straight, 'right_hand_thumb_0_joint': float(t0), 'right_hand_thumb_1_joint': float(t1),
                        'right_hand_thumb_2_joint': float(t2)}
                thumbs.append((tips(hand)['thumb'][1], hand))
    thumbs.sort(key=lambda c: c[0])
    hand = thumbs[0][1]
    curls = []
    for f0 in np.linspace(*inside('right_hand_index_0_joint'), 15):
        for f1 in np.linspace(*inside('right_hand_index_1_joint'), 15):
            h = {**hand, 'right_hand_index_0_joint': float(f0), 'right_hand_index_1_joint': float(f1),
                 'right_hand_middle_0_joint': float(f0), 'right_hand_middle_1_joint': float(f1)}
            t = tips(h)
            mismatch = abs(t['index'][1] - t['thumb'][1]) + abs(t['middle'][1] - t['thumb'][1])
            spread = min(t['index'][0], t['middle'][0]) - t['thumb'][0]
            if mismatch < .003 and spread > .06:
                curls.append((round(mismatch, 3), -spread, h))
    if not curls:
        raise ValueError('No finger curl reaches the thumb tip depth')
    curls.sort(key=lambda c: (c[0], c[1]))
    hand = curls[0][2]
    t = tips(hand)
    A, Bp, C = (np.array([t[k][0], t[k][2]]) for k in ('thumb', 'index', 'middle'))
    d = 2 * (A[0] * (Bp[1] - C[1]) + Bp[0] * (C[1] - A[1]) + C[0] * (A[1] - Bp[1]))
    ux = ((A @ A) * (Bp[1] - C[1]) + (Bp @ Bp) * (C[1] - A[1]) + (C @ C) * (A[1] - Bp[1])) / d
    uz = ((A @ A) * (C[0] - Bp[0]) + (Bp @ Bp) * (A[0] - C[0]) + (C @ C) * (Bp[0] - A[0])) / d
    radius = float(np.linalg.norm(A - [ux, uz]))
    plane = float(np.mean([t[k][1] for k in t]))
    centre_below = plane + float(np.sqrt(R_BALL ** 2 - radius ** 2))     # palm origin to the ball centre, palm down
    offset = [float(ux), float(uz)]                                       # palm down: palm (x, z) -> world (x, y)
    # Palm IK grid, palm down, each column solved from its middle up and down, seeded from its neighbour.
    seed = {**q, **hand}
    grid = np.full((len(XS), len(YS), len(ZS), len(ARM)), np.nan)
    errors = np.full((len(XS), len(YS), len(ZS)), np.nan)
    ok = lambda e: e['position_m'] <= .003 and e['rotation_rad'] <= .03
    mid = int(np.argmin(abs(ZS - .88)))
    mids = {}
    for i, x in enumerate(XS):
        for j, y in enumerate(YS):
            start = mids.get((i, j - 1)) or mids.get((i - 1, j)) or seed
            sol0, err0 = geometry.palm_ik(stage, start, 'right', np.array([x, y, ZS[mid]]), PALM_DOWN, graph)
            if not ok(err0):
                sol0, err0 = geometry.palm_ik(stage, seed, 'right', np.array([x, y, ZS[mid]]), PALM_DOWN, graph)
            if not ok(err0):
                continue
            grid[i, j, mid], errors[i, j, mid] = [sol0[n] for n in ARM], err0['position_m']
            mids[(i, j)] = sol0
            for ks in (range(mid - 1, -1, -1), range(mid + 1, len(ZS))):
                current = sol0
                for k in ks:
                    sol, err = geometry.palm_ik(stage, current, 'right', np.array([x, y, ZS[k]]), PALM_DOWN, graph)
                    if not ok(err):
                        break
                    grid[i, j, k], errors[i, j, k] = [sol[n] for n in ARM], err['position_m']
                    current = sol
    table = dict(xs=XS.tolist(), ys=YS.tolist(), zs=ZS.tolist(), grid=np.where(np.isnan(grid), None, grid).tolist())
    initial = {**seed, **dict(zip(ARM, map(float, Grid(table)(*HOME_PALM, Z_START))))}
    palm_start = geometry.forward_kinematics(*graph, initial)[palm_path]
    start_error = float(np.linalg.norm(palm_start[:3, 3] - [*HOME_PALM, Z_START]))
    if start_error > .002:
        raise ValueError(f'Start pose unreachable ({start_error * 1000:.1f} mm)')
    initial = {n: float(np.clip(v, *limits[n])) for n, v in initial.items()}
    geometry.author_pose(stage, geometry.forward_kinematics(*graph, initial))
    ball_start = [HOME_PALM[0] + offset[0], HOME_PALM[1] + offset[1], Z_START - centre_below - START_GAP_M]
    stage.GetPrimAtPath(BALL).GetAttribute('xformOp:translate').Set(Gf.Vec3d(*ball_start))
    stage.GetPrimAtPath(STAND).GetAttribute('xformOp:translate').Set(Gf.Vec3d(*STAND_MOVED_TO))
    friction = UsdPhysics.MaterialAPI(stage.GetPrimAtPath('/World/Friction'))
    material = UsdShade.Material.Define(stage, '/World/DribbleFloorContact')
    api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    coefficients = dict(static=float(friction.GetStaticFrictionAttr().Get()), dynamic=float(friction.GetDynamicFrictionAttr().Get()),
                        restitution=float(friction.GetRestitutionAttr().Get()))
    api.CreateStaticFrictionAttr(coefficients['static'])
    api.CreateDynamicFrictionAttr(coefficients['dynamic'])
    api.CreateRestitutionAttr(coefficients['restitution'])
    material.GetPrim().AddAppliedSchema('PhysxMaterialAPI')
    material.GetPrim().CreateAttribute('physxMaterial:restitutionCombineMode', Sdf.ValueTypeNames.Token).Set('max')
    UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath('/World/Floor')).Bind(material, UsdShade.Tokens.weakerThanDescendants, 'physics')
    stage.GetRootLayer().Save()
    environment = SOURCE_GROUP.parent.parent / 'shared/environment.usda'
    rel = lambda p: str(Path(p).relative_to(ROOT)) if Path(p).is_relative_to(ROOT) else str(p)
    record = dict(schema='v2d_dribble_g1_scene.v1', version=VERSION, clips=list(CLIPS),
        source_scene=rel(source), source_scene_sha256=sha(source), shared_environment=rel(environment),
        shared_environment_sha256=sha(environment), source_scene_json_sha256=sha(SOURCE_GROUP / 'scene.json'),
        criteria=rel(CRITERIA_PATH), criteria_sha256=sha(CRITERIA_PATH), scene=rel(out / 'initial.usda'),
        scene_sha256=sha(out / 'initial.usda'), builder_sha256=sha(Path(__file__)),
        helper_sha256={name: sha(HELPERS / name) for name in ('interaction_geometry.py',)},
        waist_pitch_rad=WAIST_PITCH, home_palm_m=list(HOME_PALM), start_palm_z_m=Z_START, palm_box_m=dict(x=PALM_X, y=PALM_Y),
        tripod_tips_palm_frame=t, tripod_radius_m=radius, ball_centre_below_palm_m=centre_below,
        contact_offset_m=centre_below - R_BALL, contact_xy_offset_m=offset, ball_start_m=ball_start,
        floor_material=dict(path='/World/DribbleFloorContact', copied_from='/World/Friction', coefficients=coefficients,
                            restitution_combine_mode='max'),
        joint_limits_rad=limits, initial_joint_positions_rad=initial, hand=hand, arm=list(ARM), **table,
        ik_errors=np.where(np.isnan(errors), None, errors).tolist(),
        authored_changes=['The floor bound to its own copy of /World/Friction (same coefficients) with restitution combine mode '
                          'max, so that the ball material\'s authored restitution 0.78 governs ball-floor contact (the default '
                          'average gives 0.415)',
                          f'The stand moved from (0.6, 0, 0.78) to {list(STAND_MOVED_TO)}: the ball no longer starts on it '
                          'and its tray lies in the dribble path',
                          f'The ball at rest {START_GAP_M * 1000:.0f} mm under the right hand\'s fingertips at {np.round(ball_start, 4).tolist()}, '
                          'released at the start',
                          'The waist pitched 0.50 rad forward; the right arm palm down above the ball; the hand curled into a '
                          'thumb, index and middle fingertip tripod'],
        constraints=dict(hand_object_constraints=0, object_pose_commands_after_reset=0, external_object_forces=0))
    write_json(out / 'build.json', record)
    return record


class Grid:
    """Trilinear interpolation of the palm IK table; z is clamped to the part of the cell every corner column reaches."""

    def __init__(self, record):
        self.xs, self.ys, self.zs = (np.asarray(record[k], float) for k in ('xs', 'ys', 'zs'))
        self.g = np.asarray([[[[np.nan if v is None else v for v in cell] for cell in col] for col in row]
                             for row in record['grid']], float)
        valid = ~np.isnan(self.g[..., 0])
        self.zlo = np.full(valid.shape[:2], np.inf)
        self.zhi = np.full(valid.shape[:2], -np.inf)
        for i in range(valid.shape[0]):
            for j in range(valid.shape[1]):
                k = np.flatnonzero(valid[i, j])
                if len(k):
                    self.zhi[i, j], self.zlo[i, j] = self.zs[k[0]], self.zs[k[-1]]

    def cell(self, x, y):
        i = int(np.clip(np.searchsorted(self.xs, x) - 1, 0, len(self.xs) - 2))
        j = int(np.clip(np.searchsorted(self.ys, y) - 1, 0, len(self.ys) - 2))
        return i, j

    def lowest(self, x, y):
        i, j = self.cell(x, y)
        return float(self.zlo[i:i + 2, j:j + 2].max())

    def highest(self, x, y):
        i, j = self.cell(x, y)
        return float(self.zhi[i:i + 2, j:j + 2].min())

    def __call__(self, x, y, z):
        x = float(np.clip(x, self.xs[0], self.xs[-1]))
        y = float(np.clip(y, self.ys[0], self.ys[-1]))
        i, j = self.cell(x, y)
        lo, hi = self.lowest(x, y), self.highest(x, y)
        if lo > hi:
            raise ValueError(f'No reachable palm height at x {x:.3f} y {y:.3f}')
        z = float(np.clip(z, lo, hi))
        k = int(np.clip(np.searchsorted(-self.zs, -z) - 1, 0, len(self.zs) - 2))
        fx = (x - self.xs[i]) / (self.xs[i + 1] - self.xs[i])
        fy = (y - self.ys[j]) / (self.ys[j + 1] - self.ys[j])
        fz = (self.zs[k] - z) / (self.zs[k] - self.zs[k + 1])
        out = 0.
        for di, wx in ((0, 1 - fx), (1, fx)):
            for dj, wy in ((0, 1 - fy), (1, fy)):
                upper, lower = self.g[i + di, j + dj, k], self.g[i + di, j + dj, k + 1]
                upper = lower if np.isnan(upper).any() else upper
                lower = upper if np.isnan(lower).any() else lower
                out = out + wx * wy * ((1 - fz) * upper + fz * lower)
        return out


# -------------------------------------------------------------------------------------------------------------- contract
def make_contract(path=CONTRACT_PATH):
    """configs/tasks/ntu120_bounce_ball_g1_v1.json from the build record, the source index and this module; never overwrites.
    The same form as the tennis contract (v2d_tennis_g1.make_contract)."""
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
        if s['dataset'] != 'ntu120' or s['action'] != 'bounce ball':
            raise ValueError(f'Clip {n} is not an NTU120 bounce ball clip')
        clips[str(n)] = dict(dataset='ntu120', sample_id=str(s['sample_id']), user_id=str(s['user_id']),
                             semantic_action=s['action'], variation_id=None)
    rel = lambda q: str(Path(q).relative_to(ROOT))
    contract = dict(
        version=VERSION, family='bounce_ball_g1', semantic_action='bounce ball', clips=clips,
        scope=('Scoped NTU120 bounce ball on the fixed-base Unitree G1 with its physical Dex3 right hand: keep a released '
               'basketball bouncing on the floor by pushing it down at the top of each rebound, at least three controlled '
               'bounces. Scored by the unchanged authored object criteria of the task scene; not a source-motion, '
               'basketball-skill or source-persona evaluation.'),
        embodiment='Unitree G1 29-DOF body with Dex3 hands (43 DOF), pelvis fixed; Isaac asset supply_rack/assets/vendor/Isaac/Robots/Unitree/G1/g1.usd',
        scene=dict(path=rel(SCENE_DIR / 'initial.usda'), sha256=record['scene_sha256'], build=rel(build_path),
                   build_sha256=sha(build_path), source_scene=record['source_scene'], source_scene_sha256=record['source_scene_sha256'],
                   authored_changes=record['authored_changes']),
        criteria=dict(path=rel(CRITERIA_PATH), sha256=record['criteria_sha256'], task_group='bounce_ball',
                      origin='AUTHORED_REVIEWABLE_V1 of the task scene, unchanged', scorer='scripts/sports_object_scoring.py',
                      scorer_sha256=sha(ROOT / 'scripts/sports_object_scoring.py')),
        physical_checks=dict(finite_measurements=True, monotonic_time=True, welded_base_drift_max_m=.001,
                             joint_limit_excess_max_rad=1e-3, hand_object_contact_depth_max_m=PENETRATION_MAX_M),
        instruction=INSTRUCTION, skills=SKILLS, targets=[], controls_required=CONTROLS_REQUIRED, controls=CONTROLS,
        persona=dict(id=None, explicit_persona={}, status='NOT_VALIDATED'), source_persona_status='NOT_EVALUATED',
        disclosure=[
            'The task scene puts the ball on a stand 0.6 m in front of the pelvis, beyond the fixed-base right hand, and lets the '
            'floor (restitution 0.05) and ball (0.78) materials combine by PhysX\'s default average, 0.415 (measured 0.413): the '
            'ball rises to 17 % of its drop height, and even thrown down at 4.5 m/s from 0.6 m only to a centre height of 0.37 m, '
            'below the lowest the fixed-base hand reaches (ball centre 0.58 m). The derived scene gives the floor its own copy '
            'of /World/Friction with restitution combine mode max (measured 0.785), as B07\'s floor variant, and moves the '
            'stand out of the dribble path (build.json).',
            'The ball starts at rest under the open right hand at the moment of release, as if handed over; it is not picked '
            'up. From the first physics step it falls unless the hand acts.',
            'Only the right hand is offered. The push is a bounded skill: the hand meets the ball at the top of its bounce, '
            'pushes it down with a jerk-limited stroke whose release speed the model scales, and corrects its horizontal '
            'drift by a small offset of the fingertip tripod (a relation measured on this hand on 2026-11-13). The model '
            'chooses how many pushes, when, and how strong; the hand reaches palm heights of 0.72 to 1.08 m.',
            'The trace has every physics step (240 Hz): a floor impact lasts one step and is missed at 120 Hz. The criteria '
            'allow sample gaps up to 1/60 s.',
            'The criteria thresholds are the task scene\'s authored values; no human example calibrated them for the G1.'],
        design_exposure=('The criteria file is part of the model request, as on the contact route; the control plans are not.'),
    )
    path.write_text(json.dumps(contract, indent=1) + '\n')
    return contract


# --------------------------------------------------------------------------------------------------------------- physics
class Physics:
    """The scene in PhysX at HZ; the arm driven by joint position and velocity targets; measured ball, contact and body
    states every step."""

    def __init__(self, app, scene, record):
        import omni.physx
        import omni.usd
        from pxr import Usd, UsdPhysics
        from isaacsim.core.api import World
        from isaacsim.core.prims import Articulation, RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager
        SimulationManager.enable_usd_notice_handler(True)
        context = omni.usd.get_context()
        context.open_stage(str(scene))
        for _ in range(8):
            app.update()
        stage = context.get_stage()
        self.robot_paths = [str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        self.left_hand = [p for p in self.robot_paths if '/left_hand/' in p]
        self.right_hand = [p for p in self.robot_paths if '/right_hand/' in p]
        self.supports = sorted(str(p.GetPath()) for p in stage.Traverse()
                               if p.HasAPI(UsdPhysics.CollisionAPI) and str(p.GetPath()).startswith('/World/Supports/'))
        self.filters = [*self.left_hand, *self.right_hand, '/World/Floor', *self.supports]
        physics = [str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)][0]
        self.world = World(physics_dt=1 / HZ, rendering_dt=1 / 60, physics_prim_path=physics, device='cpu')
        self.robot = self.world.scene.add(Articulation('/World/Robot', name='g1'))
        self.ball = self.world.scene.add(RigidPrim([BALL], name='basketball', reset_xform_properties=False, track_contact_forces=True,
                                                   contact_filter_prim_paths_expr=[self.filters], max_contact_count=4096))
        self.palm = self.world.scene.add(RigidPrim([PALM], name='palm', reset_xform_properties=False))
        self.bodies = self.world.scene.add(RigidPrim([*self.robot_paths, BALL], name='bodies', reset_xform_properties=False))
        self.world.reset()
        self.names = list(self.robot.dof_names)
        if len(self.names) != 43:
            raise ValueError(f'Incomplete physical G1: {len(self.names)} DOFs')
        self.limits = np.asarray(self.robot.get_dof_limits())[0]
        start = np.array([record['initial_joint_positions_rad'][n] for n in self.names], dtype=np.float32)
        self.robot.set_joint_positions(start[None])
        self.robot.set_joint_velocities(np.zeros((1, len(self.names)), np.float32))
        self.robot.set_joint_position_targets(start[None])
        self.target = start.astype(float).copy()
        self.velocity = np.zeros(len(self.names))
        self.arm = [self.names.index(n) for n in ARM]
        self.sim = omni.physx.get_physx_simulation_interface()
        self.clock, self.steps, self.phase = 0., 0, 'reset'
        self.object_trace = {k: [] for k in ('time', 'position', 'quaternion_wxyz', 'linear_velocity', 'angular_velocity',
                                             'hand_force', 'grip_force', 'floor_force', 'support_force')}
        self.body_trace, self.joint_trace, self.max_penetration_m, self.max_environment_depth_m = [], [], 0., 0.
        self.state = None
        self.sample(force_body=True)

    def sample(self, force_body=False):
        nl, nr = len(self.left_hand), len(self.right_hand)
        p, r = self.ball.get_world_poses()
        v = np.asarray(self.ball.get_velocities())[0]
        force = np.linalg.norm(np.asarray(self.ball.get_contact_force_matrix(dt=1 / HZ))[0], axis=-1)
        if force.max() > 0:
            normal, _, _, distance, counts, starts = self.ball.get_contact_force_data(dt=1 / HZ)
            normal, distance = np.abs(np.asarray(normal).reshape(-1)), np.asarray(distance).reshape(-1)
            counts, starts = np.asarray(counts)[0], np.asarray(starts)[0]
            for h in range(len(self.filters)):
                b, e = int(starts[h]), int(starts[h]) + int(counts[h])
                loaded = normal[b:e] > .05
                if e > b and loaded.any():
                    depth = float(np.maximum(0., -distance[b:e][loaded]).max())
                    if h < nl + nr:            # hand-ball depth is the robot's physical quality; the floor impact is reported
                        self.max_penetration_m = max(self.max_penetration_m, depth)
                    else:
                        self.max_environment_depth_m = max(self.max_environment_depth_m, depth)
        hand = [float(force[:nl].sum()), float(force[nl:nl + nr].sum())]
        self.state = dict(position=np.asarray(p[0], float), velocity=v[:3].astype(float), hand_N=sum(hand),
                          floor_N=float(force[nl + nr]))
        t = self.object_trace
        t['time'].append(self.clock); t['position'].append([np.asarray(p[0]).tolist()])
        t['quaternion_wxyz'].append([np.asarray(r[0]).tolist()]); t['linear_velocity'].append([v[:3].tolist()])
        t['angular_velocity'].append([v[3:].tolist()]); t['hand_force'].append([hand]); t['grip_force'].append([[0., 0.]])
        t['floor_force'].append([float(force[nl + nr])]); t['support_force'].append([float(force[nl + nr + 1:].sum())])
        if force_body or self.steps % BODY_EVERY == 0:
            bp, br = self.bodies.get_world_poses()
            paths = [*self.robot_paths, BALL]
            self.body_trace.append(dict(t=self.clock, phase=self.phase, bodies={path: dict(position=np.asarray(bp[i]).tolist(),
                                   quaternion_wxyz=np.asarray(br[i]).tolist()) for i, path in enumerate(paths)}))
            self.joint_trace.append(dict(t=self.clock, q=np.asarray(self.robot.get_joint_positions())[0].tolist()))

    def palm_position(self):
        p, _ = self.palm.get_world_poses()
        return np.asarray(p[0], float)

    def step(self, arm_q, arm_qd):
        """One physics step with the arm's position and velocity targets (the rest of the body holds its targets)."""
        self.target[self.arm] = np.clip(arm_q, self.limits[self.arm, 0], self.limits[self.arm, 1])
        self.velocity[:] = 0.
        self.velocity[self.arm] = arm_qd
        self.robot.set_joint_position_targets(self.target.astype(np.float32)[None])
        self.robot.set_joint_velocity_targets(self.velocity.astype(np.float32)[None])
        self.sim.simulate(1 / HZ, self.clock)
        self.sim.fetch_results()
        self.clock += 1 / HZ
        self.steps += 1
        self.sample()


# --------------------------------------------------------------------------------------------------------------- skills
class DribbleEnvironment:
    """observe / execute / record over Physics, for the shared AutonomousPlanner.run_loop and for scripted controls."""

    def __init__(self, physics, record, criteria, task_identity, out):
        self.p, self.b, self.criteria = physics, record, criteria
        self.identity, self.out = task_identity, Path(out)
        self.events_path = self.out / 'autonomous_events.json'
        self.grid = Grid(record)
        self.contact = float(record['contact_offset_m'])
        self.offset = np.asarray(record['contact_xy_offset_m'], float)
        self.home = np.asarray(record['ball_start_m'][:2], float)
        self.cmd = np.array([*record['home_palm_m'], record['start_palm_z_m']], float)
        self.prev_q = self.grid(*self.cmd)
        self.pushes, self.releases = 0, []

    # -- low level
    def drive(self, phase):
        self.p.phase = phase
        q = self.grid(*self.cmd)
        qd = (q - self.prev_q) * HZ
        self.prev_q = q
        self.p.step(q, qd)

    def floor_safe(self):
        return self.grid.lowest(*self.cmd[:2]) + REACH_MARGIN_M

    def track(self, want_ball_xy):
        """Move the palm so that the tripod centre heads for want_ball_xy, at most TRACK_STEP_M per step: a faster
        horizontal step drags the interpolated palm down onto the ball."""
        want = np.asarray(want_ball_xy) - self.offset
        self.cmd[0] = float(np.clip(self.cmd[0] + np.clip(want[0] - self.cmd[0], -TRACK_STEP_M, TRACK_STEP_M), *PALM_X))
        self.cmd[1] = float(np.clip(self.cmd[1] + np.clip(want[1] - self.cmd[1], -TRACK_STEP_M, TRACK_STEP_M), *PALM_Y))

    def gap(self):
        s = self.p.state
        return float(self.p.palm_position()[2] - self.contact - (s['position'][2] + R_BALL))

    def reachable_xy(self):
        s = self.p.state
        palm_xy = s['position'][:2] - self.offset
        return bool(PALM_X[0] - .03 <= palm_xy[0] <= PALM_X[1] + .03 and PALM_Y[0] - .03 <= palm_xy[1] <= PALM_Y[1] + .03)

    def plan_lateral(self, ball_xy, ball_vxy, v):
        """Tripod centre relative to the ball for a push of release speed v. Measured on this hand (probe, 2026-11-13): the
        ball leaves the push with a horizontal velocity of about K_LAT * v * (centre - ball) + BIAS * v; aim for a velocity
        that brings it back to the dribble point within T_RETURN."""
        want_v = np.clip((self.home - np.asarray(ball_xy)) / T_RETURN, -V_LAT_MAX, V_LAT_MAX)
        rel = ((want_v - np.asarray(ball_vxy)) / max(v, .5) - BIAS) / K_LAT
        norm = float(np.linalg.norm(rel))
        return rel * min(1., REL_MAX / norm) if norm > 0 else rel

    def push_speed(self, z_from, scale):
        """Release speed of a push from palm height z_from: V_NOMINAL * scale, as far as the hand can still travel down
        (accelerate, then brake to a stop above its lowest reach)."""
        room = max(z_from - self.floor_safe(), .005)
        return min(V_NOMINAL * scale, float(np.sqrt(room / (1 / (2 * ACCEL) + 1 / (2 * BRAKE)))))

    # -- the skill
    def dribble(self, scale):
        """Each step first decides whether the phase ends, then moves the command and steps physics, so that no command
        increment is ever skipped (a skipped one doubles the next step's motion and slaps the ball)."""
        p = self.p
        first = self.pushes == 0
        started, ready, origin, t0, span, settled = p.clock, None, None, None, None, False
        while True:                                            # meet the ball at the top of its bounce
            s = p.state
            if not self.reachable_xy():
                return dict(status='failed', reason='The ball is out of the right hand\'s reach')
            gap = self.gap()
            if first and gap < .01 and abs(s['velocity'][2]) < .2:
                break                                          # the ball is still at the hand where it was released
            if settled and (gap < .004 or (s['velocity'][2] < 0. and gap < .015)):
                break                                          # at the top of its bounce, under the tripod
            if s['hand_N'] >= self.criteria['hand_contact_N'] and (ready is not None or first):
                break                                          # it reached the hand early
            if p.clock - started > WAIT_MAX_S:
                return dict(status='failed', reason='The ball did not come back under the hand within 2 s')
            lead = max(s['velocity'][2], 0.) / G
            apex_xy = s['position'][:2] + s['velocity'][:2] * lead
            z_catch = self.cmd[2] if ready is None else float(np.clip(ready, self.floor_safe(), self.grid.highest(*self.cmd[:2])))
            self.track(apex_xy + self.plan_lateral(apex_xy, s['velocity'][:2], self.push_speed(z_catch, scale)))
            if s['velocity'][2] > .05 and s['position'][2] < 1.2:
                apex = s['position'][2] + s['velocity'][2] ** 2 / (2 * G)
                if ready is None:
                    origin, t0, span = self.cmd[2], p.clock, max(.5 * s['velocity'][2] / G, .06)
                ready = apex + R_BALL + self.contact             # re-planned every step: the flight is ballistic
            if ready is not None:
                goal = float(np.clip(ready, self.floor_safe(), self.grid.highest(*self.cmd[:2])))
                a = min((p.clock - t0) / span, 1.)
                settled = a > .9
                a = a * a * (3 - 2 * a)
                self.cmd[2] = origin + (goal - origin) * a
            self.drive('dribble_meet')
        caught = dict(t=p.clock, ball_z=float(p.state['position'][2]), ball_vz=float(p.state['velocity'][2]), gap=self.gap())
        room = max(self.cmd[2] - self.floor_safe(), .005)
        v_rel = self.push_speed(self.cmd[2], scale)
        stop = self.cmd[2] - room
        lateral = self.plan_lateral(p.state['position'][:2], p.state['velocity'][:2], v_rel)
        pv, t_push = 0., p.clock
        while True:                                            # push: jerk-limited, the tripod loaded on the ball
            nxt = pv + ACCEL * min((p.clock - t_push) / RAMP_S, 1.) / HZ
            if nxt >= v_rel or self.cmd[2] - nxt * nxt / (2 * BRAKE) <= stop:
                break
            pv = nxt
            self.cmd[2] -= pv / HZ
            self.track(p.state['position'][:2] + lateral)
            self.drive('dribble_push')
        release = dict(t=p.clock, ball_vz=float(p.state['velocity'][2]), commanded_speed=pv)
        brake = pv * pv / (2 * max(self.cmd[2] - stop, .005))
        while pv > 0:                                          # brake to a stop above the reach limit
            pv = max(pv - brake / HZ, 0.)
            self.cmd[2] -= pv / HZ
            self.track(p.state['position'][:2] + lateral)
            self.drive('dribble_brake')
        self.pushes += 1
        self.releases.append(dict(caught=caught, release=release))
        return dict(status='success', push=self.pushes, caught=caught, release_ball_vz_m_s=release['ball_vz'],
                    measured=self.ball_state())

    def ball_state(self):
        s = self.p.state
        return dict(position_m=s['position'].round(4).tolist(), velocity_m_s=s['velocity'].round(3).tolist(),
                    hand_contact_N=round(s['hand_N'], 3), floor_contact_N=round(s['floor_N'], 3),
                    gap_to_hand_m=round(self.gap(), 4), under_hand=self.reachable_xy())

    def observe(self):
        t = self.p.object_trace
        floor = np.asarray(t['floor_force'])[:, 0] >= self.criteria['floor_contact_N']
        impacts = int(np.sum(np.diff(np.r_[False, floor].astype(int)) == 1))
        return dict(time_s=self.p.clock, objects={'basketball': self.ball_state()},
                    robot=dict(pushes=self.pushes, palm_height_m=round(float(self.p.palm_position()[2]), 4),
                               lowest_reach_palm_height_m=round(self.floor_safe(), 4)),
                    measured=dict(floor_impacts=impacts), **self.identity)

    def execute(self, act):
        skill, obj, target = act['skill'], act.get('object', 'none'), act.get('target', 'none')
        if skill not in SKILLS:
            return dict(status='failed', reason=f'Unknown skill {skill}')
        if skill == 'dribble':
            if obj != 'basketball' or target != 'none':
                return dict(status='failed', reason='dribble requires object=basketball and target=none')
            return self.dribble(float(np.clip(act.get('speed_scale', 1.), .5, 1.5)))
        if obj != 'none' or target != 'none':
            return dict(status='failed', reason=f'{skill} requires object=none and target=none')
        if skill == 'hold':
            for _ in range(int(round(float(np.clip(act.get('duration_s', .5), .1, 5.)) * HZ))):
                self.drive('hold')
            return dict(status='success', measured=self.ball_state())
        if skill == 'observe':
            self.drive('observe')
            return dict(status='success')
        for _ in range(HZ):                                    # done
            self.drive('done')
        return dict(status='success', finished=True)

    def record(self, events):
        write_json(self.events_path, events)


# -------------------------------------------------------------------------------------------------------------- scoring
def physical_checks(p):
    t = np.asarray(p.object_trace['time'])
    finite = all(np.isfinite(np.asarray(v, float)).all() for v in p.object_trace.values())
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


def score(p, criteria):
    sys.path.insert(0, str(ROOT / 'scripts'))
    import sports_object_scoring
    arrays = {k: np.asarray(v, float) for k, v in p.object_trace.items()}
    arrays['names'] = np.array(OBJECTS)
    scored = sports_object_scoring.score(arrays, criteria)
    checks, metrics = physical_checks(p)
    physical = all(checks.values())
    task = scored.get('task_outcome')
    # NOT_EVALUABLE (missing or invalid telemetry) is not a model failure: it stays distinct, and the adapter rejects it.
    outcome = 'NOT_EVALUABLE' if task not in ('PASS', 'FAIL') else 'PASS' if task == 'PASS' and physical else 'FAIL'
    return dict(outcome=outcome, scope='SCOPED_G1_BOUNCE_BALL_OBJECT_CRITERIA', object_scoring=scored,
                checks={**{k: bool(v) for k, v in scored.get('checks', {}).items()}, **checks},
                physical_checks_pass=physical, physical_metrics=metrics,
                full_semantic_validation='N/A', source_persona_success='N/A'), arrays


# ------------------------------------------------------------------------------------------------------------------ run
def task_request(number, record, criteria, source_condition, profile=None):
    persona = dict(id=None, explicit_persona={}, status='NOT_VALIDATED')
    task = dict(key=f'v2d_clip{number}_bounce_ball_g1', clip_id=number, instruction=INSTRUCTION, instruction_mode='described',
                allowed_skills=list(SKILLS), skill_interface=SKILLS, objects=['basketball'], targets=[],
                criteria=criteria, source_condition=source_condition, persona=persona,
                control_scope=VERSION + ': fixed-base G1 with Dex3 hands; joint targets only; no hand-object constraint, no '
                              'reference playback; the ball starts at rest under the open right hand at the moment of release.',
                execution_contract='Choose your own skills, order and strength. Up to 8 actions per plan. A failed action '
                                   'discards the remaining steps and asks for a new plan; observe also ends a plan. Physics '
                                   'pauses while you plan.',
                budget=dict(max_decisions=8, max_actions=40, max_sim_seconds=60))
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
        raise ValueError(f'Clip {number} is not a bounce ball clip of this scene')
    criteria = json.loads(CRITERIA_PATH.read_text())
    index = json.loads((ROOT / 'motion_player/index.json').read_text())
    sample = next(s for s in index['samples'] if s['number'] == number)
    if sample['dataset'] != 'ntu120' or sample['action'] != 'bounce ball':
        raise ValueError('Not an NTU120 bounce ball source')
    condition = dict(dataset='ntu120', sample_id=str(sample['sample_id']), user_id=str(sample['user_id']),
                     semantic_action=sample['action'], variation_id=None)
    profile = json.loads(Path(profile_handoff).read_text()) if profile_handoff else None
    identity = dict(source_condition=condition, persona=dict(id=None, explicit_persona={}, status='NOT_VALIDATED'),
                    current_user=condition['user_id'] if profile is not None else None)
    report = dict(schema='v2d_dribble_g1_episode.v1', version=VERSION, clip_id=number, mode=mode, status='STARTED',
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
        env = DribbleEnvironment(p, record, criteria, identity, out)
        events = []
        if mode == 'astra':
            sys.path.insert(0, str(ROOT / 'scripts'))
            from v2d_autonomous_policy import AutonomousPlanner, run_loop, schema
            task = task_request(number, record, criteria, condition, profile)
            planner = AutonomousPlanner(planner_spool, task, schema(list(SKILLS), ['basketball'], []),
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
        scoring, arrays = score(p, criteria)
        np.savez_compressed(out / 'object_trace.npz', **arrays)
        write_json(out / 'trace.json', p.body_trace)
        write_json(out / 'joints.json', dict(names=p.names, limits_rad=p.limits.tolist(), samples=p.joint_trace))
        write_json(out / 'scene.json', dict(links={n: f'/World/Robot/{n}' for n in ('torso_link', 'left_shoulder_pitch_link',
                                                  'right_shoulder_pitch_link', 'pelvis')}, two_hands=False))
        # The replay renderer opens <episode>/initial.usda: a stub over the derived scene (its sublayers stay relative there).
        (out / 'initial.usda').write_text(f'#usda 1.0\n(\n    defaultPrim = "World"\n    subLayers = [@{scene}@]\n)\n')
        report.update(status='COMPLETED', task_outcome=scoring['outcome'], scoring=scoring,
                      physics_validation='PASS_SCOPED' if scoring['physical_checks_pass'] else 'FAIL',
                      executed_actions=len(events), pushes=env.releases, simulated_s=p.clock, elapsed_s=time.monotonic() - started,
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
        record = build(a.output)
        print(json.dumps(dict(ball_start_m=record['ball_start_m'], tripod_radius_m=record['tripod_radius_m'])))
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
