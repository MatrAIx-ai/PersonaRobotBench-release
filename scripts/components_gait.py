"""STEPPING-IN-PLACE (原地踏步) subtask for Gait3D walking IDs: G1 on a fixed-pelvis harness.

This is NOT free walking: the pelvis is fixed to the world, so there is no balance,
ground reaction or forward progression. It matches the fixed-root Gait3D replays.
No source motion is played. The model chooses gait parameters and step counts
through the existing AutonomousPlanner/run_loop; a parametric pattern generator
turns them into joint-drive targets. The task checker receives actual ankle-link
poses in the measured pelvis frame. Persona S is the user's own other recording
(history) under the frozen gait3d_source_persona rule; designed cadence A/B are
authored preferences and are never source personas.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'success_check'))
from preprocessing.shared.gait import cadence_steps_per_min, paused, qualifies, step_events  # noqa: E402
from preprocessing.gait_stepping import PAUSE_S  # noqa: E402

# Complete G1 USD set (incl. the sensor payload absent from the vendor cache), delivered with the B10 runs.
ASSET = ROOT/'data/isaac/gait3d_b10_stepping/assets/G1/g1.usd'
ROBOT = '/World/G1'
SIDES = ('left', 'right')
LEG_JOINTS = {s: (f'{s}_hip_pitch_joint', f'{s}_knee_joint', f'{s}_ankle_pitch_joint') for s in SIDES}
FOOT_LINK = '{}_ankle_roll_link'
PELVIS_HEIGHT_M = .80
RATE = 240
SAMPLE_EVERY = 4
# Positive G1 hip pitch swings the foot backward (+y rotation of a downward leg).
FORWARD_HIP_SIGN = -1.
LEG_DAMPING_RATIO_S = .03
ANKLE_LIMITS_RAD = (math.radians(-50.), math.radians(30.))
# Persona constants frozen with the task thresholds on 2026-10-19, before any model evaluation.
DESIGNED_CADENCE = {'A': (80., 10.), 'B': (120., 10.)}
STEP_RATIO_MIN = .3
STILL_SPEED = .05  # final_foot_speed_max_m_s of gait3d/step_in_place
SUBTASK = 'stepping_in_place'
SUBTASK_LABEL = 'Stepping in place (原地踏步) on a fixed-pelvis harness; not free walking, balance or locomotion'
ELBOW_JOINTS = ('left_elbow_joint', 'right_elbow_joint')
DEFAULT_GAIT = {'cadence_steps_per_min': None, 'step_length_leg_ratio': None, 'swing_knee_flexion_rad': None,
                'stance_knee_flexion_rad': None, 'elbow_joint_rad': None}


def smoothstep(x):
    x = min(1., max(0., x))
    return x*x*(3-2*x)


def gait_pose(t, steps, cadence, ratio, knee, stance_knee=0., elbow=0.):
    """Joint targets at time t of a walk of `steps` steps; neutral stance at both ends.

    Step extrema occur at (k+1/2)*T for k < steps with full amplitude; a half-step
    envelope ramps in and out so the walk starts and ends in the neutral stance.
    Posture is held at full value for the whole walk: stance_knee bends both knees
    (thigh tilted forward by half, foot kept level) and elbow sets both elbow joints.
    Only the stepping motion ramps, so every walk frame shows the commanded posture
    (control c20: ramped posture left the persona's 10th-percentile knee unchanged).
    """
    period = 60./cadence
    total = steps*period
    amplitude = math.asin(min(1., ratio/2.))
    envelope = smoothstep(t/(period/2))*smoothstep((total-t)/(period/2))
    phase = math.pi*t/period
    s, c = math.sin(phase), math.cos(phase)
    result = {}
    for side, sign in (('left', 1.), ('right', -1.)):
        hip = FORWARD_HIP_SIGN*(sign*amplitude*s*envelope+stance_knee/2)
        bend = knee*max(0., sign*c)**2*envelope+stance_knee
        ankle = min(ANKLE_LIMITS_RAD[1], max(ANKLE_LIMITS_RAD[0], -(hip+bend)))
        result.update({LEG_JOINTS[side][0]: hip, LEG_JOINTS[side][1]: bend, LEG_JOINTS[side][2]: ankle})
    result.update({joint: elbow for joint in ELBOW_JOINTS})
    return result


def step_measurements(trace, leg, start=None):
    """Measured step events from actual foot positions after `start` (episode time)."""
    rows = [f for f in trace if start is None or f['t'] >= start-1e-9]
    if len(rows) < 2:
        return {'events': [], 'qualifying_steps': 0, 'step_length_leg_ratios': [], 'cadence_steps_per_min': None}
    step_min = STEP_RATIO_MIN*leg
    events = step_events([f['feet']['left'][0] for f in rows], [f['feet']['right'][0] for f in rows], [f['t'] for f in rows], step_min)
    qualifying = [e for e in events if qualifies(e, step_min)]
    # Same bout-aware step times and mid-swing clearance as the checker.
    times = [f['t'] for f in rows]
    speeds = [0.]+[max(math.dist(a['feet'][k], b['feet'][k]) for k in SIDES)/max(b['t']-a['t'], 1e-9) for a, b in zip(rows, rows[1:])]
    clearances, step_times = [], []
    for (t0, d0, l0), (t1, d1, l1) in zip(events, events[1:]):
        if paused(times, speeds, t0, t1, STILL_SPEED, PAUSE_S):
            continue
        if qualifies((t0, d0, l0), step_min) and qualifies((t1, d1, l1), step_min):
            step_times.append(t1-t0)
        swing = 'right' if d0 > 0 else 'left'
        passing = min((f for f in rows if t0 <= f['t'] <= t1), key=lambda f: abs(f['feet']['left'][0]-f['feet']['right'][0]))
        clearances.append(passing['feet'][swing][2]-rows[0]['feet'][swing][2])
    return {'events': [{'t': t, 'left_minus_right_m': v, 'leading_foot_forward_m': lead, 'qualifies': qualifies((t, v, lead), step_min)}
                       for t, v, lead in events], 'qualifying_steps': len(qualifying),
            'mid_swing_clearances_m': clearances, 'min_mid_swing_clearance_m': min(clearances) if clearances else None,
            'step_length_leg_ratios': [abs(v)/leg for _, v, _ in qualifying],
            'cadence_steps_per_min': cadence_steps_per_min(step_times),
            'definition': 'alternating extrema of measured left-minus-right sagittal ankle separation in the pelvis frame, leading foot ahead of the pelvis'}


def profile(variant, number=None):
    if variant in DESIGNED_CADENCE:
        target, tolerance = DESIGNED_CADENCE[variant]
        words = 'relaxed, unhurried' if variant == 'A' else 'brisk'
        return {'id': variant, 'source': 'designed_explicit_preference_not_source_identity', 'is_source_persona': False,
                'instruction': f'Step at a {words} pace of about {target:.0f} steps per minute (within ±{tolerance:.0f}).',
                'cadence_steps_per_min': target, 'cadence_tolerance': tolerance}
    if variant != 'S':
        raise ValueError('Unknown persona')
    from gait3d_source_persona import source_profile
    prof = source_profile(number)
    prof['is_source_persona'] = True
    prof['instruction'] = ('Reproduce this user\'s own gait style from their other recording: match the target step_p90, '
                           'knee_p10 and elbow_med in your final walking bout while completing the stepping task.')
    return prof


def actor_profile(prof):
    """Expose history targets, never query-derived or wrong-user audit diagnostics.

    The complete profile is retained for the independent checker and result
    record. In particular, ``human_reference`` uses the held-out query motion
    and must not be supplied to the actor as either task or observation context.
    Private calibration scales, acceptance thresholds and comparison scores also
    remain checker-only. Designed A/B cadence tolerances are explicit authored
    preferences and remain public parts of those instructions.
    """
    fields = ('id', 'source', 'is_source_persona', 'instruction', 'available',
              'user_id', 'history_video_id',
              'history_sample_id', 'features', 'target',
              'feature_definitions', 'cadence_steps_per_min',
              'cadence_tolerance', 'reason')
    result = {key: copy.deepcopy(prof[key]) for key in fields if key in prof}
    if prof.get('is_source_persona'):
        result.update(profile_scope='history_only_actor_v1', query_motion_used=False)
    return result


def persona_features(trace):
    from gait3d_source_persona import features, robot_landmarks
    return features(robot_landmarks(last_walk(trace)))


def last_walk(trace):
    """Frames of the final contiguous walk action: the persona is judged on the gait the model settles on."""
    end = max((i for i, f in enumerate(trace) if f['phase'] == 'policy:walk'), default=None)
    if end is None:
        return []
    start = end
    while start > 0 and trace[start-1]['phase'] == 'policy:walk':
        start -= 1
    return trace[start:end+1]


def persona_score(steps, variant, prof, task_pass, trace=None):
    if variant in DESIGNED_CADENCE:
        cadence = steps['cadence_steps_per_min']
        passes = cadence is not None and abs(cadence-prof['cadence_steps_per_min']) <= prof['cadence_tolerance']
        return {'outcome': 'PASS' if passes and task_pass else 'FAIL', 'measured_cadence_steps_per_min': cadence,
                'constraint_pass': passes, 'task_success_required': True, 'profile': prof, 'is_source_persona': False,
                'checker': 'gait_designed_cadence_v1'}
    from gait3d_source_persona import distance
    rule = {'features': prof['features'], 'within_user_sd': prof['within_user_sd'], 'radius': prof['radius']}
    try:
        measured = persona_features(trace)
    except ValueError as exc:
        return {'outcome': 'FAIL', 'reason': f'No measurable final walk: {exc}', 'profile': prof, 'is_source_persona': True,
                'checker': prof['rule_version']}
    d = distance(measured, prof['target'], rule)
    wrong = {n: distance(measured, other, rule) for n, other in prof['wrong_user_histories'].items()}
    passes = d <= prof['radius']
    return {'outcome': 'PASS' if passes and task_pass else 'FAIL', 'measured_features': {k: measured[k] for k in prof['features']},
            'all_measured_features': measured, 'target': prof['target'], 'distance': d, 'radius': prof['radius'],
            'constraint_pass': passes, 'task_success_required': True, 'is_source_persona': True,
            'wrong_user_histories_also_matched': sorted(int(n) for n, x in wrong.items() if x <= prof['radius']),
            'wrong_user_histories_compared': len(wrong), 'nearest_history_is_own_user': d < min(wrong.values()),
            'profile': prof, 'checker': prof['rule_version'], 'cadence': 'NOT_EVALUATED: Gait3D capture FPS unreleased'}


def build_scene(path):
    from pxr import Usd, UsdGeom, UsdPhysics, UsdLux, Gf, Sdf
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(stage, 1.)
    root = UsdGeom.Xform.Define(stage, '/World'); stage.SetDefaultPrim(root.GetPrim())
    scene = UsdPhysics.Scene.Define(stage, '/World/Physics')
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1)); scene.CreateGravityMagnitudeAttr(9.81)
    scene.GetPrim().CreateAttribute('physxScene:timeStepsPerSecond', Sdf.ValueTypeNames.Int).Set(RATE)
    robot = UsdGeom.Xform.Define(stage, ROBOT)
    # Relative reference so the saved scene stays loadable when moved with the checkout.
    robot.GetPrim().GetReferences().AddReference(os.path.relpath(ASSET, Path(path).resolve().parent))
    robot.ClearXformOpOrder()  # the referenced asset authors its own ops
    robot.AddTranslateOp().Set(Gf.Vec3d(0, 0, PELVIS_HEIGHT_M))
    links = {p.GetName(): str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    cache = UsdGeom.XformCache()
    pelvis = links['pelvis']
    pose = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(pelvis))
    harness = UsdPhysics.FixedJoint.Define(stage, '/World/PelvisHarness')
    harness.CreateBody1Rel().SetTargets([pelvis]); harness.CreateLocalPos0Attr(pose.ExtractTranslation())
    harness.CreateLocalRot0Attr(Gf.Quatf(pose.ExtractRotationQuat()))
    damped = {}
    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.ArticulationRootAPI):
            p.AddAppliedSchema('PhysxArticulationAPI')
            p.CreateAttribute('physxArticulation:enabledSelfCollisions', Sdf.ValueTypeNames.Bool).Set(False)
        # The asset's drives have damping/stiffness ~= 1/2500 s and sustain a ~7 Hz leg
        # oscillation under pure position targets (positive control c02). Use the Isaac Lab
        # G1 leg actuator ratio instead; stiffness and effort limits stay unchanged.
        # Arms too (control c20: undamped elbows gave 33-65 deg for one command).
        if p.IsA(UsdPhysics.RevoluteJoint) and any(k in p.GetName() for k in ('hip', 'knee', 'ankle', 'waist', 'shoulder', 'elbow', 'wrist')):
            drive = UsdPhysics.DriveAPI.Get(p, 'angular')
            damping = LEG_DAMPING_RATIO_S*drive.GetStiffnessAttr().Get()
            drive.GetDampingAttr().Set(damping); damped[p.GetName()] = damping
    floor = UsdGeom.Cube.Define(stage, '/World/Floor'); floor.CreateSizeAttr(1.)
    floor.AddTranslateOp().Set((0, 0, -.025)); floor.AddScaleOp().Set((3., 3., .05))
    floor.CreateDisplayColorAttr([(.35, .37, .40)])
    UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
    post = UsdGeom.Cylinder.Define(stage, '/World/HarnessPost')
    post.CreateRadiusAttr(.03); post.CreateHeightAttr(1.)
    post.AddTranslateOp().Set((-.35, 0, .55)); post.CreateDisplayColorAttr([(.15, .16, .18)])
    light = UsdLux.DomeLight.Define(stage, '/World/Light'); light.CreateIntensityAttr(1400.)
    camera = UsdGeom.Camera.Define(stage, '/World/Camera')
    eye, center = Gf.Vec3d(.35, -2.4, .75), Gf.Vec3d(0, 0, .45)
    camera.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(eye, center, Gf.Vec3d(0, 0, 1)).GetInverse())
    camera.CreateFocalLengthAttr(24.); camera.CreateClippingRangeAttr((.01, 100.))
    stage.GetRootLayer().Save()
    return {'links': links, 'pelvis': pelvis, 'feet': {s: links[FOOT_LINK.format(s)] for s in SIDES},
            'leg_chain': {s: [links[f'{s}_hip_pitch_link'], links[f'{s}_knee_link'], links[FOOT_LINK.format(s)]] for s in SIDES},
            'asset': str(ASSET.relative_to(ROOT)), 'asset_entrypoint_sha256': hashlib.sha256(ASSET.read_bytes()).hexdigest(),
            'harness': 'pelvis fixed to world at %.2f m; floor top at 0 m' % PELVIS_HEIGHT_M,
            'drive_damping': {'ratio_to_stiffness_s': LEG_DAMPING_RATIO_S, 'joints': damped}}


class GaitEnvironment:
    def __init__(self, robot, advance, sample, trace, leg, out, prof, source, settle_end):
        self.robot, self.advance, self.sample, self.trace = robot, advance, sample, trace
        self.leg, self.out, self.profile, self.source = leg, out, prof, source
        self.settle_end = settle_end
        self.names = list(robot.dof_names)
        self.neutral = robot.get_joint_positions()[0].copy()
        self.command = self.neutral.copy()
        self.gait = dict(DEFAULT_GAIT)
        self.events = []

    def observe(self):
        f = self.sample()
        steps = step_measurements(self.trace, self.leg, self.settle_end)
        steps['events'] = steps['events'][-12:]
        observation = {'time_s': f['t'], 'feet_in_pelvis_frame_m': f['feet'], 'measured_leg_length_m': self.leg,
                       'current_gait_parameters': dict(self.gait), 'measured_steps_so_far': steps,
                       'persona': actor_profile(self.profile), 'source_user': self.source, 'subtask': SUBTASK_LABEL,
                       'foot_position_provenance': 'measured_PhysX_ankle_roll_link_poses_not_source_motion'}
        if last_walk(self.trace):
            measured = persona_features(self.trace)
            observation['measured_last_walk_gait_features'] = measured
        return observation

    def _drive(self, targets, duration, label):
        start = self.command.copy()
        goal = start.copy()
        for name, value in targets.items():
            goal[self.names.index(name)] = value
        for i in range(max(1, round(duration*RATE))):
            w = smoothstep((i+1)/(duration*RATE))
            self.advance(start*(1-w)+goal*w, label)
        self.command = goal

    def execute(self, a):
        skill = a['skill']
        if skill == 'set_gait':
            values = {k: a.get(k) for k in DEFAULT_GAIT}
            if any(v is None for v in values.values()):
                return {'status': 'failed', 'reason': 'set_gait requires every gait parameter: ' + ', '.join(DEFAULT_GAIT)}
            self.gait = values
            return {'status': 'success', 'gait': dict(values)}
        if skill == 'walk':
            if any(v is None for v in self.gait.values()):
                return {'status': 'failed', 'reason': 'Call set_gait before walk.'}
            steps = a.get('steps')
            if not isinstance(steps, int) or steps < 1:
                return {'status': 'failed', 'reason': 'walk requires an integer steps >= 1.'}
            g = self.gait; period = 60./g['cadence_steps_per_min']; ticks = round(steps*period*RATE)
            posture = self.neutral.copy()
            for name, value in gait_pose(0., steps, g['cadence_steps_per_min'], g['step_length_leg_ratio'], g['swing_knee_flexion_rad'],
                                         g['stance_knee_flexion_rad'], g['elbow_joint_rad']).items():
                posture[self.names.index(name)] += value
            if np.max(np.abs(self.command-posture)) > 1e-6:
                # Assume the commanded posture outside the walk phase, so walk frames hold it fully.
                self._drive({n: posture[i] for i, n in enumerate(self.names)}, .8, 'policy:posture')
            for i in range(1, ticks+1):
                target = self.neutral.copy()
                for name, value in gait_pose(i/RATE, steps, g['cadence_steps_per_min'], g['step_length_leg_ratio'], g['swing_knee_flexion_rad'],
                                             g['stance_knee_flexion_rad'], g['elbow_joint_rad']).items():
                    target[self.names.index(name)] += value
                self.advance(target, 'policy:walk')
            self.command = target
        elif skill == 'stop':
            self._drive({n: self.neutral[self.names.index(n)] for n in self.names}, a.get('duration_s') or 1., 'policy:stop')
        elif skill == 'hold':
            self._drive({}, a.get('duration_s') or 1., 'policy:hold')
        elif skill == 'done':
            self._drive({}, 1., 'policy:done')
        elif skill != 'observe':
            return {'status': 'failed', 'reason': 'Unknown skill'}
        obs = self.observe()
        error = float(np.max(np.abs(np.array(self.robot.get_joint_positions()[0])-self.command)))
        return {'status': 'success' if error < .15 else 'failed', 'max_joint_target_error_rad': error,
                'measured_steps_so_far': obs['measured_steps_so_far']['qualifying_steps'], 'finished': skill == 'done'}

    def record(self, events):
        self.events = copy.deepcopy(events)
        (self.out/'autonomous_events.json').write_text(json.dumps(events, indent=2))


def nullable(schema):
    return {'anyOf': [schema, {'type': 'null'}]}


def response_schema():
    from v2d_contact_astra_policy import MODEL, EFFORT
    def obj(props):
        return {'type': 'object', 'properties': props, 'required': list(props), 'additionalProperties': False}
    return obj({
        'request_id': {'type': 'string'}, 'model': {'type': 'string', 'enum': [MODEL]},
        'reasoning_effort': {'type': 'string', 'enum': [EFFORT]}, 'rationale': {'type': 'string'},
        'steps': {'type': 'array', 'minItems': 1, 'maxItems': 8, 'items': obj({
            'action': obj({
                'skill': {'type': 'string', 'enum': list(SKILLS)},
                'cadence_steps_per_min': nullable({'type': 'number', 'minimum': 40, 'maximum': 160}),
                'step_length_leg_ratio': nullable({'type': 'number', 'minimum': .05, 'maximum': 1.2}),
                'swing_knee_flexion_rad': nullable({'type': 'number', 'minimum': 0, 'maximum': 1.3}),
                'stance_knee_flexion_rad': nullable({'type': 'number', 'minimum': 0, 'maximum': 1.8}),
                'elbow_joint_rad': nullable({'type': 'number', 'minimum': -1., 'maximum': 2.}),
                'steps': nullable({'type': 'integer', 'minimum': 1, 'maximum': 20}),
                'duration_s': nullable({'type': 'number', 'minimum': .1, 'maximum': 5.}),
            }),
            'when': obj({'last_status': {'type': 'string', 'enum': ['any']},
                         'object_held': {'type': 'null'}, 'object_not_held': {'type': 'null'}}),
            'on_failure': {'type': 'string', 'enum': ['replan']},
        })},
    })


SKILLS = {'set_gait': ('Set cadence_steps_per_min, step_length_leg_ratio (foot separation at each step / leg length), swing_knee_flexion_rad, '
                       'stance_knee_flexion_rad (bend of both knees throughout the walk) and elbow_joint_rad (both elbow joint targets) for later walks.'),
          'walk': 'Take `steps` alternating steps with the current gait from and back to a feet-together stance; physical joint drives track a parametric pattern.',
          'stop': 'Return all joints to the neutral standing targets over duration_s.',
          'hold': 'Keep current drive targets for duration_s; physics continues.',
          'observe': 'Read fresh measured foot positions and step events.',
          'done': 'Finish and settle for 1 s; success is scored independently.'}


def _act(skill, **values):
    base = {k: None for k in (*DEFAULT_GAIT, 'steps', 'duration_s')}
    return {'skill': skill, **base, **values}


NEUTRAL_POSTURE = dict(stance_knee_flexion_rad=0., elbow_joint_rad=0.)


def scripted_actions(mode, variant, prof):
    """Open-loop component controls for designed A/B; persona S uses source_controller."""
    cadence = prof.get('cadence_steps_per_min') or 100.
    if mode == 'wrong_persona':
        cadence = 120. if variant == 'A' else 80.
    gait = dict(cadence_steps_per_min=cadence, step_length_leg_ratio=.65, swing_knee_flexion_rad=.8, **NEUTRAL_POSTURE)
    if mode == 'no_action':
        return [_act('done')]
    if mode == 'shuffle':
        gait.update(step_length_leg_ratio=.12)
    if mode == 'no_clearance':
        gait.update(swing_knee_flexion_rad=0.)
    actions = [_act('set_gait', **gait), _act('walk', steps=8)]
    if mode == 'no_stop':
        return actions  # the evaluated window ends with the final step: no still stance
    return actions+[_act('stop', duration_s=1.), _act('done')]


# Commands the scripted source controller tunes per persona feature; step amplitude stays
# at or above the task's step minimum because the task has priority over persona.
# G1's stepping centre sits ~5 cm behind the pelvis, so commands below ~0.45 leg fail the
# leading-foot condition of a real step (control c30); the task has priority over persona.
CONTROLLED = {'step_p90': ('step_length_leg_ratio', .45, 1.1, .1), 'knee_p10': ('stance_knee_flexion_rad', 0., 1.2, .2),
              'elbow_med': ('elbow_joint_rad', -1., 2., .3)}


def source_controller(env, record, target, iterations=3):
    """Scripted closed loop (component control, never Astra): probe, measure, secant toward target."""
    command = dict(cadence_steps_per_min=100., step_length_leg_ratio=.5, swing_knee_flexion_rad=.8, **NEUTRAL_POSTURE)
    history = []
    for i in range(iterations+2):
        record(_act('set_gait', **command)); record(_act('walk', steps=6))
        measured = persona_features(env.trace)
        history.append((dict(command), measured))
        new = dict(command)
        for feature, (name, low, high, probe) in CONTROLLED.items():
            if feature not in target:
                continue
            if len(history) == 1:
                new[name] = min(high, max(low, command[name]+probe))
                continue
            (c0, m0), (c1, m1) = history[-2], history[-1]
            slope = (m1[feature]-m0[feature])/(c1[name]-c0[name]) if abs(c1[name]-c0[name]) > 1e-6 else 0.
            if abs(slope) > 1e-6:
                new[name] = min(high, max(low, c1[name]+(target[feature]-m1[feature])/slope))
        command = new
    record(_act('stop', duration_s=1.)); record(_act('done'))
    return history


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--number', type=int, required=True, help='Video ID 49-98 (B10 Gait3D)')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--persona', choices=['A', 'B', 'S'], default='A')
    p.add_argument('--mode', choices=['positive', 'no_action', 'shuffle', 'no_clearance', 'no_stop', 'wrong_persona', 'astra'], default='positive')
    p.add_argument('--planner-spool', type=Path)
    p.add_argument('--gait3d-root', type=Path, help='Licensed source root (default PRB_GAIT3D_ROOT or checkout); source persona uses frozen extracted history features')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    from gait3d_support import source_sample, data_root
    source = source_sample(a.number)
    config = json.loads((ROOT/'success_check/configs/task_configs/gait3d'/f"{source['sample_id']}.json").read_text())
    prof = profile(a.persona, a.number)
    report = {'clip_id': a.number, 'source_sample': source, 'parameters': {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
              'gait3d_source_root': str(data_root(a.gait3d_root)),
              'source_profile_input': 'frozen_extracted_history_features_not_live_query_motion',
              'actor_profile_scope': 'history_only_actor_v1',
              'subtask': SUBTASK, 'subtask_label': SUBTASK_LABEL,
              'scope': 'AUTHORED_G1_HARNESS_STEPPING_IN_PLACE_PHYSX_EXECUTION', 'source_motion_played': False,
              'source_scene_fidelity_claim': False, 'free_walking_claim': False, 'locomotion_or_balance_claim': False,
              'task_outcome': 'NOT_EVALUABLE', 'persona_kind': 'source_history' if a.persona == 'S' else 'designed_not_source',
              'control': 'joint_position_drive_targets_only', 'implementation_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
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
        from scipy.spatial.transform import Rotation
        from interaction_scoring import score, signal
        spec = build_scene(a.out/'initial.usda'); (a.out/'scene.json').write_text(json.dumps(spec, indent=2))
        SimulationManager.enable_usd_notice_handler(True)
        omni.usd.get_context().open_stage(str(a.out/'initial.usda'))
        for _ in range(8): app.update()
        world = World(physics_dt=1/RATE, rendering_dt=1/RATE, physics_prim_path='/World/Physics', device='cpu')
        robot = world.scene.add(Articulation(spec['pelvis'], name='g1'))
        paths = sorted(spec['links'].values())
        bodies = world.scene.add(RigidPrim(paths, name='measured_robot_links', reset_xform_properties=False))
        world.reset(); names = list(robot.dof_names)
        q = np.zeros((1, len(names)), np.float32)
        robot.set_joint_positions(q); robot.set_joint_velocities(q); robot.set_joint_position_targets(q)
        report['joint_names'] = names
        clock = 0.; phase = 'initial_settle'; tick = 0
        sim = omni.physx.get_physx_simulation_interface()

        def sample():
            pos, quat = bodies.get_world_poses()
            pelvis = paths.index(spec['pelvis'])
            inverse = Rotation.from_quat(quat[pelvis, [1, 2, 3, 0]]).inv()
            feet = {s: inverse.apply(pos[paths.index(spec['feet'][s])]-pos[pelvis]).tolist() for s in SIDES}
            f = {'t': clock, 'phase': phase, 'joint_positions_rad': robot.get_joint_positions()[0].tolist(), 'feet': feet,
                 'pelvis_world_m': pos[pelvis].tolist(), 'links': {n: pos[i].tolist() for i, n in enumerate(paths)},
                 'bodies': {n: {'position': pos[i].tolist(), 'quaternion_wxyz': quat[i].tolist()} for i, n in enumerate(paths)}}
            if not trace or clock > trace[-1]['t']+1e-9:
                trace.append(f); frames.append({'t': clock, 'measurements': {'foot_positions': signal(feet, 'm')}})
            return f

        def advance(command, label):
            nonlocal clock, tick, phase
            phase = label; robot.set_joint_position_targets(np.array([command], np.float32))
            sim.simulate(1/RATE, clock); sim.fetch_results(); clock += 1/RATE; tick += 1
            if tick % SAMPLE_EVERY == 0: sample()

        for _ in range(RATE): advance(q[0], 'initial_settle')
        first = sample()
        leg = float(np.mean([np.linalg.norm(np.subtract(first['links'][c[0]], first['links'][c[1]]))
                             + np.linalg.norm(np.subtract(first['links'][c[1]], first['links'][c[2]])) for c in spec['leg_chain'].values()]))
        initial = {'t': first['t'], 'measurements': {'foot_positions': signal(first['feet'], 'm'), 'leg_length': signal(leg, 'm')}}
        settle_end = first['t']
        env = GaitEnvironment(robot, advance, sample, trace, leg, a.out, prof, source, settle_end)
        task_key = f'v2d_clip{a.number}_step_in_place'
        if a.mode == 'astra':
            if not a.planner_spool: raise ValueError('--planner-spool required for Astra')
            from v2d_autonomous_policy import AutonomousPlanner, run_loop
            task = {'key': task_key, 'clip_id': a.number, 'instruction': 'Step in place (the pelvis is fixed on a harness).',
                    'subtask': SUBTASK_LABEL, 'task_group': config['task_group_id'],
                    'allowed_skills': list(SKILLS), 'skill_interface': SKILLS, 'persona': actor_profile(prof), 'source_user': source,
                    'criteria': config,
                    'execution_contract': ('Choose gait parameters and step counts yourself. The task needs at least 6 alternating steps, '
                                           'each with |left-right| foot separation at the step >= 0.3 x measured leg length, a swing foot rising '
                                           '>= 0.02 m, measured cadence 60-140 steps/min, then feet together and still for the final 0.5 s. '
                                           'EVERY walk counts toward the task: a single non-qualifying step anywhere fails it, so do not use '
                                           'exploratory walks with small steps. On this harness the stepping centre sits about 5 cm behind the pelvis; '
                                           'step_length_leg_ratio below about 0.45 usually leaves the leading foot too close to the pelvis for a real step. '
                                           'Satisfy the persona too, judged from measured robot state (not commanded values): designed A/B on '
                                           'measured cadence; source persona S on gait features of your LAST walk only, so posture may be corrected '
                                           'in a later walk whose steps are also real. No reference playback.'),
                    'scope': report['scope'], 'budget': {'max_actions': 30, 'max_decisions': 8, 'max_sim_seconds': 60}}
            planner = AutonomousPlanner(a.planner_spool, task, response_schema(), max_decisions=8)
            outcome = run_loop(env, planner, max_actions=30, max_sim_seconds=60)
            report['autonomous_status'] = outcome['status']; report['astra_decisions'] = planner.decisions
        else:
            def record(action):
                before = clock; result = env.execute(action)
                env.record(env.events+[{'index': len(env.events), 'start_s': before, 'end_s': clock, 'action': action, 'result': result,
                                       'request_id': 'scripted_control_not_Astra'}])
            if a.persona == 'S' and a.mode in ('positive', 'wrong_persona'):
                target = prof['target']
                if a.mode == 'wrong_persona':  # aim at the other user history farthest from this user's own
                    from gait3d_source_persona import distance
                    far = max(prof['wrong_user_histories'], key=lambda n: distance(prof['wrong_user_histories'][n], target, prof))
                    target = prof['wrong_user_histories'][far]; report['wrong_persona_target_video_id'] = int(far)
                report['source_controller_iterations'] = source_controller(env, record, target)
            else:
                for action in scripted_actions(a.mode, a.persona, prof):
                    record(action)
            report['autonomous_status'] = 'SCRIPTED_COMPONENT_VALIDATION_NOT_ASTRA'
        window = {'start_s': settle_end+1e-6, 'end_s': clock}  # initial sample strictly precedes the window
        scored, bound, data = score({'number': a.number, 'goals': {}, 'checker': 'gait_stepping'}, config, initial, frames, window)
        steps = step_measurements(trace, leg, settle_end)
        report.update(physics_validation='PASS', task_outcome=scored['outcome'], scoring=scored, measured_leg_length_m=leg,
                      measured_steps=steps, pelvis_drift_m=float(np.max(np.linalg.norm(np.subtract([f['pelvis_world_m'] for f in trace], trace[0]['pelvis_world_m']), axis=1))),
                      persona=persona_score(steps, a.persona, prof, scored['outcome'] == 'PASS', trace))
        (a.out/'bound_config.json').write_text(json.dumps(bound, indent=2)); (a.out/'scorer_input.json').write_text(json.dumps(data))
    except Exception as exc:
        report.update(error=repr(exc), traceback=traceback.format_exc(), physics_validation='FAIL'); print(report['traceback'], flush=True)
    finally:
        # An inference error can happen after real accepted actions. Preserve
        # those decisions without treating a rejected reply as an executed one.
        if planner:
            report['astra_decisions'] = planner.decisions
        (a.out/'trace.json').write_text(json.dumps(trace)); (a.out/'measurements.json').write_text(json.dumps(frames))
        (a.out/'verification.json').write_text(json.dumps(report, indent=2))
        if planner: planner.close(report.get('autonomous_status', 'failed'))
        print('GAIT_RESULT', json.dumps({k: report.get(k) for k in ('clip_id', 'task_outcome', 'physics_validation', 'autonomous_status')}
                                        | {'persona': (report.get('persona') or {}).get('outcome')}), flush=True)
        app.close()
    return 0 if report.get('physics_validation') == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
