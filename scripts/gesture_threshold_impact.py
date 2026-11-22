"""Synthetic five-finger geometry for threshold sensitivity, never clip evidence."""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / 'work/persona-branch-review-20261008/success_check'
GROUPS = ('thumb_up', 'thumb_down', 'victory_sign')
FINGERS = ('thumb', 'index', 'middle', 'ring', 'little')


def landmarks(group, t):
    points = {}
    extended = ('index', 'middle') if group == 'victory_sign' else ('thumb',)
    for i, finger in enumerate(FINGERS):
        bend = .27 + .17 * math.sin(t * 2.6 + i * .17) if finger in extended else 1.15 + .24 * math.sin(t * 2 + i * .3)
        base = [(i - 2) * .021, 0, 0]
        if group == 'victory_sign' and finger in extended:
            base[0] = -.005 if finger == 'index' else .005
            spread = -.04 + .18 * (1 + math.sin(t * 1.8)) / 2
            tilt = spread * (-1 if finger == 'index' else 1)
        elif finger == 'thumb':
            tilt = .5 + .25 * math.sin(t * 2.1)
        else:
            tilt = 0
        sign = -1 if group == 'thumb_down' and finger == 'thumb' else 1
        axis = [math.sin(tilt), 0, sign * math.cos(tilt)]
        distal = [math.cos(bend) * axis[0], math.sin(bend), math.cos(bend) * axis[2]]
        middle = [b + .038 * a for b, a in zip(base, axis)]
        tip = [b + .032 * a for b, a in zip(middle, distal)]
        points[finger] = {'base': base, 'middle': middle, 'tip': tip}
    return points


def prepare_trace(group):
    # Derive the geometric quantities using the actual upstream preprocessor.
    if str(CHECKER) not in sys.path:
        sys.path.insert(0, str(CHECKER))
    from preprocessing.hand_gesture import prepare
    times = [i / 30 for i in range(121)]
    frames = [landmarks(group, t) for t in times]

    class GeometryContext:
        config = {'task_group_id': group}

        def param(self, name, **kwargs):
            return {'straight_angle_max_rad': .35, 'folded_angle_min_rad': .9,
                    'vertical_alignment_min': .85, 'tip_separation_min_m': .025}[name]

        def series(self, name, unit, **kwargs):
            assert name == 'finger_joints' and unit == 'm'
            return frames

        def invalid(self, code, message):
            raise ValueError(code + ': ' + message)

    state = prepare(GeometryContext())
    return {'source': 'SYNTHETIC_GEOMETRY_DEMO', 'times_s': times, 'finger_joints': frames,
            'extended': state.extended, 'folded_fingers': state.folded_fingers,
            'metrics': [{'extended_max': max(f.angles[k] for k in state.extended),
                         'folded_min': min(f.angles[k] for k in state.folded_fingers),
                         'angles': f.angles, 'vertical': f.vertical, 'tip_separation': f.tip_separation}
                        for f in state.frames]}


def build_payload(catalog, overrides):
    clips = [r for r in catalog['samples'] if r['checker'] == 'hand_gesture' and r['task_group'] in GROUPS]
    return {'schema_version': 1, 'criteria_commit': catalog['criteria_commit'],
            'scope': 'NO_OBJECT_INTERACTION', 'clips': clips, 'overrides': overrides,
            'traces': {group: prepare_trace(group) for group in GROUPS},
            'measurement_status': 'Real clip full finger geometry unavailable; synthetic sensitivity only.'}
