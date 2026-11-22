"""Scripted gesture controls: every pose is scored by every gesture checker and binds driver/checker hashes.

Each positive runs the full cycle people perform: raise, hold, lower. It must pass only its own gesture.
Idle, open-hand, fist, near-miss poses and the other gestures are the negative controls, so a checker that accepts any motion or the wrong hand shape fails this gate. No model is used.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from components_runtime import resolve_runtime
from v2d_g1_gesture_score import score

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'outputs/v2d_tasks/_g1_gesture_dev'
GESTURES = ('thumb_up', 'thumb_down', 'ok', 'victory', 'hush', 'flick_hair', 'snap')


def fold(side='right', fingers=('index', 'middle', 'ring', 'pinky')):
    return {f'{side}_{f}_{j}': v for f in fingers for j, v in (('MCP_FE', 1.45), ('PIP', 1.5), ('DIP', 1.0))}


THUMB_FOLDED = dict(right_thumb_CMC_FE=1.2, right_thumb_MCP_FE=.6, right_thumb_IP=1.0)
ARM_UP = dict(right_wrist_roll_joint=1.57, right_elbow_joint=-.8)
OPEN = {f'right_{f}_{j}': 0. for f in ('thumb', 'index', 'middle', 'ring', 'pinky') for j in (('CMC_FE', 'MCP_FE', 'IP', 'CMC_AA') if f == 'thumb' else ('MCP_FE', 'PIP', 'DIP', 'MCP_AA'))}
REST = dict(OPEN, right_shoulder_pitch_joint=0., right_shoulder_roll_joint=-.15, right_shoulder_yaw_joint=0., right_elbow_joint=1.4,
            right_wrist_roll_joint=0., right_wrist_pitch_joint=0., right_wrist_yaw_joint=0.)
HUSH = dict(right_shoulder_pitch_joint=.068, right_shoulder_roll_joint=-.366, right_shoulder_yaw_joint=.174, right_elbow_joint=-.773,
            right_wrist_roll_joint=1.57, right_wrist_pitch_joint=.523, right_wrist_yaw_joint=.842, **THUMB_FOLDED, **fold(fingers=('middle', 'ring', 'pinky')))
FLICK_REACH = {"right_shoulder_pitch_joint": 0.43, "right_shoulder_roll_joint": 0.213, "right_shoulder_yaw_joint": -0.604, "right_elbow_joint": -0.898, "right_wrist_roll_joint": 0.488, "right_wrist_pitch_joint": -1.399, "right_wrist_yaw_joint": 0.607}
FLICK_AWAY = dict(FLICK_REACH, right_shoulder_roll_joint=FLICK_REACH['right_shoulder_roll_joint']-.5, right_wrist_yaw_joint=FLICK_REACH['right_wrist_yaw_joint']-.8)
PINCH = dict(ARM_UP, right_thumb_CMC_FE=1.3, right_thumb_MCP_FE=.6, right_thumb_IP=.9, right_thumb_CMC_AA=-.2, right_middle_MCP_FE=.7, right_middle_PIP=1.2, right_middle_DIP=.4)
SNAP = dict(right_middle_MCP_FE=1.5, right_middle_PIP=1.6, right_middle_DIP=1.2, right_thumb_CMC_FE=.2, right_thumb_MCP_FE=0., right_thumb_IP=.1)
LOWER = dict(targets=REST, seconds=2.)


def cycle(targets, seconds=1.5, hold=1.5):
    return [dict(targets=targets, seconds=seconds), dict(skill='hold', seconds=hold), LOWER]


# name: (steps, the one gesture that must pass, or None when every gesture must fail)
POSES = {
    'thumb_up': (cycle(dict(ARM_UP, **fold())), 'thumb_up'),
    'thumb_down': (cycle(dict(right_wrist_roll_joint=-1.57, right_elbow_joint=1.1, right_shoulder_pitch_joint=-.4, **fold())), 'thumb_down'),
    'ok': (cycle(dict(ARM_UP, right_thumb_CMC_FE=1.0, right_thumb_MCP_FE=.6, right_thumb_IP=.8, right_thumb_CMC_AA=-.2,
                      right_index_MCP_FE=.8, right_index_PIP=1.1, right_index_DIP=.4)), 'ok'),
    'victory': (cycle(dict(ARM_UP, right_index_MCP_AA=-.3, right_middle_MCP_AA=.3, **THUMB_FOLDED, **fold(fingers=('ring', 'pinky')))), 'victory'),
    'hush': (cycle(HUSH, seconds=2.5), 'hush'),
    'flick_hair': ([dict(targets=FLICK_REACH, seconds=2.5), dict(skill='hold', seconds=.4), dict(targets=FLICK_AWAY, seconds=.8), LOWER], 'flick_hair'),
    'snap': ([dict(targets=PINCH, seconds=2.), dict(skill='hold', seconds=.5), dict(targets=SNAP, seconds=.2), dict(skill='hold', seconds=.5), LOWER], 'snap'),
    'fist': (cycle(dict(ARM_UP, **THUMB_FOLDED, **fold())), None),
    'open_hand': (cycle(dict(ARM_UP)), None),
    'fingers_only_at_rest': (cycle(fold()), None),
    'no_action': ([dict(skill='hold', seconds=1.5)], None),
    'hush_at_chest': (cycle(dict(ARM_UP, **THUMB_FOLDED, **fold(fingers=('middle', 'ring', 'pinky')))), None),
    'flick_reach_only': (cycle(FLICK_REACH, seconds=2.5), None),
    'flick_far_from_head': ([dict(targets=dict(ARM_UP), seconds=1.5), dict(targets=dict(right_shoulder_roll_joint=-.7), seconds=.8), LOWER], None),
    'snap_pinch_only': (cycle(PINCH), None),
    'snap_slow_release': ([dict(targets=PINCH, seconds=2.), dict(skill='hold', seconds=.5), dict(targets=SNAP, seconds=3.), LOWER], None),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=BASE/'controls')
    p.add_argument('--only', nargs='*')
    p.add_argument('--rescore', action='store_true', help='Rescore saved traces of an unchanged driver with the current checker')
    a = p.parse_args()
    runtime = resolve_runtime(ROOT); env = runtime.environment(ROOT/'scripts'); a.out.mkdir(parents=True, exist_ok=a.rescore)
    rows = []
    for name, (steps, expected) in POSES.items():
        if a.only and name not in a.only:
            continue
        run = a.out/name
        sequence = a.out/f'{name}.sequence.json'
        sequence.write_text(json.dumps(steps))
        if a.rescore:
            assert json.loads((run/'verification.json').read_text())['driver_sha256'] == sha(ROOT/'scripts/v2d_g1_gesture_control.py')
        else:
            with runtime.lock(), (a.out/f'{name}.log').open('x') as log:
                subprocess.run(runtime.command([ROOT/'scripts/v2d_g1_gesture_control.py', '--clip', 649, '--gesture', expected or 'thumb_up', '--instruction', 'scripted control',
                                                '--out', run, '--mode', 'sequence', '--sequence', sequence]), cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        trace, events = json.loads((run/'trace.json').read_text()), json.loads((run/'events.json').read_text())
        verdicts = {g: score(trace, g, events) for g in GESTURES}
        passed = [g for g, v in verdicts.items() if v['outcome'] == 'PASS']
        ok = passed == ([expected] if expected else [])
        rows.append(dict(name=name, expected=expected, passed=passed, matches_expectation=ok, hold_s={g: round(v['hold_s'], 3) for g, v in verdicts.items()}))
        print(json.dumps(rows[-1]), flush=True)
    summary = dict(status='PASS_CONTROLS' if all(r['matches_expectation'] for r in rows) and not a.only else 'FAIL_CONTROLS', controls=rows,
                   driver_sha256=sha(ROOT/'scripts/v2d_g1_gesture_control.py'), checker_sha256=sha(ROOT/'scripts/v2d_g1_gesture_score.py'))
    (a.out/'gesture_controls.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(summary['status'])


if __name__ == '__main__':
    sys.exit(main())
