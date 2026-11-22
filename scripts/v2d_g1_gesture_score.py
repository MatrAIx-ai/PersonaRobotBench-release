"""Independent checker for G1 + Sharpa hand gestures, from measured link positions only.

Thresholds are declared in THRESHOLDS and validated with correct, idle and wrong-gesture controls before
any model episode. A static gesture passes only if a measured pose satisfying every term persists for
HOLD_S; flick_hair and snap are ordered motions. Static gestures accept either hand, because NTU skeletons
establish no finger detail or required hand. The robot has no mouth, hair or sound: MOUTH and HEAD_SIDE are
declared proxies measured from the head mesh, relative to torso_link, which is fixed because the waist is
not controlled. flick_hair therefore measures the hand path and snap the finger kinematics only.
"""
import argparse
import json
from pathlib import Path

import numpy as np

FINGERS = ('index', 'middle', 'ring', 'pinky')
THRESHOLDS = dict(extended_min=.90, folded_max=.72, thumb_axis_cos_min=.80, pinch_max_m=.03, victory_spread_min_m=.035,
                  palm_forward_min_m=.10, palm_above_torso_min_m=-.10, hold_s=.5, hold_motion_max_m=.02,
                  mouth_max_m=.05, index_up_cos_min=.70, face_surface_x_m=.06, head_reach_max_m=.08, flick_sweep_min_m=.115,
                  flick_window_s=1.5, flick_height_min_m=.30, snap_pinch_max_m=.03, snap_pinch_hold_s=.2, snap_release_s=.6, snap_close_min_m=.025,
                  snap_separation_min_m=.05, snap_tip_speed_min_m_s=.35)
# Measured from the head_link mesh bounds, relative to torso_link.
MOUTH = np.array([.078, 0., .343])
HEAD_SIDE = np.array([0., .078, .384])
HOLD_S = THRESHOLDS['hold_s']


def norm(v):
    return np.linalg.norm(v, axis=-1)


def chain(row, side, names):
    return [np.asarray(row['links'][f'{side}_{n}']) for n in names]


def straightness(points):
    length = sum(norm(b-a) for a, b in zip(points, points[1:]))
    return float(norm(points[-1]-points[0])/length)


def hand_metrics(row, side):
    fingers = {f: straightness(chain(row, side, [f'{f}_PP', f'{f}_MP', f'{f}_DP', f'{f}_fingertip'])) for f in FINGERS}
    thumb_points = chain(row, side, ['thumb_MC', 'thumb_PP', 'thumb_DP', 'thumb_fingertip'])
    tips = {f: np.asarray(row['links'][f'{side}_{f}_fingertip']) for f in (*FINGERS, 'thumb')}
    direction = thumb_points[-1]-thumb_points[1]
    palm = np.asarray(row['links'][f'{side}_hand_C_MC'])
    torso = np.asarray(row['links']['torso_link'])
    index_tip = tips['index']-torso
    index_points = chain(row, side, ['index_PP', 'index_fingertip'])
    index_axis = index_points[1]-index_points[0]
    return dict(mouth_m=float(norm(index_tip-MOUTH)), index_up_cos=float(index_axis[2]/norm(index_axis)), index_tip_x_m=float(index_tip[0]),
                fingers=fingers, thumb_straightness=straightness(thumb_points), thumb_up_cos=float(direction[2]/norm(direction)),
                pinch_m=float(norm(tips['thumb']-tips['index'])), spread_m=float(norm(tips['index']-tips['middle'])),
                palm_forward_m=float(palm[0]-row['links']['torso_link'][0]), palm_above_torso_m=float(palm[2]-row['links']['torso_link'][2]), tip_vector=np.concatenate([tips[f] for f in tips]))


def terms(gesture, m):
    t = THRESHOLDS
    extended = {f: m['fingers'][f] >= t['extended_min'] for f in FINGERS}
    folded = {f: m['fingers'][f] <= t['folded_max'] for f in FINGERS}
    result = dict(hand_in_front=m['palm_forward_m'] >= t['palm_forward_min_m'], hand_raised=m['palm_above_torso_m'] >= t['palm_above_torso_min_m'])
    if gesture in ('thumb_up', 'thumb_down'):
        result.update(four_fingers_folded=all(folded.values()), thumb_extended=m['thumb_straightness'] >= t['extended_min'],
                      thumb_direction=(m['thumb_up_cos'] if gesture == 'thumb_up' else -m['thumb_up_cos']) >= t['thumb_axis_cos_min'])
    elif gesture == 'ok':
        result.update(thumb_index_pinch=m['pinch_m'] <= t['pinch_max_m'], other_three_extended=all(extended[f] for f in FINGERS[1:]))
    elif gesture == 'victory':
        result.update(index_middle_extended=extended['index'] and extended['middle'], index_middle_spread=m['spread_m'] >= t['victory_spread_min_m'],
                      ring_pinky_folded=folded['ring'] and folded['pinky'], thumb_not_extended=m['thumb_straightness'] < t['extended_min'])
    elif gesture == 'hush':
        result.update(index_extended=extended['index'], other_three_folded=all(folded[f] for f in FINGERS[1:]), index_at_mouth=m['mouth_m'] <= t['mouth_max_m'],
                      index_vertical=m['index_up_cos'] >= t['index_up_cos_min'], index_outside_head=m['index_tip_x_m'] >= t['face_surface_x_m'])
    else:
        raise ValueError(gesture)
    return result


def flick(trace, side):
    """The hand reaches the side of the head, then sweeps backward or outward away from the face within the window."""
    t = THRESHOLDS
    sign = 1. if side == 'left' else -1.
    target = HEAD_SIDE*[1., sign, 1.]
    times = np.array([r['t'] for r in trace])
    tips = np.array([np.asarray(r['links'][f'{side}_middle_fingertip'])-r['links']['torso_link'] for r in trace])
    near = norm(tips-target) <= t['head_reach_max_m']
    best = 0.
    # The sweep is measured from the moment the hand leaves the side of the head.
    for i in np.flatnonzero(near[:-1] & ~near[1:]):
        later = (times > times[i]) & (times <= times[i]+t['flick_window_s'])
        if later.any():
            # Only motion at head height counts: lowering the hand afterwards is not a flick.
            high = tips[later][:, 2] >= t['flick_height_min_m']
            if high.any():
                delta = tips[later][high]-tips[i]
                best = max(best, float(np.max(np.maximum(-delta[:, 0], sign*delta[:, 1]))))
    checks = dict(hand_reached_head_side=bool(near.any()), hand_swept_away=best >= t['flick_sweep_min_m'])
    return checks, dict(sweep_m=best, closest_head_side_m=float(norm(tips-target).min()))


def snap(trace, side):
    """Thumb and middle fingertips press together, then the middle finger drives fast into the palm as they part."""
    t = THRESHOLDS
    times = np.array([r['t'] for r in trace])
    thumb, middle, palm = [np.array([r['links'][f'{side}_{n}'] for r in trace]) for n in ('thumb_fingertip', 'middle_fingertip', 'hand_C_MC')]
    pinch, to_palm = norm(thumb-middle), norm(middle-palm)
    speed = np.r_[0., norm(np.diff(middle, axis=0))/np.diff(times)]
    best = dict(pinch_s=0., closure_m=0., separation_m=0., peak_tip_speed_m_s=0.)
    start = None
    for i, close in enumerate(pinch <= t['snap_pinch_max_m']):
        if close and start is None:
            start = i
        if start is not None and (not close or i == len(pinch)-1):
            later = (times > times[i]) & (times <= times[i]+t['snap_release_s'])
            held = float(times[i]-times[start])
            if later.any() and held >= best['pinch_s']:
                best = dict(pinch_s=held, closure_m=float(to_palm[i]-to_palm[later].min()), separation_m=float(pinch[later].max()), peak_tip_speed_m_s=float(speed[later].max()))
            start = None
    checks = dict(thumb_middle_pressed=best['pinch_s'] >= t['snap_pinch_hold_s'], middle_closed_on_palm=best['closure_m'] >= t['snap_close_min_m'],
                  fingertips_parted=best['separation_m'] >= t['snap_separation_min_m'], fast_release=best['peak_tip_speed_m_s'] >= t['snap_tip_speed_min_m_s'])
    return checks, best


def score(trace, gesture, events):
    t = THRESHOLDS
    if gesture in ('flick_hair', 'snap'):
        moved = any(e['action']['skill'] == 'move_joints' and e['result']['status'] == 'success' for e in events)
        rows = [(s, *(flick if gesture == 'flick_hair' else snap)(trace, s)) for s in ('right', 'left')]
        side, checks, metrics = max(rows, key=lambda x: sum(x[1].values()))
        checks = dict(checks, actual_robot_actions=moved)
        return dict(gesture=gesture, outcome='PASS' if all(checks.values()) else 'FAIL', checks=checks, thresholds=t, side=side, hold_s=0., failed=[k for k, v in checks.items() if not v], final=metrics)
    best = dict(side=None, hold_s=0., failed=None, final=None)
    moved = [e for e in events if e['action']['skill'] in ('move_joints',) and e['result']['status'] == 'success']
    for side in ('right', 'left'):
        rows = [(r['t'], hand_metrics(r, side)) for r in trace]
        run = []
        longest = 0.
        held = None
        for time, m in rows:
            ok = all(terms(gesture, m).values())
            if ok:
                held = m
            if ok and run and norm(m['tip_vector']-run[0]).max() > t['hold_motion_max_m']:
                run = [m['tip_vector']]; start = time
            elif ok:
                if not run:
                    start = time
                run.append(m['tip_vector'])
                longest = max(longest, time-start)
            else:
                run = []
        shown = held if held is not None else rows[-1][1]
        final = terms(gesture, shown)
        if longest > best['hold_s'] or best['side'] is None:
            best = dict(side=side, hold_s=float(longest), failed=[k for k, v in final.items() if not v],
                        final={k: v for k, v in shown.items() if k != 'tip_vector'})
    checks = dict(gesture_held=best['hold_s'] >= HOLD_S, actual_robot_actions=bool(moved), finite_measured_states=bool(trace))
    return dict(gesture=gesture, outcome='PASS' if all(checks.values()) else 'FAIL', checks=checks, thresholds=t, **best)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    a = p.parse_args()
    report = json.loads((a.run/'verification.json').read_text())
    result = score(json.loads((a.run/'trace.json').read_text()), report['gesture'], json.loads((a.run/'events.json').read_text()))
    (a.run/'gesture_results.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == '__main__':
    main()
