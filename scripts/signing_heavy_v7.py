"""Candidate MEB AĞIR authored manual task; independent physical gate required.

Open palms face upward while both hands lower from shoulder height to the
lower-torso proxy. No real payload, force, language fluency or persona claim.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from signing_tid_v5 import observe as measured_hands, LANDMARKS
from signing_measured_v2 import unit, rotation, sha
from signing_phases_v5 import phases

ROOT = Path(os.environ.get('PRB_RUNTIME_ROOT', Path(__file__).resolve().parents[1]))
VERSION = 'TID-AGIR-BILATERAL-LOWER-7.0'


def observe(trace, verification):
    series = measured_hands(trace, verification)
    names = [Path(x).name for x in verification['link_paths']]
    landmarks = json.loads(LANDMARKS.read_text())
    mesh = next(x for x in landmarks['mesh_landmarks'] if x['path'].endswith('/torso_link/torso_link'))
    corners = np.asarray(mesh['bbox_corners_in_torso'])
    lo, hi = corners.min(0), corners.max(0)
    for raw, f in zip(trace, series):
        p = dict(zip(names, map(np.array, raw['link_positions_m'])))
        q = dict(zip(names, raw['link_quaternions_wxyz']))
        width = f['shoulder_width_m']
        lateral = unit(p['left_shoulder_pitch_link'] - p['right_shoulder_pitch_link'])
        up = np.asarray(f['head_center_m']) - p['pelvis']
        up = unit(up - lateral * (up @ lateral))
        midpoint = (p['left_shoulder_pitch_link'] + p['right_shoulder_pitch_link']) / 2
        shoulder_z = float((midpoint - p['pelvis']) @ up / width)
        f['shoulder_height_body_widths'] = shoulder_z
        for side, h in f['hands'].items():
            radial = unit(p[side + '_index_PP'] - p[side + '_pinky_PP'])
            palm_span = float(np.linalg.norm(p[side + '_index_PP'] - p[side + '_pinky_PP']))
            distal = unit(p[side + '_middle_PP'] - p[side + '_hand_C_MC'])
            distal = unit(distal - radial * (radial @ distal))
            digits = ['index', 'middle', 'ring', 'pinky']
            alignment = [float(unit(p[side + '_' + d + '_fingertip'] - p[side + '_' + d + '_PP']) @ distal) for d in digits]
            tips = [p[side + '_' + d + '_fingertip'] for d in digits]
            gaps = [float(np.linalg.norm(b - a) / palm_span) for a, b in zip(tips, tips[1:])]
            thumb = h['thumb_tip_palm_span']
            h['heavy_open_five'] = bool(
                all(h['digits'][d]['curvature_deg'] <= 45 and h['digits'][d]['reach_ratio'] >= .8 for d in ['thumb', *digits])
                and min(alignment) >= .25 and min(gaps) >= .1
                and thumb[0] >= .5 and abs(thumb[2]) <= .5)
            h['open_tip_distal_alignment_min'] = min(alignment)
            h['adjacent_tip_gap_min_span'] = min(gaps)
            local = rotation(q['torso_link']).T @ (p[side + '_hand_C_MC'] - p['torso_link'])
            h['heavy_front_band'] = bool(hi[0] - .1 * width <= local[0] <= hi[0] + 1.5 * width and abs(local[1]) <= 1.25 * width)
            h['heavy_shoulder_height'] = bool(abs(h['palm_body'][2] - shoulder_z) <= .15)
            h['heavy_side'] = bool(h['palm_body'][1] >= .2 if side == 'left' else h['palm_body'][1] <= -.2)
            h['heavy_manual_pose'] = bool(h['heavy_open_five'] and h['palm_normal_body'][2] >= .85 and h['heavy_front_band'] and h['heavy_side'])
    return series


def check(series):
    if len(series) < 15:
        raise ValueError('insufficient measured frames')
    t = np.asarray([f['t'] for f in series], float)
    if not np.isfinite(t).all() or not np.allclose(np.diff(t), 1 / 30, atol=1e-6):
        raise ValueError('finite 30fps measurements required')
    positions = {side: np.asarray([f['hands'][side]['palm_body'] for f in series], float) for side in ['left', 'right']}
    if any(p.shape != (len(t), 3) or not np.isfinite(p).all() for p in positions.values()):
        raise ValueError('missing/nonfinite palm geometry')
    good = np.asarray([all(h['heavy_manual_pose'] for h in f['hands'].values()) for f in series])
    ready_pose = np.asarray([all(h['heavy_manual_pose'] and h['heavy_shoulder_height'] for h in f['hands'].values()) for f in series])
    quiet = np.ones(len(t) - 1, bool)
    for p in positions.values():
        quiet &= np.linalg.norm(np.diff(p, axis=0), axis=1) / np.diff(t) + .005 <= .04
    ready_window = None
    for i in range(len(t) - 5):
        if ready_pose[i:i + 6].all() and quiet[i:i + 5].all():
            ready_window = i
            break
    result = dict(version=VERSION, authored_task_success='FAIL', general_linguistic_recognition='NOT_VALIDATED', source_persona_success='N/A', terms={'shared_stationary_shoulder_ready': ready_window is not None}, metrics={})
    if ready_window is None:
        return result
    mask = np.zeros(len(t), bool)
    mask[ready_window:ready_window + 6] = True
    ready = ready_window + 5
    terms = result['terms']
    terms['open_palms_up_front_and_separate_throughout'] = bool(good[ready:].mean() >= .95)
    end_pose = all(all(h['heavy_manual_pose'] and h['abdomen_proxy'] for h in f['hands'].values()) for f in series[-3:])
    terms['both_end_at_abdomen'] = bool(end_pose)
    terms['final_quiescent_hold'] = bool(quiet[-3:].all() and good[-3:].all())
    strokes = {}
    for side, p in positions.items():
        phase = phases(t, p[:, [0, 2, 1]], mask)
        runs = phase['runs']
        terms[side + '_one_downward_stroke'] = bool(len(runs) == 1 and runs[0]['sign'] == -1)
        if len(runs) != 1:
            strokes[side] = dict(runs=runs)
            continue
        a, b = runs[0]['first'], runs[0]['last']
        path = p[a:b + 1]
        drop = float(path[0, 2] - path[-1, 2])
        duration = float(t[b] - t[a])
        horizontal = np.ptp(path[:, :2], axis=0)
        terms[side + '_nonzero_lowering'] = bool(drop >= .4)
        terms[side + '_vertical_dominance'] = bool(np.max(horizontal) <= .5 * drop)
        terms[side + '_bounded_duration'] = bool(.3 <= duration <= 3.)
        terms[side + '_no_upward_backtrack'] = bool(np.max(path[:, 2] - np.minimum.accumulate(path[:, 2])) <= .05)
        terms[side + '_final_hold'] = bool(len(t) - 1 - b >= 3)
        strokes[side] = dict(runs=runs, onset_s=float(t[a]), end_s=float(t[b]), duration_s=duration, drop_widths=drop, horizontal_ranges_widths=horizontal.tolist())
    if all('onset_s' in x for x in strokes.values()):
        l, r = strokes['left'], strokes['right']
        terms['bilateral_onset'] = abs(l['onset_s'] - r['onset_s']) <= .2
        terms['bilateral_completion'] = abs(l['end_s'] - r['end_s']) <= .25
        low = min(l['drop_widths'], r['drop_widths'])
        terms['bilateral_extent'] = bool(low > 0 and max(l['drop_widths'], r['drop_widths']) / low <= 1.5)
    else:
        terms['bilateral_valid_strokes'] = False
    result['terms'] = {k: bool(v) for k, v in terms.items()}
    result['metrics'] = dict(ready_s=float(t[ready]), pose_fraction=float(good[ready:].mean()), strokes=strokes)
    if all(result['terms'].values()):
        result['authored_task_success'] = 'PASS*'
    return result


def evaluate(run, out):
    run, out = Path(run), Path(out)
    v = json.loads((run / 'verification.json').read_text())
    if v.get('mode') == 'astra':
        row = next(x for x in json.loads((ROOT / 'motion_player/index.json').read_text())['samples'] if x['number'] == v['clip'])
        if row['dataset'] != 'autsl' or row['action'] != 'heavy':
            raise ValueError('wrong language/class binding')
    if v['status'] != 'EXECUTED' or v['pose_updates_after_reset'] != 0:
        raise ValueError('invalid physical episode')
    trace = json.loads((run / 'trace.json').read_text())
    series = observe(trace, v)
    r = check(series)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'timeseries.json').write_text(json.dumps(series, allow_nan=False))
    r.update(checker_sha256=sha(__file__), phase_module_sha256=sha(Path(__file__).with_name('signing_phases_v5.py')), trace_sha256=sha(run / 'trace.json'), verification_sha256=sha(run / 'verification.json'), timeseries_sha256=sha(out / 'timeseries.json'), landmarks_sha256=sha(LANDMARKS))
    (out / 'result.json').write_text(json.dumps(r, indent=2))
    return r


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--out', required=True)
    a = parser.parse_args()
    print(json.dumps(evaluate(a.run, a.out)))
