"""Candidate authored MEB AĞAÇ manual form, not general TID recognition.

Five-finger fans, palms forward and fingers up; one coordinated up/down cycle
from shoulder level into the released head-center band and back.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from signing_heavy_v7 import observe as base_observe
from signing_tid_v5 import LANDMARKS
from signing_measured_v2 import unit, sha
from signing_phases_v5 import phases

ROOT = Path(os.environ.get('PRB_RUNTIME_ROOT', Path(__file__).resolve().parents[1]))
VERSION = 'TID-AGAC-FIVE-FAN-UP-DOWN-10.0'


def observe(trace, verification):
    series = base_observe(trace, verification)
    names = [Path(x).name for x in verification['link_paths']]
    for raw, f in zip(trace, series):
        p = dict(zip(names, map(np.asarray, raw['link_positions_m'])))
        lateral = unit(p['left_shoulder_pitch_link'] - p['right_shoulder_pitch_link'])
        up = np.asarray(f['head_center_m']) - p['pelvis']
        up = unit(up - lateral * (up @ lateral))
        head_z = float((np.asarray(f['head_center_m']) - p['pelvis']) @ up / f['shoulder_width_m'])
        f['head_height_body_widths'] = head_z
        for side, h in f['hands'].items():
            radial = unit(p[side + '_index_PP'] - p[side + '_pinky_PP'])
            distal = unit(p[side + '_middle_PP'] - p[side + '_hand_C_MC'])
            distal = unit(distal - radial * (radial @ distal))
            axes = [unit(p[side + '_' + d + '_fingertip'] - p[side + '_' + d + '_PP']) for d in ['index', 'middle', 'ring', 'pinky']]
            angles = [float(np.arctan2(a @ radial, a @ distal)) for a in axes]
            h['fan_angles_rad'] = angles
            h['tree_finger_fan'] = bool(max(angles) - min(angles) >= np.radians(20)
                                      and all(a + .05 >= b for a, b in zip(angles, angles[1:])))
            h['tree_fingers_up'] = bool(min(float(a @ up) for a in axes) >= .7)
            z = h['palm_body'][2]
            side_ok = h['palm_body'][1] >= .4 if side == 'left' else h['palm_body'][1] <= -.4
            h['tree_manual_pose'] = bool(h['heavy_open_five'] and h['tree_finger_fan'] and h['tree_fingers_up']
                                        and h['palm_normal_body'][0] >= .85 and h['heavy_front_band'] and side_ok
                                        and f['shoulder_height_body_widths'] - .3 <= z <= head_z + .4)
            h['tree_shoulder_level'] = bool(h['heavy_shoulder_height'])
            h['tree_head_level'] = bool(abs(z - head_z) <= .3)
    return series


def merge_same_direction(runs):
    """Pauses cannot manufacture a new up/down word; genuine reversals remain."""
    merged = []
    for run in runs:
        if merged and run['sign'] == merged[-1]['sign']:
            merged[-1]['last'] = run['last']
        else:
            merged.append(dict(run))
    return merged


def check(series):
    if len(series) < 15:
        raise ValueError('insufficient measured frames')
    t = np.asarray([f['t'] for f in series], float)
    if not np.isfinite(t).all() or not np.allclose(np.diff(t), 1 / 30, atol=1e-6):
        raise ValueError('finite 30fps measurements required')
    palms = {side: np.asarray([f['hands'][side]['palm_body'] for f in series], float) for side in ['left', 'right']}
    if any(p.shape != (len(t), 3) or not np.isfinite(p).all() for p in palms.values()):
        raise ValueError('invalid palm coordinates')
    good = np.asarray([all(h['tree_manual_pose'] for h in f['hands'].values()) for f in series])
    shoulders = np.asarray([all(h['tree_manual_pose'] and h['tree_shoulder_level'] for h in f['hands'].values()) for f in series])
    high = np.asarray([all(h['tree_manual_pose'] and h['tree_head_level'] for h in f['hands'].values()) for f in series])
    quiet = np.ones(len(t) - 1, bool)
    for p in palms.values():
        quiet &= np.linalg.norm(np.diff(p, axis=0), axis=1) / np.diff(t) + .005 <= .04
    first = next((i for i in range(len(t) - 5) if shoulders[i:i + 6].all() and quiet[i:i + 5].all()), None)
    result = dict(version=VERSION, authored_task_success='FAIL', general_linguistic_recognition='NOT_VALIDATED',
                  source_persona_success='N/A', terms={'shared_stationary_shoulder_ready': first is not None}, metrics={})
    if first is None:
        return result
    ready = first + 5
    ready_mask = np.zeros(len(t), bool)
    ready_mask[first:first + 6] = True
    terms = result['terms']
    terms['five_fan_forward_up_pose_throughout'] = bool(good[ready:].mean() >= .95)
    terms['shared_upper_head_band'] = any(high[i:i + 3].all() for i in range(ready, len(t) - 2))
    terms['return_to_shoulder_level'] = bool(shoulders[-3:].all())
    terms['final_quiescent_hold'] = bool(quiet[-3:].all())
    strokes = {}
    for side, p in palms.items():
        raw = phases(t, p[:, [0, 2, 1]], ready_mask)['runs']
        runs = merge_same_direction(raw)
        terms[side + '_one_up_down_cycle'] = len(runs) == 2 and [r['sign'] for r in runs] == [1, -1]
        row = []
        for k, run in enumerate(runs):
            a, b = run['first'], run['last']
            path = p[a:b + 1]
            signed_height = path[:, 2] * run['sign']
            extent = float(signed_height[-1] - signed_height[0])
            duration = float(t[b] - t[a])
            horizontal = np.ptp(path[:, :2], axis=0)
            reverse = float(np.max(np.maximum.accumulate(signed_height) - signed_height))
            terms[f'{side}_stroke{k}_extent'] = extent >= .4
            terms[f'{side}_stroke{k}_vertical'] = np.max(horizontal) <= .5 * extent
            terms[f'{side}_stroke{k}_duration'] = .3 <= duration <= 3.
            terms[f'{side}_stroke{k}_no_reversal'] = reverse <= .05
            row.append(dict(direction=run['sign'], onset_s=float(t[a]), end_s=float(t[b]), extent_widths=extent,
                            duration_s=duration, horizontal_ranges_widths=horizontal.tolist(), backtrack_widths=reverse))
        terms[side + '_final_hold'] = bool(runs and len(t) - 1 - runs[-1]['last'] >= 3)
        strokes[side] = row
    if all(len(x) == 2 for x in strokes.values()):
        for k in range(2):
            l, r = strokes['left'][k], strokes['right'][k]
            terms[f'stroke{k}_bilateral_onset'] = abs(l['onset_s'] - r['onset_s']) <= .2
            terms[f'stroke{k}_bilateral_completion'] = abs(l['end_s'] - r['end_s']) <= .25
            low = min(l['extent_widths'], r['extent_widths'])
            terms[f'stroke{k}_bilateral_extent'] = low > 0 and max(l['extent_widths'], r['extent_widths']) / low <= 1.5
    else:
        terms['bilateral_valid_cycle'] = False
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
        if row['dataset'] != 'autsl' or row['action'] != 'tree':
            raise ValueError('wrong language/class binding')
    if v['status'] != 'EXECUTED' or v['pose_updates_after_reset'] != 0:
        raise ValueError('invalid physical episode')
    series = observe(json.loads((run / 'trace.json').read_text()), v)
    result = check(series)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'timeseries.json').write_text(json.dumps(series, allow_nan=False))
    result.update(checker_sha256=sha(__file__), phase_module_sha256=sha(Path(__file__).with_name('signing_phases_v5.py')),
                  trace_sha256=sha(run / 'trace.json'), verification_sha256=sha(run / 'verification.json'),
                  timeseries_sha256=sha(out / 'timeseries.json'), landmarks_sha256=sha(LANDMARKS))
    (out / 'result.json').write_text(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--out', required=True)
    a = parser.parse_args()
    print(json.dumps(evaluate(a.run, a.out)))
