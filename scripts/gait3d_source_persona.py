"""Gait3D source persona from a user's own walking history: extract, calibrate, verify.

One landmark-based extractor serves human SMPL24 joints and robot link poses,
both in a pelvis frame (x forward, y left, z up). Every feature is time-free
and scale-free because Gait3D releases no capture FPS:

  step_p90   90th percentile of |left-right ankle forward separation| / leg length
  knee_p10   10th percentile of knee flexion (deg) over both legs: stance knee bend
  elbow_med  median elbow flexion (deg) over both arms: arm carriage

The rule (feature subset, per-feature within-user scale and acceptance radius)
is chosen on the 25 development users OUTSIDE B10 only (`calibrate`). It is then
frozen and measured on the 25 held-out B10 users (`validate`): each recording is
compared with its own user's other recording (true acceptance) and with every
other user's recording (wrong-user acceptance). A recording's own motion never
enters its own support.
"""
import argparse
import datetime
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Appended, not prepended: scripts/task_registry.py must not shadow success_check's registry.
sys.path.append(str(ROOT/'scripts'))

B10 = range(49, 99)
RULE = ROOT/'reports/gait3d_source_persona_rule.json'
FEATURES = ('step_p90', 'width_med', 'knee_p90', 'knee_p10', 'arm_p90', 'elbow_med')
LANDMARKS = ('hip_l', 'hip_r', 'knee_l', 'knee_r', 'ankle_l', 'ankle_r',
             'shoulder_l', 'shoulder_r', 'elbow_l', 'elbow_r', 'wrist_l', 'wrist_r')
SMPL24 = dict(hip_l=1, hip_r=2, knee_l=4, knee_r=5, ankle_l=7, ankle_r=8,
              shoulder_l=16, shoulder_r=17, elbow_l=18, elbow_r=19, wrist_l=20, wrist_r=21)
# G1 link origins standing in for the same anatomical landmarks.
G1_LINKS = dict(hip_l='left_hip_pitch_link', hip_r='right_hip_pitch_link', knee_l='left_knee_link', knee_r='right_knee_link',
                ankle_l='left_ankle_roll_link', ankle_r='right_ankle_roll_link',
                shoulder_l='left_shoulder_roll_link', shoulder_r='right_shoulder_roll_link',
                elbow_l='left_elbow_link', elbow_r='right_elbow_link', wrist_l='left_wrist_yaw_link', wrist_r='right_wrist_yaw_link')


def _flexion(a, b, c):
    u, v = a-b, c-b
    cos = (u*v).sum(-1)/np.linalg.norm(u, axis=-1)/np.linalg.norm(v, axis=-1)
    return 180.-np.degrees(np.arccos(np.clip(cos, -1, 1)))


def features(points):
    """points: landmark -> [T,3] in a pelvis frame (x forward, y left, z up)."""
    p = {k: np.asarray(points[k], float) for k in LANDMARKS}
    if len({len(v) for v in p.values()}) != 1 or len(p['hip_l']) < 2:
        raise ValueError('Require equal-length landmark tracks with at least two frames')
    n = lambda v: np.linalg.norm(v, axis=-1)
    leg = float(np.median((n(p['hip_l']-p['knee_l'])+n(p['knee_l']-p['ankle_l'])
                           + n(p['hip_r']-p['knee_r'])+n(p['knee_r']-p['ankle_r']))/2))
    hip_width = float(np.median(n(p['hip_l']-p['hip_r'])))
    knee = np.concatenate([_flexion(p['hip_l'], p['knee_l'], p['ankle_l']), _flexion(p['hip_r'], p['knee_r'], p['ankle_r'])])
    elbow = np.concatenate([_flexion(p['shoulder_l'], p['elbow_l'], p['wrist_l']), _flexion(p['shoulder_r'], p['elbow_r'], p['wrist_r'])])
    return {'step_p90': float(np.percentile(np.abs(p['ankle_l'][:, 0]-p['ankle_r'][:, 0])/leg, 90)),
            'width_med': float(np.median(np.abs(p['ankle_l'][:, 1]-p['ankle_r'][:, 1])/hip_width)),
            'knee_p90': float(np.percentile(knee, 90)), 'knee_p10': float(np.percentile(knee, 10)),
            'arm_p90': float(np.percentile(np.abs(p['wrist_l'][:, 0]-p['wrist_r'][:, 0])/leg, 90)),
            'elbow_med': float(np.median(elbow)), 'frames': len(p['hip_l']), 'leg_length': leg}


def smpl_landmarks(joints):
    from gait3d_g1_retarget import display_coordinates
    world, _ = display_coordinates(np.asarray(joints, float))
    return {k: world[:, i] for k, i in SMPL24.items()}


def robot_landmarks(trace, phase_prefix='policy:walk'):
    """Pelvis-frame G1 landmarks from saved measured link poses during walking only."""
    from scipy.spatial.transform import Rotation
    rows = [f for f in trace if f['phase'].startswith(phase_prefix)]
    if len(rows) < 2:
        raise ValueError('No measured walking frames')
    pelvis = next(k for k in rows[0]['bodies'] if k.endswith('/pelvis'))
    by_name = {k.rsplit('/', 1)[-1]: k for k in rows[0]['bodies']}
    out = {k: [] for k in LANDMARKS}
    for f in rows:
        origin = np.asarray(f['bodies'][pelvis]['position'])
        inverse = Rotation.from_quat(np.asarray(f['bodies'][pelvis]['quaternion_wxyz'])[[1, 2, 3, 0]]).inv()
        for k, link in G1_LINKS.items():
            out[k].append(inverse.apply(np.asarray(f['bodies'][by_name[link]]['position'])-origin))
    return {k: np.asarray(v) for k, v in out.items()}


def _catalog():
    index = {s['number']: s for s in json.loads((ROOT/'motion_player/index.json').read_text())['samples']}
    manifest = {s['sample_id']: s for s in json.loads((ROOT/'manifests/gait3d.json').read_text())['samples']}
    return {n: {**s, 'role': manifest[s['sample_id']]['condition']['protocol_role'],
                'index_file': manifest[s['sample_id']]['files']['smpl_sequence_index'],
                'recording_groups': manifest[s['sample_id']]['metadata']['source_context']['recording_groups'],
                'trajectory_hashes': manifest[s['sample_id']]['metadata']['source_context']['trajectory_hashes']}
            for n, s in index.items() if s['dataset'] == 'gait3d'}


def human_features(number, catalog=None, root=None):
    from persona_robot_bench.datasets.gait3d import Gait3DDataset
    from gait3d_support import data_root
    record = (catalog or _catalog())[number]
    sequence = Gait3DDataset.read_smpl_sequence(data_root(root)/record['index_file'])
    return features(smpl_landmarks(sequence['joints']))


def history(number, catalog=None):
    """The same user's other recording, with disjoint recording groups and frames."""
    catalog = catalog or _catalog()
    query = catalog[number]
    others = [n for n, s in catalog.items() if s['user_id'] == query['user_id'] and n != number]
    if len(others) != 1:
        raise ValueError(f'Expected exactly one other recording for user {query["user_id"]}')
    support = catalog[others[0]]
    if set(support['recording_groups']) & set(query['recording_groups']) or set(support['trajectory_hashes']) & set(query['trajectory_hashes']):
        raise ValueError('Support overlaps the query recording')
    return others[0]


def distance(x, target, rule):
    z = [(x[k]-target[k])/rule['within_user_sd'][k] for k in rule['features']]
    return float(np.sqrt(np.mean(np.square(z))))


def accepts(x, target, rule):
    return distance(x, target, rule) <= rule['radius']


def _pairs(numbers, catalog, values, rule_features, scale):
    own, other = [], []
    users = sorted({catalog[n]['user_id'] for n in numbers})
    by_user = {u: [n for n in numbers if catalog[n]['user_id'] == u] for u in users}
    for n in numbers:
        for u in users:
            support = history(n, catalog) if u == catalog[n]['user_id'] else next(m for m in by_user[u] if catalog[m]['role'] != catalog[n]['role'])
            d = float(np.sqrt(np.mean([((values[n][k]-values[support][k])/scale[k])**2 for k in rule_features])))
            (own if u == catalog[n]['user_id'] else other).append(d)
    return np.asarray(own), np.asarray(other)


def _auc(own, other):
    return float(np.mean(own[:, None] < other[None, :]) + .5*np.mean(own[:, None] == other[None, :]))


def calibrate(out, root=None):
    catalog = _catalog()
    dev = sorted(n for n in catalog if n not in B10)
    values = {n: human_features(n, catalog, root) for n in dev}
    users = sorted({catalog[n]['user_id'] for n in dev})
    pairs = [[n for n in dev if catalog[n]['user_id'] == u] for u in users]
    scale = {k: float(np.sqrt(np.mean([(values[a][k]-values[b][k])**2/2 for a, b in pairs]))) for k in FEATURES}
    total = {k: float(np.std([values[n][k] for n in dev])) for k in FEATURES}
    ranking = []
    for r in range(1, 5):
        for subset in itertools.combinations(FEATURES, r):
            own, other = _pairs(dev, catalog, values, subset, scale)
            ranking.append((_auc(own, other), subset))
    ranking.sort(key=lambda item: -item[0])
    best = ranking[0][1]
    own, other = _pairs(dev, catalog, values, best, scale)
    radii = np.unique(np.concatenate([own, other]))
    youden = [(np.mean(own <= r)-np.mean(other <= r), r) for r in radii]
    radius = float(max(youden)[1])
    rule = {'rule_version': 'gait3d_source_persona_v1', 'frozen_utc': datetime.datetime.now(datetime.UTC).isoformat(),
            'chosen_on': 'development users only: Gait3D video IDs outside 49-98 (25 users, probe+gallery)',
            'development_video_ids': dev, 'features': list(best), 'within_user_sd': {k: scale[k] for k in best},
            'radius': radius, 'radius_rule': 'maximizes true minus wrong-user acceptance (Youden J) on development pairs',
            'distance': 'root-mean-square of per-feature differences divided by the development within-user SD',
            'development': {'auc': ranking[0][0], 'true_acceptance': float(np.mean(own <= radius)),
                            'wrong_user_acceptance': float(np.mean(other <= radius)),
                            'own_pairs': len(own), 'other_pairs': len(other)},
            'feature_reliability_development': {k: {'between_sd': total[k], 'within_user_sd': scale[k],
                                                    'icc': 1-scale[k]**2/total[k]**2} for k in FEATURES},
            'subset_ranking_top10': [{'auc': a, 'features': list(s)} for a, s in ranking[:10]],
            'extractor_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    out.write_text(json.dumps(rule, indent=2)+'\n')
    print(json.dumps({k: rule[k] for k in ('features', 'radius', 'development')}))


def validate(out, rule_path=RULE, root=None):
    rule = json.loads(rule_path.read_text())
    catalog = _catalog()
    test = sorted(B10)
    values = {n: human_features(n, catalog, root) for n in test}
    own, other = _pairs(test, catalog, values, rule['features'], rule['within_user_sd'])
    rows = []
    for n in test:
        support = history(n, catalog)
        d = distance(values[n], values[support], rule)
        wrong = [distance(values[n], values[m], rule) for m in test if catalog[m]['user_id'] != catalog[n]['user_id'] and catalog[m]['role'] != catalog[n]['role']]
        rows.append({'video_id': n, 'sample_id': catalog[n]['sample_id'], 'user_id': catalog[n]['user_id'],
                     'history_video_id': support, 'history_sample_id': catalog[support]['sample_id'],
                     'query_features': {k: values[n][k] for k in rule['features']},
                     'history_features': {k: values[support][k] for k in rule['features']},
                     'distance_to_own_history': d, 'own_history_accepts': d <= rule['radius'],
                     'wrong_user_histories_accepting': int(sum(x <= rule['radius'] for x in wrong)), 'wrong_user_histories': len(wrong)})
    report = {'batch': 'B10', 'rule': str(rule_path.relative_to(ROOT)), 'rule_sha256': hashlib.sha256(rule_path.read_bytes()).hexdigest(),
              'rule_version': rule['rule_version'], 'held_out': 'B10 users were not used to choose features, scales or radius',
              'true_acceptance': float(np.mean(own <= rule['radius'])), 'wrong_user_acceptance': float(np.mean(other <= rule['radius'])),
              'auc': _auc(own, other), 'own_pairs': len(own), 'other_pairs': len(other),
              'interpretation': ('True acceptance: a user\'s held-out recording matches the profile from their other recording. '
                                 'Wrong-user acceptance: another user\'s recording matches it. ROMP-predicted joints, not motion capture.'),
              'rows': rows,
              'recording_features': {str(n): {'user_id': catalog[n]['user_id'], 'role': catalog[n]['role'], **values[n]} for n in test}}
    out.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k: report[k] for k in ('true_acceptance', 'wrong_user_acceptance', 'auc')}))


CALIBRATION = ROOT/'reports/gait3d_b10_source_persona_calibration.json'


def source_profile(number, calibration=CALIBRATION):
    """Persona S for one B10 video ID: the frozen rule applied to the user's other recording.

    Only the history recording's features become the target; the query recording's
    own motion is never used. Other users' recordings of the history's protocol role
    form the wrong-user comparison set for robot specificity.

    ``human_reference`` is query-derived evaluation evidence, and the returned
    mapping is an audit/checker profile. Actors must receive the allowlisted
    ``components_gait.actor_profile`` projection, not this complete mapping.
    """
    report = json.loads(calibration.read_text())
    rule = json.loads(RULE.read_text())
    if report['rule_sha256'] != hashlib.sha256(RULE.read_bytes()).hexdigest():
        raise ValueError('Calibration report was not produced with the frozen rule')
    recordings = {int(k): v for k, v in report['recording_features'].items()}
    row = next(r for r in report['rows'] if r['video_id'] == number)
    history_id = row['history_video_id']
    history_role = recordings[history_id]['role']
    others = {n: {k: v[k] for k in rule['features']} for n, v in recordings.items()
              if v['user_id'] != row['user_id'] and v['role'] == history_role}
    return {'id': 'S', 'source': 'same_user_history_recording', 'available': True,
            'rule_version': rule['rule_version'], 'rule_sha256': report['rule_sha256'],
            'user_id': row['user_id'], 'history_video_id': history_id, 'history_sample_id': row['history_sample_id'],
            'query_motion_used': False, 'features': rule['features'],
            'target': {k: recordings[history_id][k] for k in rule['features']},
            'within_user_sd': rule['within_user_sd'], 'radius': rule['radius'],
            'human_reference': {'own_held_out_recording_accepted': row['own_history_accepts'],
                                'distance_to_own_history': row['distance_to_own_history']},
            'wrong_user_histories': others,
            'feature_definitions': {'step_p90': '90th percentile of |left-right ankle forward separation| / leg length',
                                    'knee_p10': '10th percentile of knee flexion (deg), both legs: stance knee bend',
                                    'elbow_med': 'median elbow flexion (deg), both arms: arm carriage'}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('calibrate', 'validate'))
    p.add_argument('--out', type=Path)
    p.add_argument('--gait3d-root', type=Path, help='Root holding data/raw/gait3d (default PRB_GAIT3D_ROOT or checkout)')
    a = p.parse_args()
    if a.stage == 'calibrate':
        if RULE.exists() and (a.out or RULE) == RULE:
            p.error('Rule already frozen; write a new version elsewhere instead of replacing it')
        calibrate(a.out or RULE, a.gait3d_root)
    else:
        validate(a.out or ROOT/'reports/gait3d_b10_source_persona_calibration.json', root=a.gait3d_root)


if __name__ == '__main__':
    main()
