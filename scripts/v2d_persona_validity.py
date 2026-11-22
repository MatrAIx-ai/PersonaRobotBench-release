"""Decide which source-motion features may serve as user criteria, before any model episode.

Signing and NTU: a recording's ratio is its feature divided by the median of other users' recordings
of the same action (same provider for WLASL, so capture source is held constant). A user's interval is
the 10th-90th percentile of ratios from their recordings of other actions. A (user, feature) pair is
admitted only with at least MIN_SUPPORT comparable recordings, held-out same-user coverage of at least
MIN_COVERAGE and other-user rejection of at least MIN_REJECTION (twice the 0.2 expected from a central
80% interval). These gates were set after this exploratory analysis of released data and before any
persona-conditioned episode; they must not be changed to admit a feature after seeing model results.
Gait3D has one other recording per subject, so it uses test-retest ICC across subjects instead.
"""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MIN_SUPPORT, MIN_COVERAGE, MIN_REJECTION, MIN_ICC, LOW, HIGH = 6, 0.6, 0.4, 0.5, 10, 90
FEATURES = ('lateral_range', 'frontal_path', 'vertical_range')
GAIT_FEATURES = ('forward_excursion', 'vertical_excursion', 'arm_excursion', 'knee_range_deg')


def groups(rows):
    source = {s['sample_id']: s['provenance']['source_record']['source'] for s in json.loads((ROOT / 'manifests/wlasl.json').read_text())['samples']}
    return {(r['dataset'], r['sample_id']): source.get(r['sample_id'], 'all') if r['dataset'] == 'wlasl' else 'all' for r in rows}


def wrist(row, side):
    """One recording's wrist features; 'active' is the wrist that travelled further in that recording."""
    if side == 'active':
        side = 'right' if row['right']['frontal_path'] >= row['left']['frontal_path'] else 'left'
    return row[side]


def ratios(rows, feature, group, side='right'):
    """Comparable ratios for one dataset; recordings without two other users on the action are dropped."""
    by = defaultdict(list)
    for r in rows:
        by[group[r['dataset'], r['sample_id']], r['action']].append(r)
    out = []
    for r in rows:
        others = [wrist(o, side)[feature] for o in by[group[r['dataset'], r['sample_id']], r['action']] if o['user_id'] != r['user_id']]
        if len(others) >= 2 and np.median(others) >= 0.05:
            value = wrist(r, side)[feature]
            out.append(dict(user=r['user_id'], sample_id=r['sample_id'], action=r['action'], value=value, baseline=float(np.median(others)), rho=value / float(np.median(others))))
    return out


def interval(values):
    lo, hi = np.percentile(values, [LOW, HIGH])
    return float(lo), float(hi)


def user_gate(mine, others):
    if len(mine) < MIN_SUPPORT or len({x['action'] for x in mine}) < 3:
        return dict(admitted=False, n=len(mine), reason=f'{len(mine)} comparable recordings; {MIN_SUPPORT} across at least 3 actions are required')
    held = [interval([x['rho'] for x in mine if x['action'] != t['action']]) for t in mine]
    coverage = float(np.mean([lo <= t['rho'] <= hi for t, (lo, hi) in zip(mine, held)]))
    lo, hi = interval([x['rho'] for x in mine])
    rejection = float(np.mean([not lo <= x['rho'] <= hi for x in others])) if others else 0.
    admitted = coverage >= MIN_COVERAGE and rejection >= MIN_REJECTION
    return dict(admitted=admitted, n=len(mine), median=float(np.median([x['rho'] for x in mine])), interval=[lo, hi], coverage=coverage, rejection=rejection,
                reason=None if admitted else f'coverage {coverage:.2f} (needs {MIN_COVERAGE}), other-user rejection {rejection:.2f} (needs {MIN_REJECTION})')


def icc(pairs):
    x, y = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
    return float(np.corrcoef(np.r_[x, y], np.r_[y, x])[0, 1])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--features', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    data = json.loads(a.features.read_text())
    rows = data['rows']
    group = groups(rows)
    result = dict(schema='v2d_persona_validity.v1', features_sha256=hashlib.sha256(a.features.read_bytes()).hexdigest(), script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  gates=dict(min_support=MIN_SUPPORT, min_coverage=MIN_COVERAGE, min_rejection=MIN_REJECTION, min_icc=MIN_ICC, interval_percentiles=[LOW, HIGH]), datasets={})
    for dataset in ('autsl', 'wlasl', 'ntu120'):
        subset = [r for r in rows if r['dataset'] == dataset]
        entry = {}
        for feature in FEATURES:
            comparable = ratios(subset, feature, group)
            users = sorted({r['user_id'] for r in subset})
            entry[feature] = {u: user_gate([x for x in comparable if x['user'] == u], [x for x in comparable if x['user'] != u]) for u in users}
        result['datasets'][dataset] = entry
    # The robot's contact fixtures act with one hand, so NTU is also gated on the recording's active wrist.
    subset = [r for r in rows if r['dataset'] == 'ntu120']
    entry = {}
    for feature in FEATURES:
        comparable = ratios(subset, feature, group, 'active')
        entry[feature] = {u: user_gate([x for x in comparable if x['user'] == u], [x for x in comparable if x['user'] != u]) for u in sorted({r['user_id'] for r in subset})}
    result['datasets']['ntu120_active_wrist'] = entry
    by = defaultdict(list)
    for r in rows:
        if r['dataset'] == 'gait3d' and r['frames'] >= 30:
            by[r['user_id']].append(r)
    pairs = [v for v in by.values() if len(v) == 2]
    gait = {f: icc([(0.5 * (v[0]['left'][f] + v[0]['right'][f]), 0.5 * (v[1]['left'][f] + v[1]['right'][f])) for v in pairs]) for f in GAIT_FEATURES}
    gait['leg_length'] = icc([(v[0]['leg_length'], v[1]['leg_length']) for v in pairs])
    result['datasets']['gait3d'] = dict(subjects_with_two_recordings=len(pairs), test_retest_icc=gait, admitted=[f for f in GAIT_FEATURES if gait[f] >= MIN_ICC],
                                        reason='One independent recording per subject, no source clock, and leg length itself does not repeat across recordings, so monocular SMPL scale is unstable.')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1))
    for dataset in ('autsl', 'wlasl', 'ntu120'):
        for feature, users in result['datasets'][dataset].items():
            print(dataset, feature, 'admitted', sorted(u for u, g in users.items() if g['admitted']))
    print('gait3d', {k: round(v, 3) for k, v in gait.items()}, 'admitted', result['datasets']['gait3d']['admitted'])


if __name__ == '__main__':
    main()
