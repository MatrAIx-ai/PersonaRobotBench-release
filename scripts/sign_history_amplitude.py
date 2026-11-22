"""Optional v1 history-amplitude candidate measured on native sign wrist poses.

This is a new whole-episode criterion, not a legacy neutral/ready-state adapter.
It never converts a candidate PASS into primary or original-persona success.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from v2d_robot_motion_features import episode_features, native_link_tracks, read_record

SCHEMA = 'sign_history_amplitude.v1'
SCHEMAS = (SCHEMA, 'sign_history_amplitude.v2')
GATES = dict(minimum_support=6, minimum_same_user_coverage=0.6, minimum_other_user_rejection=0.4, percentiles=[10, 90])
WINDOW = dict(source='entire released recording', robot='all measured frames after the contiguous leading initial_settle phase',
              initialization_exclusion='Only leading phase=initial_settle frames; no ready-state, action, contact or result-dependent trimming.',
              includes='All subsequent approach, sign, hold and finish motion, including failed actions.',
              minimum_post_initialization_frames=4, resample_hz=15.0, smooth_frames=3,
              frame='Shoulder midpoint; x toward left shoulder, z pelvis-to-shoulder orthogonal to x; frontal x,z only.',
              scale='Median measured shoulder width over retained frames; no neutral normalization or fitted morphology gain.',
              active_wrist='Larger frontal path, right on an exact tie; no handedness claim.')
FEATURES = ('active_lateral_range', 'active_vertical_range', 'active_frontal_path')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _bound_file(root, record):
    path = (root / record['path']).resolve()
    if not path.is_relative_to(root) or not path.is_file() or sha(path) != record['sha256']:
        raise ValueError('History-amplitude frozen evidence changed or escaped the repository')
    return path


def validate_candidate(contract, root, public=None, *, verify_sources=False):
    """Validate opt-in provenance before preparation; absent property preserves defaults."""
    option = contract.get('source_persona_candidate')
    if option is None:
        return None
    root = Path(root).resolve()
    if option.get('schema') not in SCHEMAS or option.get('explicit_opt_in') is not True:
        raise ValueError('History-amplitude candidate requires an explicit versioned opt-in')
    path = _bound_file(root, dict(path=option['criterion_path'], sha256=option['criterion_sha256']))
    criterion = read(path)
    if criterion != option.get('criterion') or criterion['schema'] != option['schema']:
        raise ValueError('Embedded history-amplitude criterion differs from its frozen source')
    base = read(_bound_file(root, criterion['source_task_contract']))
    if {k: v for k, v in contract.items() if k != 'source_persona_candidate'} != base:
        raise ValueError('History-amplitude opt-in changed task semantics or original persona criteria')
    if (criterion['source_condition'] != contract['source_condition'] or criterion['measurement_window'] != WINDOW
            or criterion['calibration']['gates'] != GATES or criterion['aggregation'] != 'all_constraints'
            or criterion['native_qualification']['primary_score_enabled'] is not False
            or criterion['original_persona']['replaced'] is not False
            or criterion['original_persona']['evidence'] != base['source_persona_applicability']['evidence']):
        raise ValueError('History-amplitude scope/window/provenance is inconsistent')
    binding = criterion['binding']
    if (binding['query_id'] != contract['source_condition']['sample_id']
            or binding['user_id'] != contract['source_condition']['user_id']):
        raise ValueError('History-amplitude criterion belongs to another source')
    if public is not None:
        if any(public['binding'][key] != binding[key] for key in binding):
            raise ValueError('History-amplitude criterion does not match the public source profile')
        if not set(criterion['support_ids']).issubset({r['support_id'] for r in public['support']}):
            raise ValueError('History-amplitude support is absent from the admissible public profile')
    studies = [read(_bound_file(root, item)) for item in criterion['calibration']['studies']]
    for key in ('source_extractor', 'original_validity_gates'):
        _bound_file(root, criterion['calibration'][key])
    cases = [next(row for row in study['cases'] if row['clip_id'] == criterion['clip_id']) for study in studies]
    records = {r['sample_id']: r for r in studies[1]['feature_records']}
    manifest = {row['sample_id']: row for row in read(root / 'manifests/autsl.json')['samples']}
    if any(record['user_id'] != manifest[sid]['user_id'] or record['action'] != manifest[sid]['action']
           for sid, record in records.items()):
        raise ValueError('History-amplitude source support labels differ from the released manifest')
    if (criterion['support_ids'] != cases[1]['support_ids']
            or criterion['support_records'] != [records[sid] for sid in criterion['support_ids']]
            or len(criterion['support_ids']) < GATES['minimum_support']
            or set(records) & set(criterion['calibration']['query_ids_never_loaded'])):
        raise ValueError('History-amplitude support evidence is incomplete or includes a prospective query')
    for rule in criterion['constraints']:
        if rule['feature'] not in FEATURES:
            raise ValueError('Unsupported history-amplitude feature')
        for case in cases:
            check = next(row for row in case['candidate_features'] if row['feature'] == rule['feature'])
            if (not check['meets_historical_feasibility_gates']
                    or check['heldout_same_user_coverage'] < GATES['minimum_same_user_coverage']
                    or check['same_action_wrong_user_rejection'] < GATES['minimum_other_user_rejection']):
                raise ValueError('History-amplitude feature fails frozen source calibration gates')
        if (rule['minimum'], rule['maximum']) != (check['minimum'], check['maximum']):
            raise ValueError('History-amplitude bounds differ from support-only calibration')
    if not criterion['constraints']:
        raise ValueError('History-amplitude candidate requires calibrated constraints')
    from sign_history_amplitude_qualification import source_admission, validate_qualification
    admitted = source_admission(criterion, root)
    diagnostic_v1 = criterion['schema'] == SCHEMA and criterion['clip_id'] == 214
    if not admitted['eligible'] and not diagnostic_v1:
        raise ValueError('Complete history-amplitude criterion fails aggregate source calibration')
    if criterion.get('source_admission', admitted) != admitted:
        raise ValueError('History-amplitude aggregate admission differs from source evidence')
    if option.get('primary_score_opt_in') and not admitted['eligible']:
        raise ValueError('Diagnostic source-unqualified criterion cannot supply a primary score')
    validate_qualification(contract, root)
    if verify_sources:
        for record in records.values():
            if sha(record['source_path']) != record['source_sha256']:
                raise ValueError('History-amplitude original source file changed')
    return criterion


def observed_style(contract):
    """Public derived behavior only; no source trajectories or explicit attributes."""
    option = contract.get('source_persona_candidate')
    if option is None:
        return None
    criterion = option['criterion']
    return dict(schema=option['schema'], criterion_sha256=option['criterion_sha256'],
        status='NEW_CRITERION_NATIVE_CONTROL_QUALIFIED' if option.get('primary_score_opt_in') else 'SOURCE_DERIVED_CANDIDATE_PENDING_NATIVE_CONTROLS',
        instruction='Preserve the sign task while matching the amplitude observed across this user\'s other-sign history. This is derived behavior, not an explicit personal preference or identity claim.',
        support_ids=criterion['support_ids'], support_count=len(criterion['support_ids']),
        feature_bounds=[{k: rule[k] for k in ('feature', 'minimum', 'maximum', 'units')} for rule in criterion['constraints']],
        measurement_window=criterion['measurement_window'], morphology_limits=criterion['morphology_limits'],
        **({'robot_geometry_context': option['robot_geometry_context']} if option.get('primary_score_opt_in') else {}),
        original_persona_status='PENDING_SOURCE_PERSONA_ADAPTER')


def measured_features(evidence):
    trace = read_record(evidence, 'trace.json')
    first = next((i for i, frame in enumerate(trace) if frame.get('phase') != 'initial_settle'), len(trace))
    if (first == 0 or any(not frame.get('phase') or frame['phase'] == 'initial_settle' for frame in trace[first:])):
        raise ValueError('Native amplitude window requires leading initialization and explicit uninterrupted later phases')
    retained = trace[first:]
    if len(retained) < WINDOW['minimum_post_initialization_frames']:
        raise ValueError('Insufficient post-initialization measured frames')
    tracks = native_link_tracks(evidence, trace=retained)
    times, links = tracks
    widths = np.linalg.norm(links['left_shoulder_pitch_link'] - links['right_shoulder_pitch_link'], axis=1)
    if np.any(widths <= 0):
        raise ValueError('Degenerate native shoulder/body frame')
    origin = (links['left_shoulder_pitch_link'] + links['right_shoulder_pitch_link']) / 2
    across = (links['left_shoulder_pitch_link'] - links['right_shoulder_pitch_link']) / widths[:, None]
    up = origin - links['pelvis']; up -= (up * across).sum(axis=1)[:, None] * across
    if np.any(np.linalg.norm(up, axis=1) <= 0):
        raise ValueError('Degenerate native shoulder/body frame')
    measured = episode_features(evidence, start_s=float(times[0]), tracks=tracks)
    side = 'right' if measured['right']['frontal_path'] >= measured['left']['frontal_path'] else 'left'
    values = {'active_' + name: measured[side][name] for name in ('lateral_range', 'vertical_range', 'frontal_path')}
    if not all(np.isfinite(value) for value in values.values()):
        raise ValueError('Nonfinite native amplitude measurement')
    return dict(values=values, active_wrist=side, measurement=measured,
        window=dict(excluded_leading_frames=first, included_frames=len(retained),
                    start_s=float(times[0]), end_s=float(times[-1]), policy=WINDOW))


def score_candidate(contract, evidence):
    """Score the separately named candidate; never sets legacy/primary success."""
    option = contract.get('source_persona_candidate')
    if option is None:
        return None
    criterion = option['criterion']
    evidence = Path(evidence)
    result = dict(schema=option['schema'], criterion_sha256=option['criterion_sha256'], binding=criterion['binding'],
        status='NOT_EVALUATED', candidate_success=None, primary_persona_success=None,
        qualification='PENDING_NATIVE_CONTROLS', original_persona_status='PENDING_SOURCE_PERSONA_ADAPTER',
        original_criteria_replaced=False, evidence={}, checks=[])
    try:
        from sign_history_amplitude_qualification import source_admission
        result['source_calibration'] = source_admission(criterion, Path(__file__).resolve().parents[1])
        for name in ('trace.json', 'scene.json', 'verification.json'):
            path = evidence / name
            if not path.is_file():
                path = evidence / (name + '.gz')
            result['evidence'][name] = dict(path=str(path), sha256=sha(path))
        verification = read_record(evidence, 'verification.json')
        if verification.get('source_condition') != criterion['source_condition']:
            raise ValueError('Measured native episode belongs to another source condition')
        result['task_outcome'] = verification.get('task_outcome')
        result.update(measured_features(evidence))
        for rule in criterion['constraints']:
            value = result['values'][rule['feature']]
            result['checks'].append(dict(feature=rule['feature'], value=value, minimum=rule['minimum'], maximum=rule['maximum'],
                units=rule['units'], passed=rule['minimum'] <= value <= rule['maximum']))
        result['candidate_success'] = all(row['passed'] for row in result['checks'])
        result['status'] = 'PASS' if result['candidate_success'] else 'FAIL'
    except (ValueError, KeyError, OSError, TypeError) as exc:
        result['reason'] = f'{type(exc).__name__}: {exc}'
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--contract', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    contract = read(args.contract)
    validate_candidate(contract, Path(__file__).resolve().parents[1])
    result = score_candidate(contract, args.evidence)
    with args.out.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(status=result['status'], candidate_success=result['candidate_success'],
                          primary_persona_success=None)))


if __name__ == '__main__':
    main()
