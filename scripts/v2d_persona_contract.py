"""Build and score source-persona criteria for one signing clip, separately from the task checker.

A criterion compares the episode's wrist feature, measured after the checker's ready state and divided
by the same feature on the class's scripted neutral control, against the user's own ratio interval from
independent recordings of other actions. The ratio is what transfers from the user to the robot: the
neutral control stands in for a typical signer, which is a declared calibration assumption. A feature
applies only if it passed v2d_persona_validity for this user and the sign has motion on that axis.
The public context carries measured support facts; the interval stays in the private criteria file.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from v2d_persona_validity import FEATURES, MIN_SUPPORT, groups, interval, ratios
from v2d_robot_motion_features import contact_tracks, episode_features, read_record

ROOT = Path(__file__).resolve().parents[1]
MIN_AXIS_MOTION = 0.15  # shoulder widths of neutral motion on the feature's axis
LABEL = dict(lateral_range='side-to-side extent of the dominant wrist', frontal_path='path length of the dominant wrist in the frontal plane',
             vertical_range='up-down extent of the dominant wrist')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ready_seconds(result, evidence):
    """Time of the frozen checker's ready state, or None when the checker established none."""
    metrics = result.get('metrics', {})
    for key in ('ready_s', 'onset_s'):
        if isinstance(metrics.get(key), (int, float)):
            return float(metrics[key])
    frame = metrics.get('ready_frame', (metrics.get('phase') or {}).get('ready_frame'))
    if isinstance(frame, int):
        return float(read_record(evidence, 'trace.json')[frame]['t'])
    return None


def source_rows(features):
    rows = json.loads(Path(features).read_text())['rows']
    return rows, groups(rows)


def build(handoff, features, validity, neutral_evidence, neutral_result, baseline=None):
    """Return (public_context, private_criteria) for one clip. Never reads the query recording's motion."""
    binding, action = handoff['binding'], handoff['semantic_action']
    dataset, user = binding['source_dataset'], binding['user_id']
    rows, group = source_rows(features)
    subset = [r for r in rows if r['dataset'] == dataset]
    support = {s['support_id'] for s in handoff['support']}
    gates = json.loads(Path(validity).read_text())
    start = ready_seconds(neutral_result, neutral_evidence) if neutral_result else None
    neutral = episode_features(neutral_evidence, start) if start is not None else None
    constraints, skipped, summary = [], [], []
    for feature in FEATURES:
        gate = gates['datasets'][dataset][feature].get(user, dict(admitted=False, reason='user absent from the reliability analysis'))
        if not gate['admitted']:
            skipped.append(dict(feature=feature, reason='reliability gate: ' + gate['reason']))
            continue
        mine = [x for x in ratios(subset, feature, group) if x['user'] == user and x['sample_id'] in support and x['action'] != action]
        if len(mine) < MIN_SUPPORT:
            skipped.append(dict(feature=feature, reason=f'{len(mine)} independent comparable recordings of other actions; {MIN_SUPPORT} required'))
            continue
        if neutral is None:
            skipped.append(dict(feature=feature, reason='class neutral control has no measured ready state'))
            continue
        value = baseline[feature] if baseline else neutral['right'][feature]
        if value < MIN_AXIS_MOTION:
            skipped.append(dict(feature=feature, reason=f'the sign has {value:.2f} shoulder widths of neutral motion on this axis; {MIN_AXIS_MOTION} required'))
            continue
        lo, hi = interval([x['rho'] for x in mine])
        median = float(np.median([x['rho'] for x in mine]))
        summary.append(dict(feature=LABEL[feature], ratio_to_other_signers_median=round(median, 2), independent_recordings=len(mine)))
        constraints.append(dict(feature=feature, side='right', units='ratio to class neutral control', frame='body frame, shoulder-width units, frontal plane', timing='after the checker ready state',
                                kind='range', minimum=lo, maximum=hi, neutral_value=value, tolerance_basis='10th-90th percentile of same-user ratios on other actions',
                                evidence=[dict(sample_id=x['sample_id'], action=x['action'], value=x['value'], baseline=x['baseline'], ratio=x['rho']) for x in mine],
                                applicability=f'{action}: neutral control moves {value:.2f} shoulder widths on this axis',
                                validity=dict(coverage=gate['coverage'], other_user_rejection=gate['rejection'])))
    public = dict(source=dict(dataset=dataset, user_id=user), instruction=handoff['personalized_instruction'], verified_user_facts=handoff['user_evidence']['profile'], task_conditions=handoff['condition'],
                  support_inventory=handoff['support'], measured_support_summary=summary,
                  usage='Measured from this user\'s other recordings and relative to other users on the same actions. The stated task terms come first; apply these proportions only where the task allows.')
    private = dict(schema='v2d_persona_criteria.v2', binding=binding, handoff_sha256=handoff.get('handoff_sha256'), status='FROZEN' if constraints else 'NOT_EVALUATED',
                   reason=None if constraints else 'No admissible criterion for this user and sign.', constraints=constraints, skipped=skipped,
                   neutral=dict(evidence=str(neutral_evidence), trace_sha256=None if neutral is None else sha_trace(neutral_evidence), start_s=start),
                   validity_sha256=sha(validity), features_sha256=sha(features), scope='Consistency with independent same-user support; not proof of identity-specific style.')
    return public, private


def sha_trace(evidence):
    folder = Path(evidence)
    return sha(folder / 'trace.json') if (folder / 'trace.json').is_file() else sha(folder / 'trace.json.gz')


def score(criteria, evidence, result, task_success, scale=1.0):
    """Persona verdict for one executed episode. Task success is required for a PASS, never implied by it."""
    checks = []
    start = ready_seconds(result, evidence) if result else None
    measured = episode_features(evidence, start, scale) if start is not None and criteria['constraints'] else None
    for rule in criteria['constraints']:
        if measured is None:
            checks.append(dict(feature=rule['feature'], status='NOT_EVALUATED', reason='episode reached no checker ready state'))
            continue
        ratio = measured[rule['side']][rule['feature']] / rule['neutral_value']
        checks.append(dict(feature=rule['feature'], measured=measured[rule['side']][rule['feature']], ratio=ratio, minimum=rule['minimum'], maximum=rule['maximum'],
                           status='PASS' if rule['minimum'] <= ratio <= rule['maximum'] else 'FAIL'))
    states = {c['status'] for c in checks}
    if not checks or 'NOT_EVALUATED' in states:
        status = 'NOT_EVALUATED'
    elif 'FAIL' in states:
        status = 'FAIL'
    else:
        status = 'PASS' if task_success else 'NOT_EVALUATED'
    return dict(schema='v2d_persona_score.v2', status=status, checks=checks, task_success=task_success, skipped=criteria['skipped'], reason=criteria['reason'],
                note=None if task_success or status == 'FAIL' else 'Persona success requires task success.', scope=criteria['scope'])


def controls(criteria, neutral_evidence, neutral_result):
    """Correct and violating controls on the measured neutral trace, run before criteria are used.

    The trace is stretched about its mean so each feature lands inside or outside its interval. This
    exercises the measurement and decision path on real data; it adds no new physical execution.
    """
    rows = []
    for rule in criteria['constraints']:
        for name, factor, expected in (('correct', 0.5 * (rule['minimum'] + rule['maximum']), 'PASS'), ('too_small', 0.7 * rule['minimum'], 'FAIL'), ('too_large', 1.3 * rule['maximum'], 'FAIL')):
            single = dict(criteria, constraints=[rule])
            got = score(single, neutral_evidence, neutral_result, True, scale=factor)
            rows.append(dict(feature=rule['feature'], control=name, factor=factor, expected=expected, got=got['status'], ratio=got['checks'][0].get('ratio')))
    return dict(schema='v2d_persona_controls.v1', controls=rows, passed=all(r['expected'] == r['got'] for r in rows), scope='Measurement and decision controls on the class neutral trace; no new physics.')


def build_contact(handoff, features, validity, neutral_evidence, scene, side, baseline=None):
    """Criteria for a one-handed contact fixture: the user's active wrist against the acting robot wrist.

    The whole episode is the window, since a contact task has no sign-like ready state. The scripted
    control supplies the neutral value. Returns (support summary lines, private criteria).
    """
    binding, action = handoff['binding'], handoff['semantic_action']
    dataset, user = binding['source_dataset'], binding['user_id']
    rows, group = source_rows(features)
    subset = [r for r in rows if r['dataset'] == dataset]
    support = {s['support_id'] for s in handoff['support']}
    gates = json.loads(Path(validity).read_text())['datasets'][dataset + '_active_wrist']
    neutral = episode_features(neutral_evidence, 0.0, tracks=contact_tracks(neutral_evidence, scene))
    constraints, skipped, summary = [], [], []
    for feature in FEATURES:
        gate = gates[feature].get(user, dict(admitted=False, reason='user absent from the reliability analysis'))
        if not gate['admitted']:
            skipped.append(dict(feature=feature, reason='reliability gate: ' + gate['reason']))
            continue
        mine = [x for x in ratios(subset, feature, group, 'active') if x['user'] == user and x['sample_id'] in support and x['action'] != action]
        value = baseline[feature] if baseline else neutral[side][feature]
        if len(mine) < MIN_SUPPORT or value < MIN_AXIS_MOTION:
            skipped.append(dict(feature=feature, reason=f'{len(mine)} support recordings, {value:.2f} shoulder widths of neutral motion'))
            continue
        lo, hi = interval([x['rho'] for x in mine])
        summary.append(dict(feature=LABEL[feature].replace('dominant', 'active'), ratio_to_other_performers_median=round(float(np.median([x['rho'] for x in mine])), 2), independent_recordings=len(mine)))
        constraints.append(dict(feature=feature, side=side, units='ratio to scripted neutral control', frame='body frame, shoulder-width units, frontal plane', timing='whole episode', kind='range', minimum=lo, maximum=hi, neutral_value=value,
                                tolerance_basis='10th-90th percentile of same-user active-wrist ratios on other actions', evidence=[dict(sample_id=x['sample_id'], action=x['action'], value=x['value'], baseline=x['baseline'], ratio=x['rho']) for x in mine],
                                applicability=f'{action}: scripted control moves the {side} wrist {value:.2f} shoulder widths on this axis', validity=dict(coverage=gate['coverage'], other_user_rejection=gate['rejection'])))
    private = dict(schema='v2d_persona_criteria.v2', binding=binding, status='FROZEN' if constraints else 'NOT_EVALUATED', reason=None if constraints else 'No admissible criterion for this user and task.', constraints=constraints, skipped=skipped,
                   neutral=dict(evidence=str(neutral_evidence), trace_sha256=sha_trace(neutral_evidence)), validity_sha256=sha(validity), features_sha256=sha(features), scope='Consistency with independent same-user support; not proof of identity-specific style.')
    return summary, private


def score_contact(criteria, evidence, scene, task_success):
    measured = episode_features(evidence, 0.0, tracks=contact_tracks(evidence, scene)) if criteria['constraints'] else None
    checks = []
    for rule in criteria['constraints']:
        ratio = measured[rule['side']][rule['feature']] / rule['neutral_value']
        checks.append(dict(feature=rule['feature'], measured=measured[rule['side']][rule['feature']], ratio=ratio, minimum=rule['minimum'], maximum=rule['maximum'], status='PASS' if rule['minimum'] <= ratio <= rule['maximum'] else 'FAIL'))
    states = {c['status'] for c in checks}
    status = 'NOT_EVALUATED' if not checks else 'FAIL' if 'FAIL' in states else 'PASS' if task_success else 'NOT_EVALUATED'
    return dict(schema='v2d_persona_score.v2', status=status, checks=checks, task_success=task_success, skipped=criteria['skipped'], reason=criteria['reason'], scope=criteria['scope'])


def rescore(folder):
    """Recompute a saved attempt's persona score and compare it with the saved one. Writes nothing."""
    folder = Path(folder)
    read = lambda p: json.loads(Path(p).read_text())
    saved, criteria, run = read(folder / 'persona/score.json'), read(folder / 'persona/criteria.private.json'), folder / 'run'
    passed = saved.get('task_success', False)
    if (run / 'physics/trace.json').is_file():
        clip = folder.parent.name.split('_')[1]
        again = score_contact(criteria, run / 'physics', ROOT / f'motion_player/interaction/{clip}_headphone_takeoff', passed)
    else:
        result = run / 'semantic_result/result.json'
        again = score(criteria, run / 'job/evidence', read(result) if result.is_file() else None, passed)
    same = again['status'] == saved['status'] and again['checks'] == saved['checks']
    return dict(status=again['status'], checks=again['checks'], matches_saved=same)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=rescore.__doc__)
    parser.add_argument('--attempt', required=True, help='Attempt folder under outputs/v2d_tasks')
    outcome = rescore(parser.parse_args().attempt)
    print(json.dumps(outcome, indent=2))
    raise SystemExit(0 if outcome['matches_saved'] else 1)
