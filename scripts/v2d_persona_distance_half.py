"""One fixed half-tolerance persona policy over existing measured features.

No model, simulation, motion extraction, or parameter search occurs here.
Callers authenticate an episode before passing its measured scorer output.
The CLI also verifies the pinned source score/criterion hashes and run identity.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = 'v2d_persona_distance_half_v1'
POLICY_PATH = ROOT / 'configs/evaluation' / (VERSION + '.json')
RANGE_FEATURES = {'frontal_path', 'vertical_range', 'lateral_range'}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def load_policy():
    raw = POLICY_PATH.read_bytes()
    value = json.loads(raw)
    require(value.get('version') == VERSION and value.get('factor') == 0.5
            and value.get('parameter_search') is False and value.get('per_sample_tuning') is False,
            'Changed persona tolerance policy requires a new version')
    return value, digest(raw)


def number(value, name):
    require(type(value) in (int, float) and math.isfinite(value), 'Nonfinite or absent ' + name)
    return float(value)


def interval_check(feature, observed, low, high, units):
    observed = number(observed, feature)
    low, high = number(low, 'minimum'), number(high, 'maximum')
    require(low <= high, 'Reversed source interval')
    center = (low + high) / 2
    old_halfwidth = (high - low) / 2
    halfwidth = old_halfwidth / 2
    new_low, new_high = center - halfwidth, center + halfwidth
    return dict(feature=feature, units=units, observed=observed,
                previous_bounds_inclusive=[low, high], bounds_inclusive=[new_low, new_high],
                center=center, previous_halfwidth=old_halfwidth, halfwidth=halfwidth,
                previous_predicate_pass=low <= observed <= high,
                passed=new_low <= observed <= new_high,
                transformation='half interval width about unchanged center')


def _raw_score(score, read_artifact):
    if 'raw_persona_result' in score:
        require(read_artifact is not None, 'Authenticated WLASL raw-result reader required')
        raw = read_artifact(score['raw_persona_result'])
        require(raw.get('clip_id') == score.get('clip_id'), 'Foreign WLASL raw score')
        require(_run_sha(raw) == _run_sha(score), 'Foreign WLASL raw episode')
        return raw
    for key in ('raw_persona_score', 'score', 'original_score'):
        if isinstance(score.get(key), dict):
            return score[key]
    return score


def _run_sha(score):
    run = score.get('source_run') or score.get('run')
    return run.get('sha256') if isinstance(run, dict) else score.get('source_run_sha256')


def apply_score(dataset, score, criterion, calibration_release=None, *, read_artifact=None):
    """Pure threshold application to one authenticated original scorer result.

    This is applied once to the ORIGINAL numeric score, never to an already
    half-scored result. AS/AR's frozen calibrated interval is the previous policy.
    Other datasets use their existing source criterion. Task success is not
    folded into the returned independent persona boolean.
    """
    _, policy_sha = load_policy()
    require(score.get('persona_policy_version') != VERSION and score.get('schema') != VERSION,
            'Half-tolerance policy cannot be applied twice')
    raw = _raw_score(score, read_artifact)
    checks = []
    original = previous = None
    if dataset == 'gait3d':
        radius = number(criterion.get('radius'), 'source radius')
        require(radius > 0 and raw.get('radius') == radius, 'Gait radius differs from source criterion')
        measured = number(raw.get('distance'), 'Gait normalized RMS distance')
        require(measured >= 0, 'Negative Gait distance')
        original = previous = measured <= radius
        require(raw.get('constraint_pass') is original, 'Original Gait predicate differs')
        checks = [dict(feature='source_history_normalized_rms_distance',
                       units='RMS of within-user-SD normalized feature errors',
                       observed=measured, previous_maximum=radius, maximum=radius/2,
                       previous_predicate_pass=previous, passed=measured <= radius/2,
                       transformation='half upper distance radius; center remains zero')]
    elif dataset in ('autsl', 'wlasl', 'ntu120'):
        source = criterion.get('constraints')
        measured_checks = raw.get('checks', raw.get('persona_checks'))
        require(isinstance(source, list) and source and isinstance(measured_checks, list),
                'Missing measured ratio constraints')
        require(len(source) == len(measured_checks), 'Measured/source constraint count differs')
        require(len({c.get('feature') for c in source}) == len(source), 'Duplicate source feature')
        measured = {c.get('feature'): c for c in measured_checks}
        require(len(measured) == len(source), 'Duplicate measured feature')
        for c in source:
            feature = c.get('feature')
            require(c.get('kind') == 'range' and feature in RANGE_FEATURES,
                    'Unsupported persona clause; do not silently change its semantics')
            m = measured.get(feature)
            require(m is not None and m.get('minimum') == c['minimum']
                    and m.get('maximum') == c['maximum'], 'Measured interval differs from source')
            check = interval_check(feature, m.get('ratio'), c['minimum'], c['maximum'],
                                   'feature ratio to frozen neutral control')
            stated = m.get('passed') if type(m.get('passed')) is bool else (
                {'PASS': True, 'FAIL': False}.get(m.get('status')))
            require(stated is check['previous_predicate_pass'], 'Original ratio predicate differs')
            checks.append(check)
        original = previous = all(c['previous_predicate_pass'] for c in checks)
    elif dataset in ('actionsense', 'arctic'):
        from calibrate_v2d_persona_release import apply_to_new_score
        require(calibration_release is not None, 'Frozen previous AS/AR calibration is required')
        calibrated = apply_to_new_score(dataset, raw, criterion, calibration_release)
        original = calibrated['persona_constraints_pass_original']
        previous = calibrated['persona_constraints_pass_calibrated']
        if previous is not None:
            value = raw['checks']['0.1']['value'] if dataset == 'actionsense' else raw['feature_value']
            low, high = calibrated['adjusted_bounds_inclusive']
            checks = [interval_check('optional_pause_fraction' if dataset == 'actionsense'
                                     else 'median_right_proximity_share', value, low, high,
                                     'dimensionless source-history feature fraction')]
            require(checks[0]['previous_predicate_pass'] is previous, 'Calibrated bounds differ')
    elif dataset == 'epic_kitchens':
        require(criterion.get('kind') == 'drawer_macro_reverse_upper_bound', 'Unknown EPIC persona contract')
        require(score.get('criterion') == criterion, 'EPIC source criterion differs')
        original = previous = score.get('persona_constraints_pass')
        require(type(previous) is bool or previous is None, 'Invalid EPIC verdict')
        require(score.get('details', {}).get('persona_constraints_pass') is previous,
                'EPIC measured verdict differs')
    else:
        raise ValueError('Unsupported dataset: ' + str(dataset))
    if type(previous) is bool:
        value = previous and all(c['passed'] for c in checks)
    else:
        value = None
    for key in ('persona_constraints_pass',):
        if type(score.get(key)) is bool:
            require(score[key] is original, 'Supplied original standalone score differs')
    return dict(schema=VERSION, persona_policy_version=VERSION, persona_policy_sha256=policy_sha, dataset=dataset,
                clip_id=score.get('clip_id', criterion.get('clip_id')),
                source_run_sha256=_run_sha(score), status='SCORED' if value is not None else 'PERSONA_UNMEASURABLE',
                persona_constraints_pass_original=original,
                persona_constraints_pass_previous=previous, persona_constraints_pass=value,
                applicable=dataset != 'epic_kitchens', checks=checks,
                nonapplication_reason=('Count/order criterion and detector/minimum-progress settings are not '
                    'an upper-distance acceptance tolerance; retained unchanged.' if dataset == 'epic_kitchens' else None),
                task_score_unchanged=True, original_scores_modified=False,
                factor=0.5, parameter_search=False, new_model_calls=0, new_simulations=0,
                scope='Post-hoc development sensitivity and fixed future evaluation policy; not held-out performance.')


class Inputs:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        self.hashes = {}
        self._cache = {}

    def read(self, ref):
        p = Path(ref['path'])
        if not p.is_absolute():
            p = self.root / p
        p = p.resolve()
        if p not in self._cache:
            raw = p.read_bytes()
            self._cache[p] = raw
            self.hashes[str(p)] = digest(raw)
        require(self.hashes[str(p)] == ref['sha256'], 'Changed bound file: ' + str(p))
        return json.loads(self._cache[p])

    def verify(self):
        for path, value in self.hashes.items():
            require(digest(Path(path).read_bytes()) == value, 'Input changed while scoring: ' + path)


def rescore_release_row(row, inputs):
    stored = inputs.read(row['reference']['persona_score'])
    if 'rows' in stored:
        candidates = [s for s in stored['rows'] if s.get('clip_id') == row['clip_id']
                      and _run_sha(s) == row['metrics'].get('source_run_sha256')]
        require(len(candidates) == 1, 'Ambiguous historical score/run identity')
        stored = candidates[0]
    require(stored.get('clip_id') == row['clip_id'], 'Foreign historical score clip')
    require(_run_sha(stored) == row['metrics'].get('source_run_sha256'), 'Foreign historical score run')
    criterion = inputs.read(row['private_criterion'])
    calibration = inputs.read(row['persona_calibration']['release']) if row.get('persona_calibration') else None
    result = apply_score(row['dataset'], stored, criterion, calibration, read_artifact=inputs.read)
    require(result['persona_constraints_pass_previous'] is row['metrics']['persona_constraints_pass'],
            'Previous release persona score not reproduced: ' + str(row['clip_id']))
    result.update(clip_id=row['clip_id'], user_id=row['user_id'], source_binding=row['source_binding'],
                  source_score=row['reference']['persona_score'], source_criterion=row['private_criterion'],
                  calibration_release=(row.get('persona_calibration') or {}).get('release'),
                  previous_task_success=row['metrics']['task_success'],
                  previous_joint_success=row['metrics']['joint_success'],
                  joint_with_previous_task=(row['metrics']['task_success'] and result['persona_constraints_pass']
                    if type(result['persona_constraints_pass']) is bool else None))
    return result


def rescore(manifest_path, out):
    manifest_path, out = Path(manifest_path).resolve(), Path(out).resolve()
    require(not out.exists(), 'Fresh output directory required')
    inputs = Inputs()
    policy, _ = load_policy()
    raw = manifest_path.read_bytes()
    require(digest(raw) == policy['previous_manifest_sha256'], 'Expected fixed previous official release')
    manifest = inputs.read(dict(path=str(manifest_path), sha256=digest(raw)))
    rows = [rescore_release_row(row, inputs) for row in manifest['rows']]
    inputs.verify()
    counts = {}
    for dataset in manifest['dataset_counts']:
        group = [r for r in rows if r['dataset'] == dataset]
        evaluated = sum(type(r['persona_constraints_pass']) is bool for r in group)
        passed = sum(r['persona_constraints_pass'] is True for r in group)
        counts[dataset] = dict(samples=len(group), evaluated=evaluated, passed=passed,
                              previous_passed=sum(r['persona_constraints_pass_previous'] is True for r in group),
                              rate_percent=100 * passed/evaluated if evaluated else None,
                              applicable=sum(r['applicable'] for r in group))
    evaluated = sum(v['evaluated'] for v in counts.values())
    passed = sum(v['passed'] for v in counts.values())
    result = dict(schema=VERSION, previous_manifest=dict(path=str(manifest_path), sha256=digest(raw)),
                  policy=dict(path=str(POLICY_PATH), sha256=digest(POLICY_PATH.read_bytes())),
                  code_sha256=digest(Path(__file__).read_bytes()), rows=rows, by_dataset=counts,
                  samples=len(rows), evaluated=evaluated, passed=passed,
                  rate_percent=100*passed/evaluated if evaluated else None,
                  previous_passed=sum(r['persona_constraints_pass_previous'] is True for r in rows),
                  changed_ids=[r['clip_id'] for r in rows if r['persona_constraints_pass'] is not r['persona_constraints_pass_previous']],
                  unavailable_ids=[r['clip_id'] for r in rows if r['persona_constraints_pass'] is None],
                  input_hashes=inputs.hashes, input_hashes_before_after_verified=True,
                  new_model_calls=0, new_simulations=0, new_actions=0, parameter_search=False,
                  original_outputs_modified=False, task_scores_modified=False,
                  note='Persona-only rescore. Combine by clip and exact episode hash with new Task scores for joint rates.')
    out.mkdir(parents=True)
    (out/'results.json').write_text(json.dumps(result, indent=2)+'\n')
    with (out/'sample_results.csv').open('w', newline='') as stream:
        columns=['clip_id','dataset','source_run_sha256','persona_constraints_pass_previous',
                 'persona_constraints_pass','applicable','status']
        writer=csv.DictWriter(stream,fieldnames=columns,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    lines=['# Fixed persona half-tolerance rescore', '',
        'Saved metrics only; no model or simulation rerun. Original scores and actions remain unchanged.', '',
        '| Dataset | Samples | Previous PASS | New PASS | New rate |', '|---|---:|---:|---:|---:|']
    for name,c in counts.items():
        lines.append(f"| {name} | {c['samples']} | {c['previous_passed']} | {c['passed']} | {c['rate_percent']:.2f}% |")
    lines += ['', 'Gait: halve the normalized RMS acceptance radius. AUTSL/WLASL/NTU: halve each source-history ratio interval half-width without moving its center. ActionSense/ARCTIC: apply their existing frozen calibration first, then halve the resulting interval half-width. EPIC: unchanged; its order/reversal-count constraints and detector settings are not an upper-distance acceptance tolerance.', '',
        'This is a post-hoc development sensitivity and frozen future criterion, not independent held-out performance. No target success rate was optimized. Task success is separate; this report does not replace the Task rescore.', '']
    (out/'README.md').write_text('\n'.join(lines))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=ROOT/'manifests/v2d_release/official_v2d_20261114.json')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();result=rescore(args.manifest,args.out)
    print(json.dumps({k:result[k] for k in ('samples','evaluated','passed','rate_percent','by_dataset','unavailable_ids')},indent=2))


if __name__ == '__main__':
    main()
