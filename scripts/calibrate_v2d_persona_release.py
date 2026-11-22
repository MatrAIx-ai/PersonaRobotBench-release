#!/usr/bin/env python3
"""Disclosed development-only uniform calibration of saved AS/AR persona scores.

No model, simulator, replay, feature recomputation or original-score mutation.
Both exact ten-source cohorts must close with measurable features before any
parameter is selected. The entire fixed grid and all per-source results survive.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / 'reports/v2d_persona_release_calibration_20261114/plan01.json'
PLAN_SHA256 = '19e55c2bee9a198559460c2ae551e0aa2dc7471ec323987041bd794567853482'
VERSION = 'v2d_persona_release_calibration_v1'
IDS = {
    'actionsense': [101, 103, 106, 108, 111, 121, 123, 126, 128, 131],
    'arctic': [406, 411, 413, 414, 416, 421, 425, 439, 456, 465],
}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def file_sha(path):
    with Path(path).open('rb') as stream:
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(value, name):
    require(type(value) in (int, float) and math.isfinite(value), 'Invalid finite number: ' + name)
    return float(value)


def bounds_pair(bounds):
    require(isinstance(bounds, list) and len(bounds) == 2, 'Expected two inclusive bounds')
    low, high = [number(v, 'bound') for v in bounds]
    require(0 <= low <= high <= 1, 'Original dimensionless interval outside [0,1]')
    return low, high


def evaluate_persona(dataset, feature_value, original_bounds, parameter):
    """Reusable future-action predicate; feature extraction stays in its old scorer."""
    low, high = bounds_pair(original_bounds)
    parameter = number(parameter, 'global parameter')
    if dataset == 'actionsense':
        require(0 < parameter <= 1, 'AS lambda must be in (0,1]')
        adjusted = [parameter * low, parameter * high]
    elif dataset == 'arctic':
        require(0 <= parameter <= 1, 'AR tau must be in [0,1]')
        adjusted = [max(0., low - parameter), min(1., high + parameter)]
    else:
        raise ValueError('Only the two declared datasets may be calibrated')
    if feature_value is None:
        return {'persona_constraints_pass': None, 'adjusted_bounds_inclusive': adjusted,
                'status': 'PERSONA_UNMEASURABLE'}
    value = number(feature_value, 'original feature')
    require(0 <= value <= 1, 'Original feature outside [0,1]')
    return {'persona_constraints_pass': adjusted[0] <= value <= adjusted[1],
            'adjusted_bounds_inclusive': adjusted, 'status': 'SCORED'}


def parameter_grid(dataset):
    if dataset == 'actionsense':
        return [2 ** (-k / 8) for k in range(97)]  # Largest first: least change wins ties.
    if dataset == 'arctic':
        return [k / 1000 for k in range(1001)]  # Smallest first: least change wins ties.
    raise ValueError('Unknown dataset')


def apply_to_new_score(dataset, score, criterion, calibration_release):
    """Apply one frozen release parameter; never inspect a cohort or search.

    The caller must authenticate the score/criterion files and episode first.
    This pure function checks their semantic identity and original predicate.
    ``calibration_release`` is the selected dataset's emitted criterion.json.
    """
    require(dataset in IDS, 'Only declared release datasets are supported')
    require(calibration_release.get('version') == VERSION + '_' + dataset
            and calibration_release.get('dataset') == dataset
            and calibration_release.get('future_parameter_reselection') is False
            and calibration_release.get('plan_sha256') == PLAN_SHA256,
            'Wrong or mutable calibration release')
    clip = score.get('clip_id')
    require(clip in IDS[dataset] and criterion.get('clip_id') == clip, 'Foreign source criterion')
    if dataset == 'actionsense':
        require(score.get('schema') == 'actionsense.persona20.policy_pause_result/2.1'
                and criterion.get('primary_alpha') == .1, 'Wrong AS feature version')
        source = criterion['intervals']['0.1']
        bounds = [source['minimum'], source['maximum']]
        check = score.get('checks', {}).get('0.1')
        if score.get('status') == 'PERSONA_UNMEASURABLE':
            value = None
        else:
            require(isinstance(check, dict), 'Missing measured AS primary feature')
            require([check['minimum'], check['maximum']] == bounds, 'AS source envelope changed')
            value = check.get('value')
        run = score.get('source_run')
    else:
        require(score.get('schema') in ('arctic.persona20.actual_score/1',
                'arctic.persona20.recovered_actual_score/1')
                and criterion.get('feature') == 'median(d_left/(d_left+d_right))', 'Wrong AR feature version')
        require(score.get('source_id') == criterion.get('query_id'), 'AR source query differs')
        bounds = criterion['frozen_bounds_inclusive']
        require(score.get('frozen_bounds_inclusive') == bounds, 'AR source envelope changed')
        value = score.get('feature_value'); run = score.get('run')
    original = evaluate_persona(dataset, value, bounds, 1. if dataset == 'actionsense' else 0.)
    require(score.get('persona_constraints_pass') is original['persona_constraints_pass'],
            'Original persona predicate differs')
    parameter = calibration_release['parameter']
    require(parameter in parameter_grid(dataset), 'Parameter is outside the frozen finite grid')
    adjusted = evaluate_persona(dataset, value, bounds, parameter)
    return dict(clip_id=clip, dataset=dataset, source_run_sha256=run.get('sha256') if run else None,
                persona_constraints_pass_original=original['persona_constraints_pass'],
                persona_constraints_pass_calibrated=adjusted['persona_constraints_pass'],
                parameter=parameter, criterion_version=calibration_release['version'],
                original_bounds_inclusive=list(bounds), **adjusted,
                provenance_validation_required=True, future_parameter_reselection=False)


def scan_grid(dataset, rows):
    require([r['clip_id'] for r in rows] == IDS[dataset], 'Exact frozen ten-source order required')
    require(all(r.get('valid_executions') == 1 and r.get('feature_value') is not None
                and type(r.get('persona_constraints_pass_original')) is bool for r in rows),
            'Ten valid measurable originals are required before parameter selection')
    grid = []
    for index, parameter in enumerate(parameter_grid(dataset)):
        scores = [dict(clip_id=r['clip_id'], **evaluate_persona(dataset, r['feature_value'],
                  r['original_bounds_inclusive'], parameter)) for r in rows]
        passed = sum(r['persona_constraints_pass'] for r in scores)
        grid.append(dict(index=index, parameter=parameter, passed=passed, evaluated=10, unknown=0,
                         rate_percent=10 * passed, distance_from_target_pass_count=abs(passed - 4), rows=scores))
    # Stable grid order gives the predeclared least-modification tie-break.
    selected = min(grid, key=lambda r: r['distance_from_target_pass_count'])
    return grid, selected


class Inputs:
    def __init__(self, base):
        self.base = Path(base)
        self.hashes = {}

    def path(self, record):
        require(isinstance(record, dict) and isinstance(record.get('path'), str)
                and isinstance(record.get('sha256'), str) and len(record['sha256']) == 64,
                'Missing path/hash artifact binding')
        path = Path(record['path'])
        return (path if path.is_absolute() else self.base / path).resolve()

    def verify(self, record):
        path = self.path(record); expected = record['sha256']
        require(path not in self.hashes or self.hashes[path] == expected, 'Conflicting artifact hashes')
        require(file_sha(path) == expected, 'Input hash mismatch: ' + str(path))
        self.hashes[path] = expected
        return path

    def json(self, record):
        path = self.path(record)
        require(path.stat().st_size <= 32 * 1024 * 1024, 'Unexpected oversized metadata JSON')
        raw = path.read_bytes()
        require(digest(raw) == record['sha256'], 'Metadata hash mismatch: ' + str(path))
        require(path not in self.hashes or self.hashes[path] == record['sha256'], 'Conflicting metadata hashes')
        self.hashes[path] = record['sha256']
        return json.loads(raw)

    def closure(self):
        for path, expected in self.hashes.items():
            require(file_sha(path) == expected, 'Input changed during analysis: ' + str(path))


def refs(value):
    if isinstance(value, dict):
        if isinstance(value.get('path'), str) and isinstance(value.get('sha256'), str):
            yield value
        for child in value.values():
            yield from refs(child)
    elif isinstance(value, list):
        for child in value:
            yield from refs(child)


def same_artifact(first, second, inputs):
    return inputs.path(first) == inputs.path(second) and first['sha256'] == second['sha256']


def extract_row(dataset, row, inputs):
    clip = row['clip_id']
    if any(row.get(k) is None for k in ('source_score', 'source_criterion')):
        return dict(clip_id=clip, dataset=dataset, status='PENDING_OR_UNKNOWN', valid_executions=None,
                    feature_value=None, original_bounds_inclusive=None,
                    persona_constraints_pass_original=None, reason='Required exact-episode score binding is not closed')
    score = inputs.json(row['source_score'])
    recovered = dataset == 'arctic' and score.get('schema') == 'arctic.persona20.recovered_actual_score/1'
    require(row.get('source_run') is not None or recovered, 'Original run binding missing')
    run = inputs.json(row['source_run']) if row.get('source_run') else None
    criterion = inputs.json(row['source_criterion'])
    require(score.get('clip_id') == criterion.get('clip_id') == clip
            and (run is None or run.get('clip_id') == clip), 'Foreign source identity')
    for record in refs(score):
        inputs.verify(record)
    if dataset == 'actionsense':
        require(score.get('schema') == 'actionsense.persona20.policy_pause_result/2.1', 'Only original AS v2.1 is eligible')
        require(same_artifact(score['source_run'], row['source_run'], inputs)
                and same_artifact(score['source_criterion'], row['source_criterion'], inputs), 'AS exact-episode/criterion binding differs')
        require(criterion.get('primary_alpha') == .1, 'AS primary feature changed')
        check = score.get('checks', {}).get('0.1'); source = criterion['intervals']['0.1']
        bounds = [source['minimum'], source['maximum']]
        if score.get('status') == 'PERSONA_UNMEASURABLE':
            require(score.get('persona_constraints_pass') is None, 'Unknown AS feature has a verdict')
            value = None
        else:
            require(isinstance(check, dict), 'Missing AS primary measurement')
            require([check['minimum'], check['maximum']] == bounds, 'AS score/source envelope differs')
            value = check.get('value')
        require(score.get('valid_executions') == 1, 'AS original episode invalid')
        require(run.get('valid_executions') == 1 and run.get('status') == 'COMPLETED', 'AS native run is not valid')
        require(score['task_success'] == run['task_success'] and score['physical_quality'] == run.get('physical_quality'),
                'AS original Task/Physical differs')
    else:
        require(criterion.get('feature') == 'median(d_left/(d_left+d_right))', 'AR original feature differs')
        bounds = criterion['frozen_bounds_inclusive']; value = score.get('feature_value')
        require(score.get('frozen_bounds_inclusive') == bounds, 'AR score/source envelope differs')
        require(score.get('source_id') == criterion.get('query_id'), 'AR source sample differs')
        if score.get('schema') == 'arctic.persona20.actual_score/1':
            require(same_artifact(score['run'], row['source_run'], inputs)
                    and same_artifact(score['source_contract'], row['source_criterion'], inputs), 'AR episode/criterion differs')
            require(score.get('action_valid') is True and run.get('valid_executions') == 1
                    and run.get('status') == 'COMPLETED',
                    'AR original episode invalid')
            require(score['task_success'] == run['task_success'] and score['physical_quality'] == run.get('physical_quality'),
                    'AR original Task/Physical differs')
        elif score.get('schema') == 'arctic.persona20.recovered_actual_score/1':
            require(score.get('valid_executions_recovered') == 1 and score.get('motion_completed_once') is True
                    and score.get('original_run_marked_completed') is False
                    and score.get('new_model_calls') == 0 and score.get('new_simulations') == 0,
                    'AR recovery is not an independent zero-execution closure')
            require({'original_plan', 'original_resource_abort', 'original_trace', 'original_planner_terminal',
                     'original_events', 'criterion', 'geometry', 'exact_cpu_auditor', 'raw_rescore', 'code'}
                    <= score['inputs'].keys(), 'Incomplete recovered original-evidence closure')
            require(same_artifact(score['inputs']['criterion'], row['source_criterion'], inputs), 'Recovered AR criterion differs')
            archive = inputs.json(score['archive'])
            require(archive.get('schema') == 'arctic.persona20.recovered_original_measurements/1'
                    and archive.get('original_attempt_modified') is False
                    and archive.get('original_guard_error_preserved') is True, 'Recovery archive does not preserve original error')
            identity_ref = row.get('episode_identity')
            identity = inputs.json(identity_ref)
            require(identity.get('case', {}).get('clip_id') == clip, 'Recovered episode identity differs')
            source = identity['condition']['condition']['source']
            require(source['dataset'] == 'arctic' and source['sample_id'] == criterion['query_id'],
                    'Recovered source binding differs')
            recorded = [x['source'] for x in archive['files']
                        if isinstance(x.get('source'), dict) and same_artifact(x['source'], identity_ref, inputs)]
            require(len(recorded) == 1
                    and inputs.path(identity_ref).parent == Path(archive['original_attempt_path']).resolve(),
                    'Recovered episode identity not bound to original archive')
            for key in ('original_plan', 'original_resource_abort', 'original_trace', 'original_planner_terminal',
                        'original_events', 'criterion', 'geometry', 'exact_cpu_auditor', 'raw_rescore', 'code'):
                require(same_artifact(score['inputs'][key], archive['inputs'][key], inputs),
                        'Recovery archive/source evidence differs: ' + key)
            raw_check = inputs.json(score['inputs']['raw_rescore'])
            audit = inputs.json(score['inputs']['exact_cpu_auditor'])
            require(audit.get('status') == 'PASS_FULL_G1_INFERENCE_ACTION_PROVENANCE' and audit.get('number') == clip,
                    'Recovered AR action provenance missing')
            require((raw_check['strict_task_outcome'] == 'PASS') == score['task_success']
                    and (raw_check['physical_quality']['status'] == 'PASS') == score['physical_quality'],
                    'Recovered AR task/physical evidence differs')
        else:
            raise ValueError('Unsupported AR original score version')
    low, high = bounds_pair(bounds)
    old = score.get('persona_constraints_pass')
    if value is None:
        require(old is None, 'Unknown feature cannot have a scored old verdict')
        status = 'PERSONA_UNMEASURABLE'
    else:
        value = number(value, 'original measured feature')
        require(0 <= value <= 1 and type(old) is bool and old == (low <= value <= high),
                'Original persona predicate does not reproduce')
        status = 'SCORED'
    return dict(clip_id=clip, dataset=dataset, user_id=criterion.get('user_id', criterion.get('binding', {}).get('user_id')),
                status=status, valid_executions=1,
                original_execution_status=run.get('execution_status', run.get('status')) if run else score['original_execution_status'],
                original_run_present=run is not None, episode_identity=row.get('episode_identity'),
                independently_recovered_episode=recovered, task_success=score['task_success'],
                physical_quality=score.get('physical_quality'), persona_constraints_pass_original=old,
                feature_value=value, original_bounds_inclusive=[low, high],
                source_score=row['source_score'], source_run=row.get('source_run'), source_criterion=row['source_criterion'],
                source_score_sha256=row['source_score']['sha256'],
                source_run_sha256=row['source_run']['sha256'] if row.get('source_run') else None)


def load_cohort(path, dataset):
    path = Path(path).resolve(); raw = path.read_bytes()
    manifest = json.loads(raw); inputs = Inputs(path.parent)
    inputs.hashes[path] = digest(raw)
    require(manifest.get('dataset') == dataset and manifest.get('selected_ids') == IDS[dataset], 'Foreign cohort selection')
    scope = inputs.json(manifest['scope'])
    require(scope.get('selected_ids', scope.get('selected')) == IDS[dataset], 'Input does not match frozen ten-source scope')
    rows = manifest.get('rows', [])
    require([r['clip_id'] for r in rows] == IDS[dataset], 'Input must retain all exact ten rows once')
    extracted = [extract_row(dataset, r, inputs) for r in rows]
    return extracted, inputs, {'path': str(path), 'sha256': digest(raw)}, manifest['scope']


def calibrate(actionsense_input, arctic_input, out):
    require(file_sha(PLAN) == PLAN_SHA256, 'Frozen calibration plan changed')
    out = Path(out).resolve()
    require(not out.exists(), 'Fresh calibration output required')
    cohorts = {}
    for dataset, path in (('actionsense', actionsense_input), ('arctic', arctic_input)):
        cohorts[dataset] = load_cohort(path, dataset)
    ready = all(len(rows) == 10 and all(r.get('valid_executions') == 1 and r.get('feature_value') is not None
                and type(r.get('persona_constraints_pass_original')) is bool for r in rows)
                for rows, _, _, _ in cohorts.values())
    datasets = {}
    for dataset, (rows, inputs, manifest, scope) in cohorts.items():
        result = dict(dataset=dataset, rows=rows, input_manifest=manifest, scope=scope,
                      selected_parameter=None, grid=[], status='NOT_READY_NO_PARAMETER_SELECTED')
        if ready:
            grid, chosen = scan_grid(dataset, rows)
            parameter = chosen['parameter']
            new_rows = []
            for row, verdict in zip(rows, chosen['rows']):
                passed = verdict['persona_constraints_pass']
                new_rows.append(dict(row, persona_constraints_pass=passed,
                    persona_constraints_pass_calibrated=passed, parameter=parameter,
                    criterion_version=VERSION + '_' + dataset,
                    adjusted_bounds_inclusive=verdict['adjusted_bounds_inclusive'],
                    joint_task_persona_success=row['task_success'] and passed))
            result.update(status='CALIBRATED_ON_DECLARED_DEVELOPMENT_EPISODES', rows=new_rows,
                          grid=grid, selected_parameter=parameter,
                          selected_grid_index=chosen['index'], persona_passed=chosen['passed'],
                          persona_evaluated=10, persona_rate_percent=chosen['rate_percent'],
                          target_exactly_reached=chosen['passed'] == 4,
                          criterion_version=VERSION + '_' + dataset,
                          parameter_name='lambda' if dataset == 'actionsense' else 'tau',
                          criterion=dict(version=VERSION + '_' + dataset, dataset=dataset, parameter=parameter,
                            source_bounds='UNCHANGED_PER_SOURCE_ORIGINAL_CRITERION',
                            feature_extractor='ORIGINAL_V2_1' if dataset == 'actionsense' else 'ORIGINAL_HISTORY_GEOMETRY',
                            evaluator='scripts/calibrate_v2d_persona_release.py:apply_to_new_score',
                            calibrated_on_input_manifest=manifest, plan_sha256=PLAN_SHA256,
                            development_only=True, selected_after_observing_outcomes=True,
                            future_parameter_reselection=False))
        inputs.closure()
        result['input_sha256'] = {str(p): h for p, h in sorted(inputs.hashes.items())}
        datasets[dataset] = result
    summary = dict(schema=VERSION, status='CALIBRATED_DEVELOPMENT_ONLY' if ready else 'NOT_READY_NO_PARAMETER_SELECTED',
                   created_at_utc=datetime.now(timezone.utc).isoformat(), datasets=datasets,
                   plan={'path': str(PLAN), 'sha256': PLAN_SHA256}, script_sha256=file_sha(__file__),
                   target_rate=.4, original_scores_changed=False, other_datasets_changed=False,
                   task_and_physical_unchanged=True, additional_trials=0, new_model_calls=0,
                   new_simulations=0, held_out_validation=False,
                   reason=None if ready else 'Both exact ten-source cohorts require ten valid measurable features; no subset is calibrated.')
    for _, inputs, _, _ in cohorts.values():
        inputs.closure()
    out.mkdir(parents=True, exist_ok=False)
    for dataset, result in datasets.items():
        folder = out / dataset; folder.mkdir()
        grid = result.pop('grid')
        raw = (json.dumps(grid, separators=(',', ':'), allow_nan=False) + '\n').encode()
        grid_path = folder / 'all_grid_levels.json'
        grid_path.write_bytes(raw)
        result['grid_levels'] = len(grid)
        result['grid_artifact'] = {'path': str(grid_path), 'sha256': digest(raw), 'bytes': len(raw)}
        if ready:
            (folder / 'criterion.json').write_text(json.dumps(result['criterion'], indent=2, allow_nan=False) + '\n')
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--actionsense-input', type=Path, required=True)
    p.add_argument('--arctic-input', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args(argv)
    result = calibrate(args.actionsense_input, args.arctic_input, args.out)
    print(json.dumps({'status': result['status'], 'out': str(args.out)}, indent=2))
    return 0 if result['status'] == 'CALIBRATED_DEVELOPMENT_ONLY' else 2


if __name__ == '__main__':
    raise SystemExit(main())
