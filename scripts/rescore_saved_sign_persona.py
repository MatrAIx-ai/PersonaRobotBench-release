"""Offline SIGN persona audit and explicitly versioned development measurement.

Reads retained bytes only; never imports a simulator, runner, or model client.
summary.json always reports ORIGINAL_FROZEN applicability. A separate
versioned_native_adapter/summary.json measures the original source intervals
against a fixed qualified native positive control and the whole native scored
window. This is retrospective development, NOT completion of the old criterion.
"""
from __future__ import annotations

import argparse
import ast
import copy
import csv
import hashlib
import json
import math
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import v2d_persona_contract as original
import v2d_robot_motion_features as motion

ROOT = Path(__file__).resolve().parents[1]
STAGING = Path('/home/haichao/code/persona_pilot_staging/validation_runs')
FROZEN = Path('/home/haichao/code/PersonaRobotBench-heavy6-astra-validation-20261113')
FROZEN_COMMIT = '79a51979912287f4d30ce2cd5276bce867962c1d'
SCHEMA = 'saved_sign_persona_offline.v1'
MODE = 'VERSIONED_NATIVE_ADAPTER'
SCOPE = ('DEVELOPMENT_ADAPTER: retrospective same-user interval consistency under a new '
         'whole-native-scored-window and qualified-native-positive denominator. Not the '
         'original checker-ready criterion, held-out evaluation, linguistic recognition, '
         'or evidence the model was conditioned on measured historical proportions.')
WINDOW = ('Every original measured frame except the contiguous initial_settle prefix; '
          'all preparation, holds, refusals, replanning and final frames retained. '
          'No PASS-dependent window, duration normalization or terminal-prefix selection.')
QUALIFICATIONS = {
    'heavy': ('reports/v2d_sign_development_20261113/heavy_original_twelve_control_qualification.json',
              '0388ba812b1644a2d1bcbf8047e4a54e445a041077a058ef75a4f8985e67dc2f', 12),
    'sister': ('reports/v2d_sign_development_20261113/sister201_native_qualification.json',
               '19f29e9ae7912a54255c27f7ea35df49eed3f588eec575159bbc53e1387a2176', 3),
    'tree': ('reports/v2d_sign_development_20261113/tree211_native_qualification_bound.json',
             'd86b405ecb0487886f50a704caccc78453497454c71c3fdfc79abba60966e814', 3),
    'cry': ('reports/v2d_sign_development_20261113/cry255_native_qualification.json',
            '3b29e793a7358194ee658ee66ba6dc74dc4dd504f05c1e6a19abf77a22dfba36', 9),
    'brother': ('reports/v2d_sign_development_20261113/brother249_native_qualification.json',
                'ff45f0a86776d758c99e23ae5bd6f1c9d5cfa80e909c7ff69afefd0005f4e9c3', 11),
    'enjoy_your_meal': (str(STAGING/'enjoy227_full11_qualification_20261113_run01/qualification.json'),
                         'a1a84bc7709936392a6bdfc26575eb902adbd180edebf14460f224c7925c00c9', 11),
    'hungry': (str(STAGING/'hungry225_full10_qualification_20261113_run01/qualification.json'),
               '21d112bd19c5884b79f41a4f4f9e566ee5b2605b7b781a14755decc7214cbcea', 10),
    'family': (str(STAGING/'family217_full9_qualification_20261113_run01/qualification.json'),
               'ae00697efc5d4d7cfa0d0a3bc76b338293d745987d408a35cdcd0f44c6be3057', 9),
    'computer': (str(STAGING/'computer314_full10_qualification_20261113_run01/qualification.json'),
                 '1074fe92ce5da316c6e0762e110440ea7bfa2baa3dba8f43a1b36e88bee5effc', 10),
}
GAPS = {
    'heavy': 'Legacy six-frame quiet shoulder-height/palms-up ready predicate is not the native lowering onset; no calibrated legacy ready-state equivalence.',
    'sister': 'Legacy two-fingertip chin landmark/ready geometry differs from native paired-finger chin proxy and authored rise; no calibrated landmark transfer.',
    'tree': 'Legacy bilateral raise ready form differs from native upright-over-cross-forearm static manual variant; no equivalent lexical onset.',
    'cry': 'Legacy V/two-eye-tip ready geometry differs from native selected-index site/downstroke proxy; no calibrated landmark transfer.',
    'brother': 'Legacy neck/thumb site ready uses frozen head/hand landmarks; native geometric site/carry does not prove those ready predicates.',
    'enjoy_your_meal': 'Legacy stomach-circle/turn/offer phases differ from native palm-site/offer, whose stomach circle is explicitly unscored.',
    'hungry': 'Legacy flat-five abdomen ready differs from native palm-up neutral shake; original lexical onset is not established.',
    'family': 'Legacy separated-hand ready then wrist contact differs from native static crossed-wrist hold; contact start cannot replace the pre-approach ready state.',
    'computer': 'Legacy C-form circle on base wrist differs from native forearm pass; no original circle/ready geometry equivalence.',
}
MECHANICS = ('family', 'form', 'hands', 'hand_contact', 'criteria', 'control_placement', 'scene')
PHYSICAL_MODULES = ('components_sign_humanoid_scene.py', 'components_sign_humanoid_kinematics.py',
                    'components_sign_humanoid_metrics.py')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    return {'path': str(path.resolve()), 'sha256': sha(path)}


class Inputs:
    """Hash captured bytes on read and rehash every original at final publication."""
    def __init__(self):
        self.hashes = {}

    def bind(self, path, expected=None):
        path = Path(path).resolve()
        actual = sha(path)
        if expected is not None and actual != expected:
            raise ValueError(f'Input hash mismatch: {path}')
        if str(path) in self.hashes and self.hashes[str(path)] != actual:
            raise ValueError(f'Input changed during audit: {path}')
        self.hashes[str(path)] = actual
        return {'path': str(path), 'sha256': actual}

    def read(self, path, expected=None):
        path = Path(path).resolve()
        raw = path.read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        if expected is not None and actual != expected:
            raise ValueError(f'Input hash mismatch: {path}')
        if str(path) in self.hashes and self.hashes[str(path)] != actual:
            raise ValueError(f'Input changed during audit: {path}')
        self.hashes[str(path)] = actual
        return json.loads(raw)

    def verify(self):
        for path, expected in self.hashes.items():
            if sha(path) != expected:
                raise ValueError(f'Input changed before publication: {path}')


def canonical_scene(scene):
    """Only relocate asset path strings whose content hashes remain in the record."""
    result = copy.deepcopy(scene)
    for item in result.get('assets', {}).values():
        if isinstance(item, dict) and 'path' in item:
            if not any('sha' in key for key in item):
                raise ValueError('Unhashed relocated scene asset')
            item.pop('path')
    return result


def native_window(trace, events):
    """Derive window from the producer's recorded phase and retain full actions."""
    if not trace or not events:
        raise ValueError('Missing full raw trace or action history')
    times = np.asarray([frame['t'] for frame in trace], float)
    if not np.isfinite(times).all() or not np.all(np.diff(times) > 0):
        raise ValueError('Nonfinite/nonmonotonic measured clock')
    excluded = [i for i, frame in enumerate(trace) if frame['phase'] == 'initial_settle']
    if excluded != list(range(len(excluded))):
        raise ValueError('initial_settle is not a contiguous prefix')
    if len(trace) - len(excluded) < 4:
        raise ValueError('Insufficient native scored frames')
    start = float(times[len(excluded)])
    intervals = []
    for event in events:
        a, b = event['start_s'], event['end_s']
        if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in (a, b)) or b < a:
            raise ValueError('Invalid action interval')
        if intervals and a < intervals[-1][1] - 1e-7:
            raise ValueError('Action history reordered or overlapping')
        intervals.append((a, b))
    tolerance = 1 / 30 + 1e-6  # Original native observation cadence, no changed times.
    if abs(intervals[0][0] - start) > tolerance or abs(intervals[-1][1] - times[-1]) > tolerance:
        raise ValueError('Full action history does not cover native scored window')
    if any(a - previous > tolerance for (_, previous), (a, _) in zip(intervals, intervals[1:])):
        raise ValueError('Action history has an unexplained clock gap')
    return dict(start_s=start, end_s=float(times[-1]), excluded_initial_settle_frames=len(excluded),
                included_frames=len(times) - len(excluded), total_frames=len(times), actions=len(events),
                action_interval_sha256=digest(intervals), all_action_indices=[e['index'] for e in events],
                action_status_counts=dict(Counter(e['result']['status'] for e in events)), selection=WINDOW)


def measured_features(episode, trace, window):
    tracks = motion.native_link_tracks(episode, trace=trace)
    times, links = tracks
    width = np.linalg.norm(links['left_shoulder_pitch_link'] - links['right_shoulder_pitch_link'], axis=1)
    up = (links['left_shoulder_pitch_link'] + links['right_shoulder_pitch_link']) / 2 - links['pelvis']
    cross = np.cross(links['left_shoulder_pitch_link'] - links['right_shoulder_pitch_link'], up)
    if np.min(width) <= 1e-6 or np.min(np.linalg.norm(cross, axis=1)) <= 1e-9:
        raise ValueError('Degenerate measured body frame')
    features = motion.episode_features(episode, window['start_s'], tracks=tracks)
    if not all(math.isfinite(features[side][feature]) for side in ('left', 'right')
               for feature in ('lateral_range', 'vertical_range', 'frontal_path')):
        raise ValueError('Nonfinite original wrist feature')
    return features


def signature(protocol, inputs, job):
    modules = {}
    for name in PHYSICAL_MODULES:
        expected = protocol['frozen_source_hashes']['scripts/' + name]
        inputs.bind(job/'scripts'/name, expected)
        modules[name] = expected
    # The measured scene is compared completely as well. Different planner/driver
    # wrappers are disclosed; no action policy or score is imported from a control.
    driver = protocol['frozen_source_hashes']['scripts/components_sign_humanoid.py']
    inputs.bind(job/'scripts/components_sign_humanoid.py', driver)
    assets = {}
    for label in ('external_hand_asset', 'robot_body_asset'):
        value = protocol[label]
        inputs.bind(value['path'], value['entrypoint_sha256'])
        for relative, expected in value['directory_file_hashes'].items():
            inputs.bind(Path(value['directory'])/relative, expected)
        assets[label] = {k: value[k] for k in ('entrypoint_sha256', 'directory_file_hashes')}
    return dict(physical_modules=modules, assets=assets, runtime=protocol['runtime']), driver


def control_reference(action, inputs):
    filename, expected, count = QUALIFICATIONS[action]
    path = Path(filename) if Path(filename).is_absolute() else ROOT/filename
    q = inputs.read(path, expected)
    rows = q.get('controls', q.get('results'))
    if not str(q.get('status', '')).startswith('QUALIFIED_') or len(rows) != count:
        raise ValueError('Full native qualification is absent')
    if len({r['mode'] for r in rows}) != count:
        raise ValueError('Duplicate native control role')
    row = next(r for r in rows if r['mode'] == 'positive')  # Fixed role, no search/ranking.
    folder = Path(row['native_directory'])
    metadata = dict(row['metadata_sha256'])
    for rel, key in [('episode/trace.json', 'raw_trace_sha256'), ('episode/scene.json', 'saved_scene_sha256'),
                     ('episode/measurements.json', 'saved_measurements_sha256')]:
        if key in row:
            metadata[rel] = row[key]
    for rel, expected_hash in metadata.items():
        inputs.bind(folder/rel, expected_hash)
    for key in ('retained_audit', 'fresh_raw_audit'):
        if key in row:
            inputs.bind(row[key]['path'], row[key]['sha256'])
    if 'audit_path' in row:
        inputs.bind(row['audit_path'], row['audit_sha256'])
    v = inputs.read(folder/'episode/verification.json')
    e = inputs.read(folder/'execution.json')
    protocol = inputs.read(folder/'protocol.json')
    if (v['source_condition']['semantic_action'] != action or v['task_outcome'] != 'PASS'
            or v['physics_validation'] != 'PASS_SCOPED' or e['driver_exit'] != 0
            or e['cleanup_errors'] or e['model_requested'] is not False
            or protocol['max_model_requests'] != 0):
        raise ValueError('Reference is not a healthy qualified zero-model positive')
    if row.get('checks') and not all(row['checks'].values()):
        raise ValueError('Qualified positive has failed checks')
    contract = inputs.read(folder/'job/configs/tasks'/Path(protocol['contract_source_path']).name,
                           protocol['contract_sha256'])
    sig, driver = signature(protocol, inputs, folder/'job')
    scene = inputs.read(folder/'episode/scene.json')
    events = inputs.read(folder/'episode/autonomous_events.json')
    trace = inputs.read(folder/'episode/trace.json', metadata['episode/trace.json'])
    window = native_window(trace, events)
    features = measured_features(folder/'episode', trace, window)
    return dict(action=action, qualification=inputs.bind(path, expected), control_role='positive',
                reference_source=v['source_condition'], episode=str(folder/'episode'),
                reference_trace=inputs.bind(folder/'episode/trace.json'), window=window, features=features,
                min_axis_motion=original.MIN_AXIS_MOTION, native_signature=sig, driver_sha256=driver,
                scene_sha256=digest(canonical_scene(scene)), mechanics={k: contract.get(k) for k in MECHANICS},
                source_persona_qualification=False, scope=SCOPE, model_features_loaded=False)


def adapt_criteria(criteria, calibration):
    result = copy.deepcopy(criteria)
    invalid = []
    for rule in result['constraints']:
        value = calibration['features'][rule['side']][rule['feature']]
        if not math.isfinite(value) or value < original.MIN_AXIS_MOTION:
            invalid.append(dict(feature=rule['feature'], measured_neutral=value, minimum=original.MIN_AXIS_MOTION))
        rule['neutral_value'] = value
        rule['timing'] = WINDOW
        rule['applicability'] = 'Retrospective native scored-window development adapter; original source interval retained.'
    if invalid:
        raise ValueError('Native neutral feature below unchanged MIN_AXIS_MOTION: ' + json.dumps(invalid))
    result['schema'] = 'v2d_persona_criteria.native_scored_window_development.v1'
    result['scope'] = SCOPE
    result['neutral'] = dict(evidence=calibration['episode'], trace_sha256=calibration['reference_trace']['sha256'],
                             start_s=calibration['window']['start_s'], role='fixed positive',
                             qualification=calibration['qualification'])
    return result


def future_persona_input(criteria, public, interface, manifest):
    """Allowlisted public facts and medians; no acceptance bounds or robot neutral."""
    binding = criteria['binding']
    query = manifest[binding['query_id']]
    if (digest(query) != binding['source_record_sha256']
            or str(query['user_id']) != str(binding['user_id'])
            or query['action'] != interface['semantic_action']
            or public['source'] != dict(dataset=binding['source_dataset'], user_id=binding['user_id'])):
        raise ValueError('Original released query/public identity mismatch')
    supports = {s['support_id']: s for s in public['support_inventory']}
    if len(supports) != len(public['support_inventory']):
        raise ValueError('Duplicate public support')
    for support_id, support in supports.items():
        source = manifest[support_id]
        if (source['sample_id'] == query['sample_id'] or source['action'] == query['action']
                or str(source['user_id']) != str(query['user_id'])
                or support['semantic_action'] != source['action']
                or digest(source) != support['source_record_sha256']):
            raise ValueError('Foreign/query/changed released support')
    summaries = []
    for rule in criteria['constraints']:
        evidence = rule['evidence']
        if len(evidence) < original.MIN_SUPPORT or len({e['sample_id'] for e in evidence}) != len(evidence):
            raise ValueError('Original support count/uniqueness invalid')
        for e in evidence:
            if e['sample_id'] not in supports or e['action'] != supports[e['sample_id']]['semantic_action']:
                raise ValueError('Criterion evidence is not released own other-action support')
            if (not all(math.isfinite(e[k]) and e[k] >= 0 for k in ('value', 'baseline', 'ratio'))
                    or e['baseline'] <= 0 or not math.isclose(e['ratio'], e['value']/e['baseline'], rel_tol=1e-10)):
                raise ValueError('Frozen source evidence ratio inconsistent')
        lo, hi = original.interval([e['ratio'] for e in evidence])
        if not np.allclose([lo, hi], [rule['minimum'], rule['maximum']], atol=1e-12, rtol=1e-12):
            raise ValueError('Frozen same-user quantile interval inconsistent')
        summaries.append(dict(feature=rule['feature'], source_wrist=rule['side'],
            ratio_to_other_signers_median=float(np.median([e['ratio'] for e in evidence])),
            independent_recordings=len(evidence), support_ids=[e['sample_id'] for e in evidence],
            units='dimensionless ratio', frame=rule['frame'],
            evidence_origin='Original frozen released-source feature evidence; no new query-motion extraction',
            comparison='Each own other-action recording divided by other users on that support action'))
    return dict(schema='v2d.future_sign_persona_input.v1', future_input_not_original_request=True,
                source=copy.deepcopy(public['source']), source_sample_id=query['sample_id'],
                semantic_action=query['action'], verified_user_facts=copy.deepcopy(public['verified_user_facts']),
                task_conditions=copy.deepcopy(public['task_conditions']),
                support_inventory=copy.deepcopy(public['support_inventory']), measured_support_summary=summaries,
                usage='Apply measured same-user other-action proportions only where the task permits. This is future input, not a replacement for historical requests.',
                historical_requests_modified=False, private_criterion_or_robot_calibration_included=False,
                new_api_calls=0, new_simulations=0)


def original_compatibility(criteria, interface, run, inputs):
    neutral = criteria['neutral']
    source = Path(neutral['evidence'])/'trace.json'
    exists = source.is_file()
    found = inputs.bind(source, neutral['trace_sha256']) if exists else None
    reasons = []
    if not exists:
        reasons.append('ORIGINAL_NEUTRAL_TRACE_UNAVAILABLE')
    reasons.append('ORIGINAL_CALIBRATED_GEOMETRY_AND_CHECKER_READY_NOT_TRANSFERRED')
    action = interface['semantic_action']
    result = original.score(criteria, '.', None, run['task_success'])
    return dict(status='BLOCKED', criteria_mode='ORIGINAL_FROZEN', persona_success=None,
                old_rule_score=result, neutral=neutral, found_neutral=found, failure_codes=reasons,
                failure_reason=GAPS.get(action, 'No original checker-ready/geometry equivalence.'),
                ready_s=None, task_checker=interface['checkers']['task'],
                note='No invented ready time; native onset/hold time is not substituted. This function checks the exact frozen neutral path only; broader inventory searches are separate evidence.')


def frozen_features(inputs):
    """Same original scorer/feature functions, plus explicit native storage adapter."""
    for name in ('v2d_persona_contract.py', 'v2d_persona_validity.py', 'v2d_source_motion_features.py'):
        inputs.bind(ROOT/'scripts'/name, sha(FROZEN/'scripts'/name))
        inputs.bind(FROZEN/'scripts'/name)
    old = ast.parse((FROZEN/'scripts/v2d_robot_motion_features.py').read_text())
    new = ast.parse((ROOT/'scripts/v2d_robot_motion_features.py').read_text())
    for name in ('episode_features',):
        select = lambda tree: next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        if ast.dump(select(old), include_attributes=False) != ast.dump(select(new), include_attributes=False):
            raise ValueError('Original body-frame/15Hz feature function changed')
    inputs.bind(FROZEN/'scripts/v2d_robot_motion_features.py')
    inputs.bind(ROOT/'scripts/v2d_robot_motion_features.py')
    inputs.bind(__file__)


def load_inventory(snapshot, coverage, inputs, ids=None):
    inputs.bind(snapshot); inputs.bind(coverage)
    with Path(snapshot).open() as stream:
        snapshots = {int(row['clip_id']): row for row in csv.DictReader(stream)}
    with Path(coverage).open() as stream:
        rows = [row for row in csv.DictReader(stream) if 201 <= int(row['clip_id']) <= 400
                and row['criteria_status'] == 'FROZEN' and int(row['constraint_count']) > 0]
    if len(rows) != 57:
        raise ValueError('Original SIGN cohort must contain exactly57 criteria, before optional filtering')
    if ids is not None:
        if not ids <= {int(row['clip_id']) for row in rows}:
            raise ValueError('Requested ID lacks an original frozen SIGN criterion')
        rows = [row for row in rows if int(row['clip_id']) in ids]
    prepared = []
    for row in rows:
        clip = int(row['clip_id']); state = snapshots[clip]
        path = ROOT/row['criteria_path']
        oldpath = FROZEN/row['criteria_path']
        criteria = inputs.read(path, sha(oldpath)); inputs.bind(oldpath)
        interface = inputs.read(path.parent/'task_interface.json')
        binding = criteria['binding']
        if (str(binding['query_id']) != row['sample_id'] or str(binding['user_id']) != row['user_id']
                or binding['source_dataset'] != row['dataset']):
            raise ValueError(f'Original criterion source mismatch: {clip}')
        prepared.append((row, state, criteria, path, interface))
    return prepared


def verify_archive_payloads(manifest, archive_dir, source_run, expected_run_sha, inputs):
    """Require historical expected hashes, including a trace changed before audit."""
    source_run = Path(source_run).resolve()
    if (Path(manifest['source_run_dir']).resolve() != source_run.parent
            or manifest['valid_executions'] != 1 or manifest['run_status'] != 'COMPLETED'):
        raise ValueError('Archive belongs to another or invalid episode')
    wanted = ('run.json', 'sign/protocol.json', 'sign/episode/trace.json', 'sign/episode/scene.json',
              'sign/episode/autonomous_events.json', 'sign/episode/verification.json',
              'sign/episode/measurements.json')
    records = {name: [r for r in manifest['files'] if r['source_relative'] == name] for name in wanted}
    if any(len(rows) != 1 for rows in records.values()):
        raise ValueError('Archive lacks unique original episode inputs')
    if records['run.json'][0]['source_sha256'] != expected_run_sha:
        raise ValueError('Archive does not bind the frozen snapshot outcome')
    result = {}
    for name, rows in records.items():
        record = rows[0]
        source = source_run.parent/name
        if Path(record['original_path']).resolve() != source.resolve():
            raise ValueError('Archive source pointer differs')
        stored = (Path(archive_dir)/record['archive_relative']).resolve()
        if not stored.is_relative_to(Path(archive_dir).resolve()):
            raise ValueError('Archive payload escapes archive directory')
        inputs.bind(stored, record['stored_sha256'])
        result[name] = inputs.bind(source, record['source_sha256'])
    return result


def published_archive_closure(state, criteria, inputs):
    source_run = Path(state['report']).resolve()
    batch = inputs.read(source_run.parent.parent/'batch.json')
    matches = [r for r in batch['runs'] if r['clip_id'] == int(state['clip_id'])
               and Path(r['run_dir']).resolve() == source_run.parent]
    if len(matches) != 1 or matches[0]['report_sha256'] != state['run_sha256']:
        raise ValueError('Batch does not bind exact snapshot execution')
    staging_manifest = Path(matches[0]['archive']['manifest_path']).resolve()
    archive_root = STAGING/'v2d_repair_continue_20261113/archives'
    relative = staging_manifest.relative_to(archive_root)
    published = ROOT/'results/v2d/repair_continuation_20261113'/relative
    # Read-only Git lookup authenticates the preexisting published manifest;
    # recording a newly computed hash alone would not authenticate old raw data.
    revision = subprocess.run(['git','rev-parse','HEAD'], cwd=ROOT, check=True,
                              capture_output=True, text=True).stdout.strip()
    raw = subprocess.run(['git','show',f'{revision}:{published.relative_to(ROOT)}'], cwd=ROOT,
                         check=True, capture_output=True).stdout
    expected = hashlib.sha256(raw).hexdigest()
    manifest = inputs.read(published, expected)
    inputs.bind(staging_manifest, expected)
    if (manifest['clip_id'] != int(state['clip_id'])
            or manifest['source_binding'] != criteria['binding']):
        raise ValueError('Published archive source identity differs from original criterion')
    records = verify_archive_payloads(manifest, published.parent, source_run, state['run_sha256'], inputs)
    return dict(manifest=inputs.bind(published, expected), git_revision=revision,
                archived_status=manifest['status'], missing_evidence=manifest['missing_evidence'],
                records=records, scope='Original raw inputs authenticated by already-published immutable same-episode manifest; pending persona archive status is not rewritten.')


def model_metadata(state, criteria, interface, inputs):
    path = Path(state['report'])
    run = inputs.read(path, state['run_sha256'])
    if run['clip_id'] != int(state['clip_id']) or run['valid_executions'] != 1 or run['status'] != 'COMPLETED':
        raise ValueError('Snapshot does not bind a completed valid own execution')
    folder = path.parent/'sign'
    protocol = inputs.read(folder/'protocol.json')
    verification = inputs.read(folder/'episode/verification.json')
    condition = verification['source_condition']
    b = criteria['binding']
    if (condition['dataset'] != b['source_dataset'] or condition['sample_id'] != b['query_id']
            or str(condition['user_id']) != str(b['user_id'])
            or condition['semantic_action'] != interface['semantic_action']
            or protocol['clip_id'] != run['clip_id'] or verification['clip_id'] != run['clip_id']
            or protocol['source_sample']['sample_id'] != b['query_id']):
        raise ValueError('Saved model/source/criterion identity mismatch')
    if (verification['task_outcome'] == 'PASS') is not run['task_success']:
        raise ValueError('Original task outcome mismatch')
    contract = inputs.read(folder/'job/configs/tasks'/Path(protocol['contract_source_path']).name,
                           protocol['contract_sha256'])
    if contract['source_condition'] != condition:
        raise ValueError('Copied task contract has foreign source')
    inputs.bind(folder/'job/profile_policy_input.json', protocol['profile_handoff']['sha256'])
    profile = inputs.read(folder/'job/profile_policy_input.json')
    inference = inputs.read(run['evidence']['inference_audit'])
    if inference['status'] != 'PASS_INFERENCE_AND_ACTION_PROVENANCE':
        raise ValueError('Saved inference/action provenance did not pass')
    # In particular this binds the COMPLETE action history before selecting a
    # timing window. A later prefix that happened to pass is never substituted.
    for filename, expected in inference['evidence_sha256'].items():
        inputs.bind(filename, expected)
    archive = published_archive_closure(state, criteria, inputs)
    return path, run, folder, protocol, verification, contract, profile, archive


def joint_verdict(scored, task_success):
    checks = scored['checks']
    if not checks or any(c['status'] not in ('PASS', 'FAIL') for c in checks):
        return 'BLOCKED', None
    # Preserve the original raw scorer status, but a measured task failure is
    # an evaluable joint failure even if all separate feature checks pass.
    return 'SCORED', bool(task_success and all(c['status'] == 'PASS' for c in checks))


def summary(rows, mode, inputs, calibration_manifest=None):
    return dict(schema=SCHEMA, created_at_utc=datetime.now(timezone.utc).isoformat(), criteria_mode=mode,
                scope='Original frozen SIGN criterion applicability audit' if mode == 'ORIGINAL_FROZEN' else SCOPE,
                counts=dict(total=len(rows), status=dict(Counter(r['status'] for r in rows)),
                            persona_pass=sum(r['persona_success'] is True for r in rows),
                            persona_fail=sum(r['persona_success'] is False for r in rows),
                            persona_null=sum(r['persona_success'] is None for r in rows)),
                new_api_calls=0, new_simulations=0, new_replays=0, existing_scores_overwritten=0,
                original_frozen_producer=dict(path=str(FROZEN), commit=FROZEN_COMMIT),
                calibration_manifest=calibration_manifest, rows=rows,
                input_hashes_before_and_after_verified=True, input_hashes=inputs.hashes)


def run_offline(snapshot, coverage, out, ids=None, criteria_mode='BOTH'):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    inputs = Inputs(); frozen_features(inputs)
    (out/'rescorer_source.py').write_bytes(Path(__file__).read_bytes())
    inventory = load_inventory(snapshot, coverage, inputs, ids)
    public_inputs = {}
    for row, state, criteria, path, interface in inventory:
        public_path = path.parent/'public_context.json'
        public = inputs.read(public_path, sha(FROZEN/row['criteria_path'].replace('criteria.json', 'public_context.json')))
        manifest = inputs.read(ROOT/'manifests'/f"{row['dataset']}.json")
        public_inputs[int(row['clip_id'])] = write_new(out/f"clip{row['clip_id']}"/'persona_input.json',
            future_persona_input(criteria, public, interface, {x['sample_id']: x for x in manifest['samples']}))
    calibrations = {}; calibration_manifest = None
    if criteria_mode != 'ORIGINAL_FROZEN':
        actions = sorted({item[4]['semantic_action'] for item in inventory if item[1]['valid'] == 'True'})
        # Crucial ordering: NO model trace is opened until every reference is frozen.
        for action in actions:
            try:
                value = control_reference(action, inputs)
                value['input_hashes'] = dict(inputs.hashes)
                ref = write_new(out/'versioned_native_adapter/calibration'/f'{action}.json', value)
                calibrations[action] = (value, ref)
            except (ValueError, OSError, KeyError) as exc:
                value = dict(status='BLOCKED', reason=str(exc), action=action)
                ref = write_new(out/'versioned_native_adapter/calibration'/f'{action}.json', value)
                calibrations[action] = (value, ref)
        inputs.verify()
        calibration_manifest = write_new(out/'versioned_native_adapter/calibration_manifest.json',
            dict(schema=SCHEMA, frozen_before_any_model_trajectory_read=True,
                 calibration_selection='Single exact positive role in each pinned full qualification; no alternate control search.',
                 window=WINDOW, min_axis_motion=original.MIN_AXIS_MOTION,
                 exposure='Retrospective design; original task outcomes and prior repair diagnoses were known. Model wrist feature values were not used to choose reference, window or thresholds.',
                 references={a: r for a, (_, r) in calibrations.items()}, new_api_calls=0, new_simulations=0))
    original_rows = []; adapter_rows = []
    for coverage_row, state, criteria, criteria_path, interface in inventory:
        clip = int(state['clip_id']); action = interface['semantic_action']
        common = dict(clip_id=clip, dataset=coverage_row['dataset'], sample_id=coverage_row['sample_id'],
                      user_id=coverage_row['user_id'], semantic_action=action,
                      source_run=None, source_run_sha256=None, task_success=None, persona_success=None,
                      future_persona_input=public_inputs[clip],
                      criteria_path=str(criteria_path.resolve()), criteria_sha256=sha(criteria_path),
                      provenance_paths=[inputs.bind(criteria_path), inputs.bind(criteria_path.parent/'task_interface.json')])
        if state['valid'] != 'True' or not state['report']:
            row = dict(common, status='NOT_RUN', criteria_mode='ORIGINAL_FROZEN',
                       failure_reason='No current valid saved execution in the fixed snapshot.', compatibility='NO_EXECUTION')
            original_rows.append(row)
            adapter_rows.append(dict(row, criteria_mode=MODE))
            continue
        try:
            path, run, folder, protocol, verification, contract, profile, archive = model_metadata(state, criteria, interface, inputs)
            common.update(source_run=inputs.bind(path), source_run_sha256=state['run_sha256'], task_success=run['task_success'],
                          physical_quality=run['physical_quality'], original_model_persona_success=run.get('persona_success'),
                          original_model_persona_scope=run.get('metrics', {}).get('source_persona'),
                          original_rule_scope=run.get('metrics', {}).get('original_source_persona'),
                          source_condition=verification['source_condition'], original_archive_closure=archive)
            common['provenance_paths'] += [inputs.bind(folder/'protocol.json'), inputs.bind(folder/'episode/verification.json'),
                                            inputs.bind(folder/'episode/autonomous_events.json')]
            orig = original_compatibility(criteria, interface, run, inputs)
            original_rows.append(dict(common, **orig))
            if criteria_mode == 'ORIGINAL_FROZEN':
                continue
            calibration, ref = calibrations[action]
            if calibration.get('status') == 'BLOCKED':
                raise ValueError('Reference calibration blocked: ' + calibration['reason'])
            # Rehash the frozen calibration before any model trajectory read.
            if sha(ref['path']) != ref['sha256']:
                raise ValueError('Frozen calibration changed')
            derived = adapt_criteria(criteria, calibration)
            sig, driver = signature(protocol, inputs, folder/'job')
            if sig != calibration['native_signature']:
                raise ValueError('Actual/reference physical modules, runtime or asset hashes differ')
            scene = inputs.read(folder/'episode/scene.json')
            if digest(canonical_scene(scene)) != calibration['scene_sha256']:
                raise ValueError('Actual/reference full measured scene differs beyond hashed asset location')
            if {k: contract.get(k) for k in MECHANICS} != calibration['mechanics']:
                raise ValueError('Actual/reference native mechanical contract differs')
            trace = inputs.read(folder/'episode/trace.json')
            events = inputs.read(folder/'episode/autonomous_events.json')
            window = native_window(trace, events)
            measured = measured_features(folder/'episode', trace, window)
            # Unchanged original score(), interval comparison, and task-PASS gate.
            # ready_s below is an explicitly new adapter window parameter, never
            # presented as the legacy checker's ready state.
            scored = original.score(derived, folder/'episode', {'metrics': {'ready_s': window['start_s']}}, run['task_success'])
            del trace
            if any(abs(c['measured']-measured['right'][c['feature']]) > 1e-12 for c in scored['checks']):
                raise ValueError('Original feature/score recomputation differs')
            examples = original.controls(derived, calibration['episode'], {'metrics': {'ready_s': calibration['window']['start_s']}})
            if not examples['passed']:
                raise ValueError('Fixed synthetic measurement decision regression failed')
            dref = write_new(out/'versioned_native_adapter/criteria'/f'clip_{clip}.json', derived)
            status, joint = joint_verdict(scored, run['task_success'])
            value = dict(common, status=status,
                         criteria_mode=MODE, criteria_path=dref['path'], criteria_sha256=dref['sha256'],
                         persona_success=joint,
                         failure_reason=None if status == 'SCORED' else scored.get('note'),
                         compatibility='EXPLICIT_RETROSPECTIVE_DEVELOPMENT_ADAPTER_ONLY', original_frozen=orig,
                         calibration=ref, window=window, measured=measured, score=scored, measurement_regressions=examples,
                         native_driver_hashes=dict(reference=calibration['driver_sha256'], actual=driver,
                                                  note='Policy wrappers may differ; three physical/measurement modules, full scene, native contract and assets must match.'),
                         model_conditioning=dict(original_handoff_sha256=criteria.get('handoff_sha256'),
                                                 actual_handoff_sha256=protocol['profile_handoff']['sha256'],
                                                 actual_measured_support_summary_present=bool(profile.get('measured_support_summary')),
                                                 no_retroactive_conditioning_claim=True), scope=SCOPE)
            adapter_rows.append(value)
        except (ValueError, OSError, KeyError, IndexError, TypeError) as exc:
            if not any(r['clip_id'] == clip for r in original_rows):
                original_rows.append(dict(common, status='BLOCKED', criteria_mode='ORIGINAL_FROZEN',
                                          failure_reason=str(exc), compatibility='INPUT_OR_MAPPING_BLOCKED'))
            adapter_rows.append(dict(common, status='BLOCKED', criteria_mode=MODE,
                                     failure_reason=str(exc), compatibility='INPUT_OR_MAPPING_BLOCKED'))
    inputs.verify()
    for row in original_rows:
        write_new(out/f"clip{row['clip_id']}"/'original_score.json', row)
    if criteria_mode != 'ORIGINAL_FROZEN':
        for row in adapter_rows:
            write_new(out/'versioned_native_adapter'/f"clip{row['clip_id']}"/'score.json', row)
    original_summary = summary(original_rows, 'ORIGINAL_FROZEN', inputs)
    original_summary['versioned_adapter_summary'] = (str(out/'versioned_native_adapter/summary.json')
                                                    if criteria_mode != 'ORIGINAL_FROZEN' else None)
    write_new(out/'summary.json', original_summary)
    if criteria_mode != 'ORIGINAL_FROZEN':
        inputs.verify()
        write_new(out/'versioned_native_adapter/summary.json', summary(adapter_rows, MODE, inputs, calibration_manifest))
    return original_summary, adapter_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--coverage', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--ids', type=int, nargs='+', help='Subset of original57; omitted means all57.')
    parser.add_argument('--criteria-mode', choices=('BOTH', 'ORIGINAL_FROZEN'), default='BOTH')
    args = parser.parse_args()
    if args.ids and len(args.ids) != len(set(args.ids)):
        parser.error('--ids must be distinct')
    ids = set(args.ids) if args.ids else None
    original_summary, adapter = run_offline(args.snapshot, args.coverage, args.out, ids, args.criteria_mode)
    print(json.dumps(dict(original=original_summary['counts'], adapter_status=dict(Counter(r['status'] for r in adapter)),
                          adapter_pass=sum(r['persona_success'] is True for r in adapter),
                          adapter_fail=sum(r['persona_success'] is False for r in adapter), new_api_calls=0, new_simulations=0)))


if __name__ == '__main__':
    main()
