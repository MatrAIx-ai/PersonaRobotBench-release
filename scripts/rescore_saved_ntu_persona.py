"""Offline original NTU persona scoring from saved measurements; no runner or simulator.

Original frozen intervals, source history and feature equations are retained.
This creates sidecars only. A score does not retroactively establish that the
actor was shown the historical measured summary or demonstrate causal benefit.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import v2d_persona_contract as scorer
import v2d_persona_validity as validity
import v2d_robot_motion_features as motion
import v2d_source_motion_features as source_motion

REGRESSION = {602, 651, 658}
CONTACT = {602, 617, 618}
SCHEMA = 'v2d.offline_original_ntu_persona/1'
EVIDENCE_CATALOG = ROOT / 'reports/v2d_offline_persona_20261114/criteria_evidence_final.json'
# Root's completed pre-rescoring inventory anchors the otherwise uncommitted
# historical full674 archive, as well as locating the Git-committed archives.
EVIDENCE_CATALOG_SHA256 = 'aabc07924c968d18b71e418a228ee1a391c29659c9c72a2ed942f102eaf0ba78'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


class Closure:
    def __init__(self):
        self.hashes = {}

    def capture(self, path, expected=None):
        path = Path(path).resolve(strict=True)
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        require(expected is None or digest == expected, 'Input hash mismatch: ' + str(path))
        require(str(path) not in self.hashes or self.hashes[str(path)] == digest,
                'Input changed during audit: ' + str(path))
        self.hashes[str(path)] = digest
        return path, data

    def bind(self, path, expected=None):
        return self.capture(path, expected)[0]

    def read(self, path, expected=None):
        return json.loads(self.capture(path, expected)[1])

    def record(self, folder, name):
        folder = Path(folder)
        path = folder / name
        path, data = self.capture(path if path.is_file() else folder / (name + '.gz'))
        return json.loads(gzip.decompress(data) if path.suffix == '.gz' else data)

    def verify(self):
        for path, digest in self.hashes.items():
            require(sha(path) == digest, 'Input changed after scoring: ' + path)


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def safe_archive_child(root, relative):
    relative = Path(relative)
    require(not relative.is_absolute() and '..' not in relative.parts,
            'Archive path escapes its own run')
    path = (Path(root) / relative).resolve(strict=True)
    require(path.is_relative_to(Path(root).resolve()), 'Archive symlink escapes its own run')
    return path


def committed_manifest(path, data):
    """Where committed, require the historical manifest bytes in Git too."""
    result = subprocess.run(['git', '-C', str(path.parent), 'rev-parse', '--show-toplevel'],
                            capture_output=True, check=False)
    if result.returncode:
        return dict(status='CATALOG_HASH_ANCHOR_ONLY', reason='Archive directory is outside Git')
    repo = Path(result.stdout.decode().strip())
    commit = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD']).decode().strip()
    relative = path.relative_to(repo).as_posix()
    original = subprocess.run(['git', '-C', str(repo), 'show', f'{commit}:{relative}'],
                              capture_output=True, check=False)
    if original.returncode:
        return dict(status='CATALOG_HASH_ANCHOR_ONLY', reason='Historical archive manifest is not committed',
                    repository=str(repo), checked_commit=commit, relative_path=relative)
    require(original.stdout == data, 'Archive manifest differs from committed Git bytes')
    return dict(status='COMMITTED_BYTES_IDENTICAL', repository=str(repo), commit=commit,
                relative_path=relative, sha256=hashlib.sha256(original.stdout).hexdigest())


def archive_provenance(number, row, catalog_row, criterion_path, closure):
    """Validate historical recorded hashes before any actual trajectory is scored."""
    run_path = Path(row['report']).resolve(strict=True)
    run = run_path.parent
    require(catalog_row['clip_id'] == number and catalog_row['dataset'] == 'ntu120'
            and Path(catalog_row['report']).resolve() == run_path
            and catalog_row['run_sha256'] == row['run_sha256'], 'Archive catalog run/source binding differs')
    criteria_records = [v for v in catalog_row['criterion_inventory_paths']
                        if Path(v['path']).resolve() == criterion_path.resolve()]
    require(len(criteria_records) == 1, 'Original criterion missing from anchored catalog')
    criteria = closure.read(criterion_path, criteria_records[0]['sha256'])
    require(len(catalog_row['archives']) == 1, 'Expected exactly one historical archive for this run')
    entry = catalog_row['archives'][0]
    manifest_path, manifest_bytes = closure.capture(entry['manifest'], entry['manifest_sha256'])
    git_anchor = committed_manifest(manifest_path, manifest_bytes)
    manifest = json.loads(manifest_bytes)
    require(manifest['schema_version'] == 'v2d-action-archive/1'
            and manifest['clip_id'] == number and Path(manifest['source_run_dir']).resolve() == run
            and manifest['original_attempt'] == run.name and manifest['run_id'] == run.parent.name
            and manifest['run_status'] == 'COMPLETED' and manifest['valid_executions'] == 1
            and manifest['status'] in ('ARCHIVED', 'PARTIAL')
            and set(manifest['missing_evidence']) <= {'persona_checker'},
            'Archive manifest is foreign, invalid, or missing raw evidence')
    if manifest.get('source_binding') is not None:
        require(manifest['source_binding'] == criteria['binding'], 'Archive source/persona binding differs')
    files = {f['source_relative']: f for f in manifest['files']}
    require(len(files) == len(manifest['files']) and 'run.json' in files and 'public_context.json' in files,
            'Archive has duplicate paths or lacks original run/public context')
    require(files['run.json']['source_sha256'] == row['run_sha256'], 'Archived original run hash differs')
    selected = {'run.json', 'public_context.json'}
    for data in entry['data_files']:
        archived = files.get(data['source_relative'])
        require(archived is not None and all(archived[k] == data[k] for k in
                ('source_relative', 'archive_relative', 'source_sha256', 'stored_sha256')),
                'Catalog raw evidence differs from historical manifest')
        selected.add(data['source_relative'])
    selected.update(k for k in files if Path(k).name in
        {'trace.json', 'trace.json.gz', 'verification.json', 'verification.json.gz', 'events.json',
         'autonomous_events.json', 'scene.json', 'initial.usda', 'protocol.json', 'prepared.json',
         'public_context.json', 'source_persona_score.json', 'source_persona_score.json.gz'})
    require({'trace', 'verification', 'events'} <= {d['category'] for d in entry['data_files']},
            'Historical archive lacks required trajectory/verification/events')
    pairs = []
    for relative in sorted(selected):
        archived = files[relative]
        source_path = safe_archive_child(run, relative)
        require(Path(archived['original_path']).resolve() == source_path,
                'Archived original path does not match its own run')
        stored_path = safe_archive_child(manifest_path.parent, archived['archive_relative'])
        _, source_bytes = closure.capture(source_path, archived['source_sha256'])
        _, stored_bytes = closure.capture(stored_path, archived['stored_sha256'])
        require(archived['encoding'] in ('identity', 'gzip_added'), 'Unsupported historical archive encoding')
        decoded = gzip.decompress(stored_bytes) if archived['encoding'] == 'gzip_added' else stored_bytes
        require(len(source_bytes) == archived['source_bytes'] and len(stored_bytes) == archived['stored_bytes']
                and len(decoded) == archived['decoded_bytes']
                and hashlib.sha256(decoded).hexdigest() == archived['decoded_sha256']
                and decoded == source_bytes, 'Historical archive payload or decoded source bytes differ')
        pairs.append(dict(source_path=str(source_path), archive_path=str(stored_path),
                          source_sha256=archived['source_sha256'], stored_sha256=archived['stored_sha256']))
    archived_public = closure.read(run/'public_context.json', files['public_context.json']['source_sha256'])
    require(archived_public['binding'] == criteria['binding'], 'Archived public source binding differs')
    archived_run = closure.read(run_path, files['run.json']['source_sha256'])
    require(archived_run['clip_id'] == number and archived_run['task_success'] is manifest['task_success'],
            'Archived run identity or task verdict differs')
    return dict(status='HISTORICAL_ARCHIVE_HASHES_VERIFIED', manifest_path=str(manifest_path),
        manifest_sha256=entry['manifest_sha256'], original_run_sha256=files['run.json']['source_sha256'],
        git_anchor=git_anchor, original_archive_status=manifest['status'],
        original_missing_evidence=manifest['missing_evidence'], file_pairs=pairs,
        source_identity='Exact archived run/clip and public query/user/source-record binding',
        contact_scene_note='Contact scene files not archived remain bound by archived verification plus original calibration audit; no replacement scene' if number in CONTACT else None)


def validate_tracks(times, tracks):
    times = np.asarray(times, dtype=float)
    require(len(times) >= 4 and np.isfinite(times).all() and np.all(np.diff(times) > 0),
            'Saved measurements need finite, strictly increasing native times')
    require(set(motion.WRIST_LINKS) <= set(tracks), 'Missing measured body-frame or wrist link')
    for name in motion.WRIST_LINKS:
        value = np.asarray(tracks[name], dtype=float)
        require(value.shape == (len(times), 3) and np.isfinite(value).all(),
                'Nonfinite or incomplete measured link: ' + name)
    left, right, pelvis = (tracks[n] for n in ('left_shoulder_pitch_link', 'right_shoulder_pitch_link', 'pelvis'))
    lateral = left - right
    widths = np.linalg.norm(lateral, axis=1)
    require(np.all(widths > 1e-6), 'Degenerate shoulder-width frame')
    axis = lateral / widths[:, None]
    up = .5 * (left + right) - pelvis
    up -= np.sum(up * axis, axis=1)[:, None] * axis
    require(np.all(np.linalg.norm(up, axis=1) > 1e-6), 'Degenerate pelvis/shoulder up frame')


def validate_measured_link_storage(trace, paths):
    """The full measured array uses report paths; frame.links is a sparse alias view."""
    names = [path.rsplit('/', 1)[-1] for path in paths]
    require(len(paths) == len(set(paths)) and all(names.count(n) == 1 for n in motion.WRIST_LINKS),
            'Required measured wrist/body origins are missing or ambiguous')
    for frame in trace:
        positions = np.asarray(frame['link_positions_m'])
        require(positions.shape == (len(paths), 3), 'Incomplete native measured link positions')
        require(isinstance(frame['links'], dict), 'Native sparse measured link view must be named')
        for name, position in frame['links'].items():
            require(names.count(name) == 1 and np.array_equal(positions[names.index(name)], position),
                    'Sparse link view differs from full measured array')


def validate_binding(criteria, public, source, manifest):
    require(criteria.get('schema') == 'v2d_persona_criteria.v2' and criteria.get('status') == 'FROZEN'
            and criteria.get('constraints'), 'No nonempty original frozen criterion')
    require(criteria['binding'] == public['binding'], 'Criterion/public source binding differs')
    binding = criteria['binding']
    require(binding['source_dataset'] == 'ntu120' and binding['query_id'] == source['sample_id']
            and binding['user_id'] == str(source['user_id'])
            and binding['source_record_sha256'] == json_hash(source), 'Original source identity/hash differs')
    support = {row['support_id']: row for row in public['support']}
    require(len(support) == len(public['support']), 'Duplicate public support identity')
    for p in support.values():
        record = manifest.get(p['support_id'])
        require(record is not None and str(record['user_id']) == binding['user_id']
                and record['action'] == p['semantic_action'] != source['action']
                and record['sample_id'] != source['sample_id']
                and p['source_record_sha256'] == json_hash(record),
                'Public support is foreign, query-action or changed')
    for rule in criteria['constraints']:
        require(rule['kind'] == 'range' and rule['feature'] in validity.FEATURES
                and rule['frame'] == 'body frame, shoulder-width units, frontal plane'
                and rule['side'] in ('right', 'left'), 'Unsupported original measurement convention')
        require(all(isinstance(rule[k], (int, float)) and not isinstance(rule[k], bool)
                    and np.isfinite(rule[k]) for k in ('minimum', 'maximum', 'neutral_value'))
                and 0 <= rule['minimum'] <= rule['maximum'] and rule['neutral_value'] > 0,
                'Invalid original interval or denominator')
        evidence = rule['evidence']
        require(len(evidence) >= 6 and len({e['sample_id'] for e in evidence}) == len(evidence),
                'Insufficient or duplicate frozen support')
        for e in evidence:
            record = manifest.get(e['sample_id'])
            p = support.get(e['sample_id'])
            require(record is not None and p is not None and record['sample_id'] != source['sample_id']
                    and str(record['user_id']) == binding['user_id']
                    and record['action'] == p['semantic_action'] == e['action']
                    and record['action'] != source['action']
                    and p['source_record_sha256'] == json_hash(record),
                    'Foreign, missing or query-action support in original criterion')


def source_features(manifest, staging, closure):
    from persona_robot_bench.datasets.ntu120 import NTU120Dataset
    closure.bind(ROOT / 'persona_robot_bench/datasets/ntu120.py')
    rows = []
    for record in manifest.values():
        path = closure.bind(staging / record['source_file'], record['provenance']['skeleton_sha256'])
        parsed = NTU120Dataset.read_skeleton(path)
        positions = parsed['positions'] if isinstance(parsed, dict) else parsed[0]
        rows.append(dict(dataset='ntu120', sample_id=record['sample_id'], user_id=str(record['user_id']),
                         action=record['action'], **source_motion.skeleton_features(positions)))
    return rows


def check_frozen_source_equations(criteria, source, rows):
    """Reproduce support values/ratios/quantiles without changing any threshold."""
    side = 'active' if source['action'] in ('put on headphone', 'take off headphone') else 'right'
    group = {(r['dataset'], r['sample_id']): 'all' for r in rows}
    results = []
    for rule in criteria['constraints']:
        comparable = validity.ratios(rows, rule['feature'], group, side)
        indexed = {r['sample_id']: r for r in comparable}
        for evidence in rule['evidence']:
            computed = indexed[evidence['sample_id']]
            for old, new in (('value', 'value'), ('baseline', 'baseline'), ('ratio', 'rho')):
                require(np.isclose(evidence[old], computed[new], rtol=1e-9, atol=1e-10),
                        'Released-source feature or support ratio changed')
        interval = validity.interval([e['ratio'] for e in rule['evidence']])
        require(np.allclose(interval, [rule['minimum'], rule['maximum']], rtol=1e-10, atol=1e-10),
                'Original frozen quantile interval did not reproduce')
        mine = [r for r in comparable if r['user'] == str(source['user_id'])]
        others = [r for r in comparable if r['user'] != str(source['user_id'])]
        gate = validity.user_gate(mine, others)
        require(gate['admitted'] and np.isclose(gate['coverage'], rule['validity']['coverage'])
                and np.isclose(gate['rejection'], rule['validity']['other_user_rejection']),
                'Original source reliability gate did not reproduce')
        if criteria.get('baseline'):
            expected = float(np.median([validity.wrist(r, side)[rule['feature']] for r in rows
                                       if r['action'] == source['action'] and r['user_id'] != str(source['user_id'])]))
            require(np.isclose(expected, rule['neutral_value'], rtol=1e-10, atol=1e-10)
                    and expected == criteria['baseline']['values'][rule['feature']],
                    'Frozen other-user action baseline did not reproduce')
        results.append(dict(feature=rule['feature'], support_records=len(rule['evidence']),
                            interval_reproduced=True, reliability_reproduced=True,
                            denominator_kind=criteria.get('baseline', {}).get('kind', 'original scripted neutral control')))
    return results


def check_gesture_convention(criteria, interface, producer):
    require(interface['task_package'] == 'v2d_g1_sharpa_gesture_v2'
            and criteria['neutral'].get('start_s') == 0.0
            and criteria.get('baseline', {}).get('kind') == 'median of other users on this action, right wrist, released recordings',
            'Gesture is not the original whole-cycle human-baseline convention')
    require(all(c['timing'] == 'after the checker ready state' and c['side'] == 'right'
                for c in criteria['constraints']), 'Gesture timing/side differs')
    require('NEUTRAL_RESULT = dict(metrics=dict(ready_s=0.0))' in producer
            and "persona.score(private, run/'job/evidence', NEUTRAL_RESULT, task)" in producer,
            'Original gesture producer does not establish the zero-time scoring window')


def actor_summary_presence(public):
    """Recognize saved structured summaries and the original contact inline format."""
    if isinstance(public.get('measured_support_summary'), list) and public['measured_support_summary']:
        return dict(present=True, representation='STRUCTURED_FIELD')
    marker = "Measured from this user's independent recordings of other actions: "
    for field in ('instruction', 'personalized_instruction'):
        instruction = public.get(field, '')
        if marker in instruction:
            try:
                rows, _ = json.JSONDecoder().raw_decode(instruction.split(marker, 1)[1])
                if isinstance(rows, list) and rows and all(
                    isinstance(r, dict) and 'feature' in r and 'ratio_to_other_performers_median' in r
                    and isinstance(r.get('independent_recordings'), int) and r['independent_recordings'] > 0
                    for r in rows):
                    return dict(present=True, representation='ORIGINAL_INLINE_JSON')
            except (ValueError, TypeError):
                pass
    return dict(present=False, representation='ABSENT')


def future_persona_input(public, criteria, source, source_rows):
    """Export public facts plus support medians only, never private score parameters."""
    side = 'active' if source['action'] in ('put on headphone', 'take off headphone') else 'right'
    group = {(r['dataset'], r['sample_id']): 'all' for r in source_rows}
    summaries = []
    for rule in criteria['constraints']:
        values = {r['sample_id']: r for r in validity.ratios(source_rows, rule['feature'], group, side)}
        ids = [e['sample_id'] for e in rule['evidence']]
        require(source['sample_id'] not in ids and all(
            values[i]['action'] != source['action'] and values[i]['user'] == str(source['user_id']) for i in ids),
            'Future summary contains query motion or foreign-user support')
        summaries.append(dict(feature=rule['feature'], source_wrist=side,
            ratio_to_other_performers_median=float(np.median([values[i]['rho'] for i in ids])),
            independent_recordings=len(ids), support_ids=ids, units='dimensionless ratio',
            source_measurement_frame='body frame, shoulder-width units, frontal plane',
            comparison='Each other-action support recording divided by the median of other performers on that support action'))
    # Copy exact released public identity/profile/history. Do not copy arbitrary
    # fields from a criterion, actor wrapper, or personalized instruction.
    allowed = ('binding', 'profile', 'support', 'history_protocol', 'condition',
               'dataset_contract', 'raw_instruction', 'semantic_action')
    result = {k: public[k] for k in allowed}
    result.update(schema='v2d.future_ntu_persona_input/1', future_input_not_original_request=True,
        measured_support_summary=summaries,
        usage='Apply the measured other-action support proportions only where the requested task allows. These are released-source observations, not robot constraints or action commands.',
        source_scope='Same-user other-action support only; no query motion, execution outcome, private acceptance intervals or robot calibration values.',
        historical_model_request_modified=False, new_model_calls=0)
    return result


def saved_tracks(number, run, criteria, criterion_path, closure):
    if number in CONTACT:
        report = closure.read(run / 'run.json')
        evidence = Path(report['evidence']['recording'])
        protocol = closure.read(run / 'protocol.json')
        verification = closure.record(evidence, 'verification.json')
        trace = closure.record(evidence, 'trace.json')
        scene_rel = protocol['source']['scene']
        scene = run / 'job' / scene_rel
        original_audit = criterion_path.parent / ('final_evidence_audit.json' if number == 602 else 'inference_audit.json')
        calibration = closure.read(original_audit)
        for key, name in [('scene_sha256', 'initial.usda'), ('scene_json_sha256', 'scene.json')]:
            closure.bind(scene / name, calibration[key])
            require(verification[key] == calibration[key], 'Original contact calibration scene differs from execution')
        require(all(c['timing'] == 'whole episode' for c in criteria['constraints']), 'Unknown contact time window')
        names = verification['joint_names']
        require(len(names) == len(set(names)) and len(trace) >= 4, 'Invalid saved contact joint inventory')
        require(all(len(f['joint_positions_rad']) == len(names) and np.isfinite(f['joint_positions_rad']).all()
                    for f in trace), 'Missing/nonfinite measured contact joint positions')
        require(all(a['t'] < b['t'] for a,b in zip(trace,trace[1:])), 'Contact timestamps changed or reversed')
        # The original contact scorer uses measured q plus this exact frozen USD;
        # no commanded target, trajectory synthesis, simulation or pose editing.
        tracks = motion.contact_tracks(evidence, scene)
        for name in ('interaction_geometry.py',):
            closure.bind(ROOT / 'scripts' / name)
        scope = dict(kind='ORIGINAL_CONTACT_MEASURED_JOINT_FK', start_s=0.,
            original_scene_and_config_identical=True, original_stride=4,
            neutral_value_unchanged=True, neutral_trace_rerun=False,
            calibration='Frozen scalar retained; exact original calibrated scene and original FK equations verified')
    else:
        evidence = run / 'native/run/job/evidence'
        verification = closure.record(evidence, 'verification.json')
        trace = closure.record(evidence, 'trace.json')
        prepared = closure.read(run / 'native/prepared.json')
        interface = closure.read(criterion_path.parent / 'task_interface.json')
        producer_path = next(Path(p) for p in prepared['input_sha256'] if p.endswith('/scripts/v2d_g1_gesture_run.py'))
        producer = closure.bind(producer_path, prepared['input_sha256'][str(producer_path)]).read_text()
        check_gesture_convention(criteria, interface, producer)
        require(verification['clip'] == number and verification['gesture'] == interface['gesture']
                and verification['status'] == 'EXECUTED', 'Saved native gesture identity differs')
        paths = verification['link_paths']
        validate_measured_link_storage(trace, paths)
        tracks = motion.link_tracks(evidence)
        closure.bind(run / 'native/public_context.json', prepared['public_context_sha256'])
        scope = dict(kind='ORIGINAL_GESTURE_MEASURED_LINKS', start_s=0.,
            timing_authority=str(producer_path), original_explicit_ready_s=0.,
            calibration='Frozen other-users same-action human baseline, reproduced from released skeletons; robot neutral was measurement-control only')
    validate_tracks(*tracks)
    return evidence, tracks, scope


def score_one(number, row, criterion_path, manifest, source_rows, closure):
    run_path = closure.bind(row['report'], row['run_sha256'])
    report = closure.read(run_path)
    require(report['valid_executions'] == 1 and report['status'] == 'COMPLETED'
            and type(report['task_success']) is bool and report['clip_id'] == number, 'Episode is not a valid completed own-source run')
    run = run_path.parent
    criteria = closure.read(criterion_path)
    public = closure.read(run / 'public_context.json', criteria.get('handoff_sha256'))
    source = manifest[criteria['binding']['query_id']]
    validate_binding(criteria, public, source, manifest)
    equations = check_frozen_source_equations(criteria, source, source_rows)
    future_input = future_persona_input(public, criteria, source, source_rows)
    evidence, tracks, compatibility = saved_tracks(number, run, criteria, criterion_path, closure)
    measured = motion.episode_features(evidence, 0., tracks=tracks)
    if number in CONTACT:
        protocol = closure.read(run / 'protocol.json')
        result = scorer.score_contact(criteria, evidence, run / 'job' / protocol['source']['scene'], report['task_success'])
    else:
        result = scorer.score(criteria, evidence, {'metrics': {'ready_s': 0.}}, report['task_success'])
    require(result['checks'] and all(c['status'] in ('PASS','FAIL') for c in result['checks']),
            'Original feature checks are not completely measurable')
    joint = bool(report['task_success'] and all(c['status'] == 'PASS' for c in result['checks']))
    regression = None
    if number in REGRESSION:
        saved = closure.read(report['evidence']['source_persona_score'])
        raw = saved.get('native_score', saved)
        require(raw['checks'] == result['checks'] and raw['status'] == result['status']
                and report['persona_success'] is joint, 'Existing original persona score regression differs')
        regression = dict(original_saved_score_identical=True, original_joint_success_identical=True)
    actor_context_path = run / ('public_context.json' if number in CONTACT else 'native/public_context.json')
    presence = actor_summary_presence(closure.read(actor_context_path))
    return dict(clip_id=number,status='SCORED',source_run=str(run_path),source_run_sha256=sha(run_path),
        task_success=report['task_success'],persona_success=joint,criteria_mode='ORIGINAL_FROZEN',
        criteria_path=str(criterion_path),criteria_sha256=sha(criterion_path),failure_reason=None,
        compatibility=compatibility,original_score=result,measured_features=measured,
        source_equation_recheck=equations,source_binding=criteria['binding'],regression=regression,
        actor_conditioning=dict(exact_source_public_context=True,
            original_handoff_bytes_verified=bool(criteria.get('handoff_sha256')),
            measured_support_summary_present=presence['present'],
            measured_summary_representation=presence['representation'],
            inspected_saved_actor_context=str(actor_context_path),
            offline_rescore_does_not_establish_causal_personalization=True),
        future_persona_input=future_input,source_trajectory_modified=False,new_model_calls=0,new_simulations=0)


def run(snapshot, coverage, out, *, ids=None, staging=Path('/home/haichao/code/persona_pilot_staging'),
        evidence_catalog=EVIDENCE_CATALOG):
    out = Path(out).resolve()
    require(not out.exists(), 'Output already exists; choose a new sidecar directory')
    closure = Closure()
    coverage_path, snapshot_path = closure.bind(coverage), closure.bind(snapshot)
    archive_catalog = closure.read(evidence_catalog, EVIDENCE_CATALOG_SHA256)
    require(Path(archive_catalog['snapshot']).resolve() == snapshot_path
            and archive_catalog['snapshot_sha256'] == closure.hashes[str(snapshot_path)],
            'Evidence catalog belongs to another paused snapshot')
    archive_rows = {r['clip_id']: r for r in archive_catalog['rows']}
    require(len(archive_rows) == len(archive_catalog['rows']), 'Duplicate source in evidence catalog')
    inventory = {int(r['clip_id']):r for r in csv.DictReader(coverage_path.open())}
    paused = {int(r['clip_id']):r for r in csv.DictReader(snapshot_path.open())}
    targets = [n for n,r in inventory.items() if r['dataset']=='ntu120' and r['criteria_available']=='True']
    require(len(targets)==36, 'Original NTU inventory must retain exactly36 frozen criteria')
    if ids is not None:
        require(len(ids)==len(set(ids)) and set(ids)<=set(targets), 'Requested IDs are not distinct original NTU criteria')
        targets = sorted(ids)
    out.mkdir(parents=True)
    for module in (scorer, validity, motion, source_motion):
        closure.bind(module.__file__)
    closure.bind(__file__)
    manifest = {r['sample_id']:r for r in closure.read(ROOT/'manifests/ntu120.json')['samples']}
    try:
        source_rows = source_features(manifest, Path(staging), closure)
        source_error = None
    except (ValueError, KeyError, OSError, TypeError) as exc:
        source_rows, source_error = [], str(exc)
    results = []
    for number in sorted(targets):
        entry = paused[number]
        criterion_path = ROOT / inventory[number]['criteria_path']
        try:
            require(source_error is None, 'Source feature closure unavailable: '+str(source_error))
            require(entry['valid']=='True', 'No valid saved execution')
            provenance = archive_provenance(number, entry, archive_rows[number], criterion_path, closure)
            value = score_one(number, entry, criterion_path, manifest, source_rows, closure)
            value['archive_provenance'] = provenance
        except (ValueError, KeyError, OSError, TypeError, StopIteration) as exc:
            value = dict(clip_id=number,status='BLOCKED' if entry['valid']=='True' else 'NOT_RUN',
                source_run=entry['report'],source_run_sha256=entry.get('run_sha256'),
                task_success={'True':True,'False':False}.get(entry['task']),persona_success=None,
                criteria_mode='ORIGINAL_FROZEN',criteria_path=str(criterion_path),
                criteria_sha256=sha(criterion_path) if criterion_path.is_file() else None,
                failure_reason=str(exc) or type(exc).__name__,compatibility='NOT_VERIFIED',
                new_model_calls=0,new_simulations=0)
        value['provenance_paths'] = dict(snapshot=str(snapshot_path),coverage=str(coverage_path),
            source_manifest=str(ROOT/'manifests/ntu120.json'),closure=str(out/'input_closure.json'),
            historical_evidence_catalog=str(Path(evidence_catalog).resolve()))
        results.append(value)
        print(json.dumps(dict(clip_id=number,status=value['status'],persona_success=value['persona_success'],failure_reason=value['failure_reason'])),flush=True)
    closure.verify()
    # Keep exact helper bytes even after future repository edits.
    (out/'rescorer_source.py').write_bytes(Path(__file__).read_bytes())
    closure_record=dict(status='INPUT_HASHES_VERIFIED_BEFORE_AND_AFTER',files=closure.hashes,
        raw_source_feature_extraction='Original NTU skeleton parser/body frame/nominal30Hz; no new timing or tracking-state substitution',
        new_model_calls=0,new_simulations=0)
    (out/'input_closure.json').write_text(json.dumps(closure_record,indent=2)+'\n')
    for value in results:
        future_input = value.pop('future_persona_input', None)
        if future_input is not None:
            actor_dir = out / f"clip{value['clip_id']}"
            actor_dir.mkdir()
            actor_path = actor_dir / 'persona_input.json'
            actor_path.write_text(json.dumps(future_input,indent=2,allow_nan=False)+'\n')
            value['future_persona_input'] = dict(path=str(actor_path),sha256=sha(actor_path),
                future_input_not_original_request=True)
        (out/f"clip{value['clip_id']}.json").write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    summary=dict(schema=SCHEMA,status='OFFLINE_RESCORING_COMPLETE',rows=results,
        target_count=len(results),scored=sum(r['status']=='SCORED' for r in results),
        joint_pass=sum(r['persona_success'] is True for r in results),joint_fail=sum(r['persona_success'] is False for r in results),
        blocked=sum(r['status']=='BLOCKED' for r in results),not_run=sum(r['status']=='NOT_RUN' for r in results),
        regression_ids=sorted(set(targets)&REGRESSION),newly_scored_ids=[r['clip_id'] for r in results if r['status']=='SCORED' and r['clip_id'] not in REGRESSION],
        original_artifacts_modified=False,original_thresholds_changed=False,criteria_mode='ORIGINAL_FROZEN',
        new_model_calls=0,new_simulations=0,new_replays=0,paid_api_calls=0,
        future_persona_inputs=sum('future_persona_input' in r for r in results),
        historical_archive_verified=sum(r.get('archive_provenance',{}).get('status') ==
            'HISTORICAL_ARCHIVE_HASHES_VERIFIED' for r in results),
        original_measured_summary_missing_ids=[r['clip_id'] for r in results
            if r.get('actor_conditioning',{}).get('measured_support_summary_present') is False],
        source_persona_scope='Original frozen same-user support consistency; not identity recognition or causal evidence that persona conditioning changed behavior.',
        input_closure=dict(path=str(out/'input_closure.json'),sha256=sha(out/'input_closure.json')))
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    return summary


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot',type=Path,required=True)
    parser.add_argument('--coverage',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--ids',type=int,nargs='+')
    parser.add_argument('--staging-root',type=Path,default=Path('/home/haichao/code/persona_pilot_staging'))
    parser.add_argument('--evidence-catalog',type=Path,default=EVIDENCE_CATALOG)
    args=parser.parse_args()
    result=run(args.snapshot,args.coverage,args.out,ids=args.ids,staging=args.staging_root,
               evidence_catalog=args.evidence_catalog)
    print(json.dumps({k:result[k] for k in ('status','target_count','scored','joint_pass','joint_fail','blocked')}))
