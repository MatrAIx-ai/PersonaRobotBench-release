"""Explicit source413 cross-part model audit, original numeric checks retained.

Derived from the unchanged generic ARCTIC episode auditor; only the explicit
source413 model/sensor facade and its two fixed checker result roles differ.
No actor launch, old attempt rescore, or finite-difference slip replacement.
"""
import argparse
import builtins
from collections import Counter
import gzip
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import types


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def artifact(path):
    path = Path(path)
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path))


def fixed_pair_failed_checks(checker):
    if set(checker) != {'selected', 'opposing'}:
        raise ValueError('Both explicit original-checker relation results are required')
    return [role + ':' + row['name'] for role in ('selected', 'opposing')
            for row in checker[role]['checks'] if not row['passed']]


def bound_supplement_verifier(plan, scripts=None):
    """Compile the two separately pinned CPU helpers without reopening root imports."""
    scripts = Path(scripts) if scripts is not None else Path(__file__).resolve().parent
    modules, records = {}, []
    for name in ('arctic_persona_pilot', 'arctic_persona20_archive'):
        path = (scripts / (name + '.py')).resolve()
        matches = [r for r in plan['inputs'] if Path(r['path']).resolve() == path]
        assert len(matches) == 1 and artifact(path) == matches[0], 'CPU supplement helper is not uniquely pinned'
        raw = path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == matches[0]['sha256']
        module = types.ModuleType('_verified_cpu_' + name)
        module.__file__ = str(path)
        def checked_import(import_name, globals=None, locals=None, fromlist=(), level=0):
            if import_name == 'arctic_persona_pilot' and level == 0:
                return modules[import_name]
            return builtins.__import__(import_name, globals, locals, fromlist, level)
        module.__dict__['__builtins__'] = dict(vars(builtins), __import__=checked_import)
        exec(compile(raw, str(path), 'exec', dont_inherit=True), module.__dict__)
        modules[name] = module
        records.append(matches[0])
    return modules['arctic_persona20_archive'].verify_supplement, records


def audit(plan_path, plan_sha256, output, supplement_path=None, archive_view=None, retention_source_sha256=None, storage_source_sha256=None):
    assert sha(plan_path) == plan_sha256
    plan = read(plan_path)
    number, source_id = plan['source'], plan['source_id']
    assert number == 413 and source_id == 's07/laptop_grab_01', 'Exact source413 only'
    batch = Path(plan['output_root']).resolve(strict=True)
    rows = read(batch / 'batch.json')['runs']
    assert len(rows) == 1 and rows[0]['clip_id'] == number
    run = Path(rows[0]['run_dir'])
    native = run / 'arctic'
    retention = None
    if archive_view is not None:
        helper_path = Path(__file__).with_name('arctic_persona20_laptop_storage.py' if storage_source_sha256 else 'arctic_persona20_laptop_retention.py')
        helper_bytes = helper_path.read_bytes()
        helper_sha256 = storage_source_sha256 or retention_source_sha256
        assert helper_sha256 and hashlib.sha256(helper_bytes).hexdigest() == helper_sha256, 'Retention verifier source changed'
        retention_module = types.ModuleType('_verified_source413_retention')
        retention_module.__file__ = str(helper_path)
        exec(compile(helper_bytes, str(helper_path), 'exec', dont_inherit=True), retention_module.__dict__)
        retention_module.verify(archive_view, Path(rows[0]['archive']['manifest_path']), plan_path)
        retention = dict(manifest=artifact(archive_view), original_archive=artifact(rows[0]['archive']['manifest_path']), verifier=artifact(helper_path))
    frozen = read(native / 'frozen_producer.json')
    unified_root = Path(plan['producer_root'])
    assert plan['producer_commit'] == '4ac9b5b787ba0b3f9282fa0449b59d98534d08b2'
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=unified_root, text=True).strip() == plan['producer_commit']
    assert not subprocess.check_output(['git', 'status', '--porcelain'], cwd=unified_root)
    route_path = unified_root / 'scripts/arctic_frozen_route.py'
    route_ref = next(ref for ref in plan['inputs'] if Path(ref['path']).resolve() == route_path.resolve())
    assert artifact(route_path) == route_ref
    route_bytes = route_path.read_bytes()
    assert hashlib.sha256(route_bytes).hexdigest() == route_ref['sha256']
    route = types.ModuleType('_verified_source413_frozen_route')
    route.__file__ = str(route_path)
    exec(compile(route_bytes, str(route_path), 'exec', dont_inherit=True), route.__dict__)
    manifest, helper = route.verify_producer(frozen['manifest']['path'], frozen['manifest']['sha256'])
    # Match the qualified source selection before the native registry imports.
    # Previously admitted producer scopes return no additional opt-in.
    os.environ.update(PRB_ARCTIC_REGISTRY_B05='1', **route.producer_source_scope(manifest, number))
    root = Path(frozen['producer_root']).resolve(strict=True)
    assert root == Path(manifest['producer_root']).resolve(strict=True)
    assert frozen['producer_commit'] == manifest['producer_commit']
    excluded = (Path(__file__).resolve().parents[1], unified_root.resolve())
    sys.path[:] = [str(root / 'scripts'), str(root), *[p for p in sys.path if p
        and not any(Path(p).resolve().is_relative_to(x) for x in excluded)]]
    origin_path = Path(output).with_name(Path(output).stem + '_executed_modules.json')
    assert not origin_path.exists(), 'Fresh independent source-origin receipt required'
    recorder = helper.OriginRecorder(manifest, origin_path)
    helper.reject_preloaded(recorder)
    sys.meta_path.insert(0, helper.OriginFinder(recorder))
    assert manifest['producer_commit'] == route.SOURCE413_CROSS_PRODUCER
    worker = importlib.import_module(route.module_names(manifest)['worker'])
    sensors = importlib.import_module('arctic_persona20_laptop_model_sensors')
    from arctic_trace_io import TraceTail
    contract, candidate, task = worker.load_job(native / 'job')
    assert contract['number'] == number
    assert candidate['source']['source_sample']['sample_id'] == source_id
    report = read(native / 'episode/verification.json')
    unified = read(run / 'run.json')
    assert report['status'] == 'MODEL_EPISODE_COMPLETED'
    assert unified['status'] == 'COMPLETED' and unified['valid_executions'] == 1
    trace = native / 'episode/trace.jsonl.gz'
    assert sha(trace) == report['trace_sha256']
    tail, initial = TraceTail(), None
    count = invalid = sleeping = 0
    maxima = dict(selected_force_N=0., opposing_force_N=0., hand_target_abs_rad=0.)
    first_t = last_t = None
    with gzip.open(trace, 'rt') as stream:
        for line in stream:
            frame = json.loads(line)
            count += 1
            first_t = frame['t'] if first_t is None else first_t
            assert last_t is None or frame['t'] > last_t
            last_t = frame['t']
            invalid += frame['contact_measurements_valid'] is not True
            sleeping += any(frame['object_sleep_states'].values())
            maxima['selected_force_N'] = max(maxima['selected_force_N'], frame['selected_contact_patch']['normal_force_N'])
            maxima['opposing_force_N'] = max(maxima['opposing_force_N'], frame['thumb_contact_patch']['normal_force_N'])
            for name, target in zip(frame['joint_names'], frame['joint_targets_rad']):
                if candidate['joints'][name]['group'] == 'hand':
                    maxima['hand_target_abs_rad'] = max(maxima['hand_target_abs_rad'], abs(target))
            if frame['phase'] == 'initial_settle':
                initial = frame
            tail.append(frame)
    assert invalid == sleeping == 0
    rescored = sensors.score_trace(contract['sensor_binding'], initial, tail, run_id='episode')
    assert rescored['strict_task_outcome'] == report['strict_task_outcome']
    assert rescored['physical_quality'] == report['physical_quality']
    assert rescored['checker'] == report['checker']
    events = read(native / 'episode/autonomous_events.json')
    actions = Counter(e['action']['skill'] for e in events)
    motor = [e for e in events if e['action']['skill'] == 'command_joints']
    hand_commands = [e['index'] for e in motor if any(candidate['joints'][j['joint']]['group'] == 'hand' for j in e['action']['joints'])]
    inference = read(native / 'independent_audit.json')
    assert inference['status'] == 'PASS_FULL_G1_INFERENCE_ACTION_PROVENANCE'
    for ref in inference['evidence']:
        assert artifact(ref['path']) == ref
    assert len(events) == report['executed_actions'] == inference['executed_actions']
    assert report['model_calls'] == inference['model_calls'] and 1 <= report['model_calls'] <= plan['max_decisions']
    assert len(events) <= plan['max_actions']
    assert report['simulation_time_s'] <= plan['max_simulation_seconds']
    archive_path = Path(archive_view) if archive_view is not None else Path(rows[0]['archive']['manifest_path'])
    archive = read(archive_path)
    assert archive['status'] in ('ARCHIVED', 'PARTIAL')
    if archive['status'] == 'PARTIAL':
        assert set(archive['missing_evidence']) == {'criteria'} and supplement_path is not None
    supplement_code = []
    if supplement_path is not None:
        verify_supplement, supplement_code = bound_supplement_verifier(plan)
        verify_supplement(supplement_path, archive_path, plan['persona_criterion']['path'])
    for ref in archive['files']:
        stored = archive_path.parent / ref['archive_relative']
        assert stored.stat().st_size == ref['stored_bytes'] and sha(stored) == ref['stored_sha256']
        original = Path(ref['original_path'])
        assert original.stat().st_size == ref['source_bytes'] and sha(original) == ref['source_sha256']
        digest, size = hashlib.sha256(), 0
        opener = gzip.open if ref['encoding'].startswith('gzip') else open
        with opener(stored, 'rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
                size += len(block)
        assert digest.hexdigest() == ref['decoded_sha256'] and size == ref['decoded_bytes']
    route.verify_origins(manifest, helper, origin_path,
        required=[route.module_names(manifest)['worker'], 'arctic_persona20_laptop_model_sensors', 'arctic_trace_io'])
    helper.verify_receipt(manifest, origin_path, contract)
    result = dict(status='PASS_INDEPENDENT_REVIEW_OF_VALID_ORIGINAL_GRAB_MODEL_EXECUTION', source=number,
        source_id=source_id, valid_executions=1,
        task_outcome=report['strict_task_outcome'], physical_quality=report['physical_quality']['status'],
        source_persona_outcome='NOT_VALIDATED', model_calls=report['model_calls'], retries=0,
        saved_trace_rows=count, physical_step_callbacks=report['physical_step_callback_count'],
        simulation_time_s=report['simulation_time_s'], saved_time_range_s=[first_t, last_t],
        invalid_contact_rows=invalid, sleeping_rows=sleeping, raw_score_matches=True,
        failed_original_checks=fixed_pair_failed_checks(report['checker']),
        measured_contact_scope='Fixed indexTOP and thumbBASE; per-real-body worst slip; no cross-part force aggregation',
        physical_metrics=report['physical_quality']['metrics'], raw_maxima=maxima,
        termination=report['termination'], action_counts=dict(actions), executed_actions=len(events),
        hand_joint_command_event_indices=hand_commands,
        motor_feedback_failures=[dict(index=e['index'], action=e['action'], result=e['result'])
                                 for e in motor if e['result']['status'] != 'success'],
        diagnosis=('No hand-joint commands were issued; retain raw acquisition/force results and the completed scored outcome.' if not hand_commands else 'Model issued hand-joint commands; retain measured contact/force/tracking results and unchanged scored outcome.'),
        model_plan=artifact(plan_path),
        archive_files_verified=len(archive['files']), archive_bytes=sum(r['stored_bytes'] for r in archive['files']),
        archive_missing_evidence=archive['missing_evidence'],
        base_archive_status_preserved=archive['status'],
        criterion_supplement=artifact(supplement_path) if supplement_path else None,
        archive_exclusions='Native source snapshots and broker drain marker are excluded by existing archive policy; source hashes and frozen producer remain separately bound.',
        evidence={name:artifact(path) for name,path in dict(run=run/'run.json',verification=native/'episode/verification.json',
            raw_trace=trace,events=native/'episode/autonomous_events.json',inference=native/'independent_audit.json',
            contract=native/'job/contract.json',profile=native/'job/profile_policy_input.json',
            frozen_producer=native/'frozen_producer.json',archive_manifest=archive_path).items()},
        auditor=artifact(__file__), auditor_route_source=route_ref,
        original_checker_retention=retention, original_run_or_archive_rewritten=False,
        auditor_executed_source_receipt=artifact(origin_path),
        supplemental_cpu_helper_sources=supplement_code,
        new_model_calls=0, new_simulations=0)
    with Path(output).open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({k:result[k] for k in ('status','task_outcome','physical_quality','model_calls','saved_trace_rows','raw_maxima','archive_files_verified')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--supplement', type=Path)
    parser.add_argument('--archive-view', type=Path)
    parser.add_argument('--retention-source-sha256')
    parser.add_argument('--storage-source-sha256')
    args = parser.parse_args()
    audit(args.plan, args.plan_sha256, args.out, args.supplement, args.archive_view, args.retention_source_sha256, args.storage_source_sha256)
