#!/usr/bin/env python3
"""User-requested scheduler cap; preserve frozen actors, attempts and criteria."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import types

LIMITS = {
    "epic": [505, 506, 517, 525, 532, 549, 550, 569, 570, 579],
    "actionsense": [101, 103, 106, 108, 111, 121, 123, 126, 128, 131],
}


class UserLimitReached(Exception):
    pass


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def source_module(path, expected, name):
    path = Path(path).resolve()
    raw = path.read_bytes()
    if sha(raw) != expected:
        raise ValueError('Scheduler source changed: ' + str(path))
    module = types.ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(raw, str(path), 'exec'), module.__dict__)
    return module


def bounded_rows(rows, family, anchor_present=True):
    expected = LIMITS[family] if anchor_present else LIMITS[family][1:]
    ids = [r['clip_id'] for r in rows]
    if ids[:len(expected)] != expected or len(ids) != len(set(ids)):
        raise ValueError('Frozen case order/source differs from the user-capped prefix')
    return rows[:len(expected)]


def guard_command(original, allowed):
    def command(case, *args, **kwargs):
        if case['clip_id'] not in allowed:
            # Called before the original batch writes a condition or starts any child.
            raise UserLimitReached('User requested at most the original first ten: ' + str(case['clip_id']))
        return original(case, *args, **kwargs)
    return command


def process_matches(pid, start_ticks):
    try:
        rest = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return rest[0] != 'Z' and rest[19] == str(start_ticks)
    except FileNotFoundError:
        return False


def wait_current(plan, out):
    current = plan['current_child']
    deadline = time.monotonic() + 8 * 3600
    while process_matches(current['pid'], current['start_ticks']):
        if time.monotonic() > deadline:
            raise RuntimeError('Original current child did not close; no continuation launched')
        time.sleep(2)
    if not Path(current['run_json']).is_file():
        raise RuntimeError('Original child exited without its report; no continuation launched')
    run = read(current['run_json'])
    if run.get('clip_id') != current['clip_id']:
        raise ValueError('Current-child source mismatch')
    write(out / 'current_child_closed.json', {
        'clip_id': current['clip_id'], 'run_json': current['run_json'],
        'run_sha256': sha(Path(current['run_json']).read_bytes()),
        'status': run.get('status'), 'valid_executions': run.get('valid_executions'),
        'original_child_reused': True, 'new_model_calls_by_wait': 0,
    })


def run_epic(plan, out):
    cases = read(plan['cases_path'])['cases']
    allowed_rows = bounded_rows(cases, 'epic', anchor_present=False)
    allowed = {r['clip_id'] for r in allowed_rows}
    producer = Path(plan['producer'])
    os.chdir(producer)
    sys.path[:0] = [str(producer), str(producer / 'scripts')]
    module = source_module(plan['batch_source'], plan['batch_source_sha256'], '_epic_capped_original_batch')
    module.case_command = guard_command(module.case_command, allowed)
    wait_current(plan, out)
    try:
        rc = module.main(plan['resume_arguments'])
    except UserLimitReached as exc:
        state_path = Path(plan['output_root']) / 'batch.json'
        state = read(state_path)
        rows = state['runs']
        if [r['clip_id'] for r in rows] != [r['clip_id'] for r in allowed_rows]:
            raise ValueError('Capped terminal batch does not match the exact prefix')
        if any(r.get('archive_error') for r in rows):
            raise ValueError('Capped batch has unresolved archive errors')
        state.pop('current', None)
        state['status'] = 'USER_LIMIT_REACHED'
        state['user_limit'] = {
            'selected_prefix_including_prior_smoke': LIMITS['epic'],
            'original_case_selection_unchanged': True,
            'reason': str(exc), 'scheduler_plan': str(out / 'plan.json'),
            'unattempted_cases_not_failures': True,
        }
        module.update_totals(state)
        module.write_json(state_path, state)
        return {'status': 'USER_LIMIT_REACHED', 'batch': str(state_path),
                'completed_continuation_cases': len(rows), 'prior_smoke_cases': 1}
    return {'status': 'ORIGINAL_BATCH_STOPPED_BEFORE_CAP', 'returncode': rc,
            'batch': str(Path(plan['output_root']) / 'batch.json')}


def run_actionsense(plan, out):
    # Fresh process, original source modules and methods; only the case loop is capped.
    scripts = Path(plan['source_root']) / 'scripts'
    sys.path.insert(0, str(scripts))
    for name, expected in plan['source_modules'].items():
        source_module(scripts / (name + '.py'), expected, name)
    pilot = sys.modules['actionsense_persona20']
    runtime = sys.modules['actionsense_persona20_runtime']
    pacing = sys.modules['actionsense_persona20_pacing_v2']
    archive = sys.modules['actionsense_persona20_archive']
    observer = sys.modules['actionsense_persona20_pacing_v21_watch']
    runtime.install_compatible_command()
    cohort = Path(plan['cohort'])
    selected = bounded_rows(read(cohort / 'selection.json')['cases'], 'actionsense')
    smoke = pilot.read(cohort / 'clip101/persona_result_v2.json')
    pilot.require(smoke['status'] == 'SCORED' and smoke['actual_request_context_exact'], 'Original smoke incomplete')
    # The old CPU observer exits normally when its original scheduler disappears.
    # Wait for its final closure before writing any new once-per-episode v2.1 score.
    old_watch = plan['old_cpu_watcher']
    deadline = time.monotonic() + 600
    while process_matches(old_watch['pid'], old_watch['start_ticks']):
        if time.monotonic() > deadline:
            raise RuntimeError('Old score observer has not closed; no competing scorer launched')
        time.sleep(2)
    protocol_path = Path(plan['pacing_v21_protocol'])
    protocol = observer.correction.verify_declaration(protocol_path)
    entries = {r['clip_id']: r for r in protocol['cases']}
    score_rows, cache = [], {}
    for row in selected:
        path = Path(row['plan']); folder = path.parent; original = pilot.read(path)
        if original['clip_id'] != row['clip_id']:
            raise ValueError('Source mismatch in frozen plan')
        pilot.verify(original)
        if not (folder / 'persona_result.json').exists():
            pilot.require((folder / 'preflight.json').exists(), 'Missing original CPU preflight')
            if not (folder / 'launch.json').exists():
                pilot.execute(path)
            actual = Path(original['actual_run'])
            batch_path = actual.parent / 'batch.json'
            deadline = time.monotonic() + 8 * 3600
            while True:
                state = pilot.read(batch_path) if batch_path.exists() else {}
                if state.get('completed_cases', 0) and state.get('status') == 'COMPLETED':
                    break
                if time.monotonic() > deadline:
                    raise RuntimeError('Original attempt incomplete; no retry or later case launched')
                time.sleep(5)
            native = pilot.read(actual / 'run.json')
            pilot.require(native.get('status') == 'COMPLETED' and native.get('valid_executions') == 1,
                          'Original episode invalid; no replacement or later case launched')
            pilot.score(path)
        if not (folder / 'persona_result_v2.json').exists():
            pacing.score(path)
        result = pilot.read(folder / 'persona_result_v2.json')
        pilot.require(result['status'] == 'SCORED', 'Persona unmeasurable; no later case launched')
        retained = pilot.ROOT / f'results/v2d_persona20/actionsense/clip{original["clip_id"]}_attempt01'
        if not retained.exists():
            archive.bundle(path, retained)
        else:
            archive.verify(retained)
        score_rows.append(observer.inspect_case(entries[original['clip_id']], protocol_path, True, cache))
        summary = observer.summarize(score_rows, True)
        summary.update(user_capped_selection=LIMITS['actionsense'], original_protocol_cases=len(entries),
                       original_frozen_protocol_unchanged=True, scheduler_plan=str(out / 'plan.json'))
        write(out / 'pacing_v21_summary.json', summary)
        write(protocol_path.parent / 'sample_results.json', summary)
        write(out / 'progress.json', {'status': 'RUNNING', 'last_completed': original['clip_id'],
                                     'selected': LIMITS['actionsense'], 'results_unchanged': True})
    for number in LIMITS['actionsense']:
        observer.verify_result(protocol_path.parent / f'clip{number}_recompute01/result.json',
                               entries[number], protocol_path, full=True)
    summary['source_batch_active'] = False
    write(out / 'pacing_v21_summary.json', summary)
    write(protocol_path.parent / 'sample_results.json', summary)
    return {'status': 'USER_LIMIT_REACHED', 'selected': LIMITS['actionsense'],
            'valid_failures_retained': True, 'original_frozen_selection_unchanged': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    raw = args.plan.read_bytes(); plan = json.loads(raw)
    if sha(Path(__file__).read_bytes()) != plan['scheduler_sha256']:
        raise ValueError('Capped scheduler differs from frozen plan')
    for path, expected in plan['input_sha256'].items():
        if sha(Path(path).read_bytes()) != expected:
            raise ValueError('Capped scheduling input changed: ' + path)
    if process_matches(plan['old_scheduler']['pid'], plan['old_scheduler']['start_ticks']):
        raise RuntimeError('Old scheduler still alive; refuse duplicate dispatch')
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'plan.json').write_bytes(raw)
    write(args.out / 'status.json', {'status': 'RUNNING', 'pid': os.getpid(),
                                  'plan_sha256': sha(raw), 'family': plan['family']})
    try:
        result = (run_epic if plan['family'] == 'epic' else run_actionsense)(plan, args.out)
    except BaseException as exc:
        write(args.out / 'status.json', {'status': 'ERROR', 'type': type(exc).__name__, 'reason': str(exc),
                                       'no_automatic_retry': True, 'plan_sha256': sha(raw)})
        raise
    write(args.out / 'status.json', dict(result, plan_sha256=sha(raw)))


if __name__ == '__main__':
    main()
