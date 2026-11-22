"""Reconcile new measured episodes without rewriting prior V2D results.

Execution evidence is distinct from task success, physical acceptance and
source-persona validity. CPU preparation and authored controls never enter
model-execution denominators. Multiple attempts keep separate rows.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def collect(root):
    trials, batches = [], []
    for path in sorted(Path(root).glob('*/batch.json')):
        ledger = read(path)
        if ledger.get('prepare_only'):
            continue
        batches.append(dict(path=str(path), status=ledger['status'],
            planned=ledger.get('planned_cases'), completed=ledger.get('completed_cases')))
        for row in ledger.get('runs', []):
            report = Path(row['report']) if row.get('report') else None
            if report is None or not report.is_file():
                trials.append(dict(batch=path.parent.name, clip_id=row['clip_id'],
                    status=row.get('status', 'ERROR'), valid=False, task=None, persona=None,
                    physical=None, calls=None, error=row.get('failure_reason'), report=str(report),
                    archive=None, metric_scope=None, source_persona_scope=None))
                trials[-1]['report_written_at_utc'] = None
                continue
            raw = report.read_bytes()
            if hashlib.sha256(raw).hexdigest() != row.get('report_sha256'):
                raise ValueError('Completed ledger/report hash mismatch: '+str(report))
            value = json.loads(raw)
            valid = value.get('valid_executions') == 1
            if valid and (value.get('execution_status') != 'EXECUTED'
                          or type(value.get('task_success')) is not bool):
                raise ValueError('Invalid execution denominator: '+str(report))
            metrics = value.get('metrics') or {}
            missing_terminal = False
            verification = (value.get('evidence') or {}).get('verification')
            if valid and verification and Path(verification).is_file():
                native = read(verification)
                missing_terminal = ('Astra decision budget exhausted' in str(native.get('error', ''))
                    and 'scoring' not in native and 'task_checker' not in native)
            trials.append(dict(batch=path.parent.name, clip_id=row['clip_id'],
                status='NEEDS_TERMINAL_RECHECK' if missing_terminal else value['status'],
                valid=valid and not missing_terminal, task=None if missing_terminal else value.get('task_success'),
                persona=value.get('persona_success'), physical=value.get('physical_quality'),
                calls=metrics.get('model_calls'), error=value.get('failure_reason'),
                report=str(report), archive=(row.get('archive') or {}).get('archive_dir'),
                metric_scope=value.get('metric_scope'),
                source_persona_scope=metrics.get('source_persona_scope')))
            trials[-1]['report_written_at_utc'] = datetime.fromtimestamp(
                report.stat().st_mtime, timezone.utc).isoformat()
    for trial in trials:
        trial.update(terminal_recheck=None, terminal_recheck_sha256=None)
    return trials, batches


def apply_terminal_rechecks(trials, paths):
    """Supplement the same measured episode, never create another trial."""
    for path in paths:
        path = Path(path).resolve()
        proof = read(path)
        if proof.get('schema') == 'v2d_native_drawer_terminal_recheck.v1':
            apply_drawer_identity_recheck(trials, path, proof)
            continue
        if (proof.get('schema') != 'v2d_sign_terminal_recheck.v1'
                or proof.get('new_model_calls') != 0 or proof.get('new_simulations') != 0
                or not proof.get('exact_recomputation_checks')
                or not all(v is True for v in proof['exact_recomputation_checks'].values())):
            raise ValueError('Incomplete terminal recheck: '+str(path))
        run = Path(proof['original_run']).resolve()
        matches = [t for t in trials if Path(t['report']).resolve() == run/'run.json']
        if len(matches) != 1 or matches[0]['terminal_recheck']:
            raise ValueError('Terminal recheck must bind one previously unannotated episode')
        trial = matches[0]
        original = read(run/'run.json')
        if (original.get('valid_executions') != 1 or original.get('execution_status') != 'EXECUTED'
                or trial['clip_id'] != proof['clip_id'] or trial['calls'] != proof['model_calls']
                or proof['source_persona'] != 'N/A' or trial['persona'] is not None):
            raise ValueError('Terminal recheck episode/denominator mismatch')
        native = Path(proof['original_native_directory']).resolve()
        if not native.is_relative_to(run):
            raise ValueError('Native evidence is outside the original episode')
        hashes = proof['original_artifact_sha256']
        required = {'protocol.json', 'execution.json', 'episode/verification.json',
                    'episode/scene.json', 'episode/trace.json', 'episode/measurements.json',
                    'episode/autonomous_events.json'}
        if not required <= set(hashes):
            raise ValueError('Terminal recheck lacks original evidence bindings')
        if not proof.get('frozen_checker_producer_sha256'):
            raise ValueError('Terminal recheck lacks frozen checker bindings')
        hashes = dict(hashes, **{'job/scripts/'+name: digest
            for name, digest in proof['frozen_checker_producer_sha256'].items()})
        for relative, expected in hashes.items():
            source = (native/relative).resolve()
            if not source.is_relative_to(native) or hashlib.sha256(source.read_bytes()).hexdigest() != expected:
                raise ValueError('Terminal recheck input changed: '+relative)
        verification = read(native/'episode/verification.json')
        if (verification.get('error') != proof['original_error']
                or 'Astra decision budget exhausted' not in proof['original_error']
                or verification['contract_sha256'] != proof['frozen_contract_sha256']
                or verification['source_condition'] != proof['source_condition']):
            raise ValueError('Terminal recheck source/criterion/termination mismatch')
        contract = Path(verification['parameters']['contract']).resolve()
        if not contract.is_relative_to(native) or hashlib.sha256(contract.read_bytes()).hexdigest() != proof['frozen_contract_sha256']:
            raise ValueError('Terminal recheck contract changed')
        task, physical = proof['task_checker'], proof['physical_quality']
        if (task['outcome'] not in ('PASS', 'FAIL') or type(physical['passed']) is not bool
                or not task.get('checks') or not physical.get('checks')
                or (task['outcome'] == 'PASS') != all(v is True for v in task['checks'].values())
                or physical['passed'] != all(v is True for v in physical['checks'].values())):
            raise ValueError('Terminal recheck needs measured task and physical outcomes')
        trial.update(status='COMPLETED_WITH_TERMINAL_RECHECK', valid=True,
            task=task['outcome'] == 'PASS', physical=physical['passed'],
            terminal_recheck=str(path), terminal_recheck_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def apply_drawer_identity_recheck(trials, path, proof):
    """Recover an identity-auditor registration error, not a simulation failure.

    This annotation changes only this derived table. Original ERROR reports,
    generated actions and trial counts are retained byte-for-byte.
    """
    error = 'ValueError: Task-only component scope requires a registered clip'
    if (proof.get('status') != 'VERIFIED_SAME_EPISODE_IDENTITY_RECHECK'
            or proof.get('new_model_calls') != 0 or proof.get('new_simulations') != 0
            or proof.get('original_records_rewritten') is not False
            or proof.get('outcomes_transferred') is not False
            or not proof.get('exact_recomputation_checks')
            or not all(v is True for v in proof['exact_recomputation_checks'].values())):
        raise ValueError('Incomplete exact-source drawer recheck')
    run = Path(proof['original_run']).resolve()
    matches = [t for t in trials if Path(t['report']).resolve() == run/'run.json']
    if len(matches) != 1 or matches[0]['terminal_recheck']:
        raise ValueError('Drawer recheck must bind one unannotated original trial')
    trial = matches[0]
    original = read(run/'run.json')
    if (original.get('status') != 'ERROR' or original.get('valid_executions') != 0
            or original.get('failure_reason') != error or proof.get('original_error') != error
            or proof.get('original_status') != 'ERROR' or proof.get('original_valid_executions') != 0
            or original.get('clip_id') != proof['clip_id'] or trial['clip_id'] != proof['clip_id']
            or trial['valid'] or trial['persona'] is not None or proof.get('source_persona') != 'N/A'):
        raise ValueError('Drawer sidecar cannot repair a different failure or source')
    hashes = proof['original_artifact_sha256']
    required = {'run.json', 'metrics.json', 'protocol.json', 'execution.json',
        'job/prepared.json', 'job/profile_policy_input.json', 'job/source_sample.json',
        'job/native_articulated_qualification.json', 'job/native_articulated_source_equivalence.json',
        'job/native_articulated_source_cpu.json', 'job/task_config.json',
        'job/evidence/verification.json', 'job/evidence/scene.json', 'job/evidence/trace.json',
        'job/evidence/measurements.json', 'job/evidence/checker_input.json',
        'job/evidence/checker_config.json', 'job/evidence/execution_events.json',
        'job/evidence/native_paths.json', 'job/evidence/native_steps.jsonl.gz'}
    if not required <= set(hashes) or not proof.get('frozen_checker_producer_sha256'):
        raise ValueError('Drawer recheck omits native/source/checker evidence')
    if hashes['run.json'] != proof['original_run_sha256']:
        raise ValueError('Original drawer run digest differs')
    combined = dict(hashes)
    for name, digest in proof['frozen_checker_producer_sha256'].items():
        key = 'job/'+name
        if key in combined and combined[key] != digest:
            raise ValueError('Conflicting frozen drawer checker digest')
        combined[key] = digest
    for name, digest in combined.items():
        source = (run/name).resolve()
        if not source.is_relative_to(run) or hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError('Original drawer evidence changed: '+name)
    execution = read(run/'execution.json')
    if (execution.get('driver_exit') != 0 or execution.get('broker_exit') != 0
            or execution.get('failures') != [] or execution.get('cleanup_errors') != []
            or execution.get('frozen_source_hashes_intact') is not True
            or execution.get('report_status') != 'EXECUTED'
            or execution.get('recorded_error') is not None or execution.get('terminal_scoring_error') is not None
            or execution.get('report_sha256') != hashes['job/evidence/verification.json']):
        raise ValueError('Drawer native/broker execution did not finish cleanly')
    verification = read(run/'job/evidence/verification.json')
    source = read(run/'job/source_sample.json')
    prepared = read(run/'job/prepared.json')
    if (source != proof['source_sample'] or verification.get('source_sample') != source
            or prepared.get('source_sample') != source or source.get('number') != proof['clip_id']
            or verification.get('clip_id') != proof['clip_id'] or verification.get('status') != 'EXECUTED'
            or verification.get('mechanics_template_clip_id') != proof['mechanics_template_clip_id']
            or proof['mechanics_template_clip_id'] != 505):
        raise ValueError('Drawer recheck source/template binding differs')
    for key, name in [('qualification_sha256','native_articulated_qualification.json'),
            ('source_equivalence_sha256','native_articulated_source_equivalence.json'),
            ('source_cpu_sha256','native_articulated_source_cpu.json')]:
        if proof[key] != hashes['job/'+name]:raise ValueError('Drawer qualification binding differs')
    audits = {}
    for name in ('corrected_inference_audit', 'independent_mechanism_audit'):
        record = proof[name]; raw = Path(record['path']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != record['sha256']:
            raise ValueError('Drawer independent audit changed')
        audits[name] = json.loads(raw)
    inference = audits['corrected_inference_audit']; mechanism = audits['independent_mechanism_audit']
    if (inference.get('status') != 'PASS_INFERENCE_AND_ACTION_PROVENANCE'
            or inference.get('qualified_native_drawer_source_equivalence_verified') is not True
            or inference.get('trial_clip_and_source_identity_verified') is not True
            or inference.get('model_calls') != proof['model_calls'] or proof['model_calls'] <= 0):
        raise ValueError('Drawer model/source provenance did not pass')
    task, physical = proof['task_checker'], proof['physical_quality']
    native_task = verification['task_checker']
    if (task['outcome'] not in ('PASS','FAIL') or task['outcome'] != native_task['outcome']
            or task['checks'] != {c['name']:c['passed'] for c in native_task['checks']}
            or (task['outcome']=='PASS') != all(v is True for v in task['checks'].values())
            or type(physical['passed']) is not bool or not physical['checks']
            or physical['checks'] != mechanism['checks']
            or physical['passed'] != all(v is True for v in mechanism['checks'].values())):
        raise ValueError('Drawer terminal task/physical checks do not agree')
    accepted = proof['accepted_result']
    if accepted != dict(status='COMPLETED_WITH_IDENTITY_RECHECK', execution_status='EXECUTED',
            valid_executions=1, task_success=task['outcome']=='PASS',
            physical_quality=physical['passed'], persona_success=None):
        raise ValueError('Drawer accepted result differs from the same measured episode')
    trial.update(status=accepted['status'], valid=True, task=accepted['task_success'],
        physical=accepted['physical_quality'], calls=proof['model_calls'],
        terminal_recheck=str(path), terminal_recheck_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def summarize(base, trials, batches):
    by_id = {int(row['clip_id']): row for row in base}
    if set(by_id) != set(range(1, 701)) or len(base) != 700:
        raise ValueError('Base inventory must contain 700 unique IDs')
    original_issues = {n for n, r in by_id.items() if r['original_run_status'] in ('BLOCKED', 'ERROR')}
    previous = {n for n in original_issues if by_id[n]['repair_status'] == 'COMPLETED'
                or by_id[n]['previous_repair_status'] == 'COMPLETED'}
    fresh = {int(t['clip_id']) for t in trials if t['valid']}
    valid = [t for t in trials if t['valid']]
    measured_persona = [t for t in valid if type(t['persona']) is bool]
    return dict(schema='v2d.repair_continuation/1', snapshot_utc=datetime.now(timezone.utc).isoformat(),
        batches=batches, catalog_count=700, original_selected=674,
        original_valid_executions=sum(r['original_run_status'] == 'COMPLETED' for r in base),
        original_blocked_or_error=len(original_issues), previously_repaired_execution_ids=sorted(previous),
        fresh_valid_ids=sorted(fresh), unique_repaired_execution_ids=sorted(previous | (fresh & original_issues)),
        remaining_without_repaired_execution=len(original_issues-(previous | fresh)),
        fresh_attempts=len(trials), fresh_valid_executions=len(valid),
        fresh_task_pass=sum(t['task'] is True for t in valid),
        fresh_task_fail=sum(t['task'] is False for t in valid),
        fresh_source_persona_scored=len(measured_persona),
        fresh_joint_task_persona_pass=sum(t['task'] is True and t['persona'] is True for t in measured_persona),
        actual_model_calls=sum(t['calls'] or 0 for t in trials),
        terminal_rechecked_episodes=sum(bool(t.get('terminal_recheck')) for t in trials),
        unknown_model_call_counts=sum(t['calls'] is None and t['status'] not in ('BLOCKED', 'NOT_RUN') for t in trials),
        statuses=dict(Counter(t['status'] for t in trials)),
        scope='Execution verified is not full physical/persona acceptance. Gait history metrics retain their weak-proxy limitation. Original cohort and new trials remain separate.')


def sample_status(base, trials):
    """One source row, preserving every attempt separately in trials.csv."""
    rows = []
    for original in sorted(base, key=lambda row: int(row['clip_id'])):
        number = int(original['clip_id'])
        attempts = [trial for trial in trials if int(trial['clip_id']) == number]
        valid = sorted((trial for trial in attempts if trial['valid']),
                       key=lambda trial: trial.get('report_written_at_utc') or '')
        latest = valid[-1] if valid else None
        prior_valid = (original['original_run_status'] == 'COMPLETED'
                       or original.get('repair_status') == 'COMPLETED'
                       or original.get('previous_repair_status') == 'COMPLETED')
        rows.append(dict(clip_id=number, dataset=original['dataset'], action=original['action'],
            original_status=original['original_run_status'],
            original_blocker=original['original_failure_reason'],
            execution_evidence='MEASURED_NEW_EXECUTION' if latest else 'MEASURED_PRIOR_EXECUTION' if prior_valid else 'NO_VERIFIED_EXECUTION',
            new_attempts=len(attempts), new_valid_executions=len(valid),
            latest_new_task_success=latest['task'] if latest else None,
            latest_new_source_persona_success=latest['persona'] if latest else None,
            latest_new_physical_quality=latest['physical'] if latest else None,
            latest_valid_evidence=latest['report'] if latest else '',
            latest_valid_archive=latest['archive'] if latest else '',
            latest_terminal_recheck=latest.get('terminal_recheck') if latest else '',
            new_attempt_errors=' | '.join(dict.fromkeys(t['error'] for t in attempts if t.get('error'))),
            scope='Execution evidence does not certify task success or complete physical/source-persona acceptance'))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=Path('reports/v2d_blocked_repair_20261113/source_repair_status_700.csv'))
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--terminal-recheck', type=Path, action='append', default=[],
                        help='Explicit hash-bound terminal scoring sidecar; adds no model trial')
    args = parser.parse_args()
    with args.base.open() as stream:
        base = list(csv.DictReader(stream))
    trials, batches = collect(args.runs)
    apply_terminal_rechecks(trials, args.terminal_recheck)
    summary = summarize(base, trials, batches)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    (args.out/'trials.json').write_text(json.dumps(trials, indent=2)+'\n')
    if trials:
        with (args.out/'trials.csv').open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(trials[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(trials)
    rows = sample_status(base, trials)
    with (args.out/'sample_status_700.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    repaired = set(summary['unique_repaired_execution_ids'])
    lines = ['# Measured repair status', '', 'Snapshot: ' + summary['snapshot_utc'], '',
        f"Of {summary['original_blocked_or_error']} original BLOCKED/ERROR sources, "
        f"{len(repaired)} have a repaired measured execution; "
        f"{summary['remaining_without_repaired_execution']} have no repaired execution yet.", '',
        'Execution availability is distinct from task success, scoped physical checks and source-persona applicability. '
        'A valid model FAIL is retained; auxiliary controls and CPU preparations are excluded. '
        'Per-source records: [all700 IDs](sample_status_700.csv); per-attempt evidence: [trials](trials.csv).', '',
        '| Dataset | Original BLOCKED/ERROR IDs | Repaired execution IDs | Still unverified | Fresh valid episodes | Task PASS / FAIL | Persona scored / joint PASS | Physical PASS / FAIL / N/A |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for dataset in sorted({row['dataset'] for row in rows}):
        ids = {row['clip_id'] for row in rows if row['dataset'] == dataset}
        issues = {row['clip_id'] for row in rows if row['clip_id'] in ids and row['original_status'] in ('BLOCKED', 'ERROR')}
        fresh = [t for t in trials if t['valid'] and t['clip_id'] in ids]
        n = lambda field, value: sum(t[field] is value for t in fresh)
        persona_scored = sum(type(t['persona']) is bool for t in fresh)
        joint = sum(t['task'] is True and t['persona'] is True for t in fresh)
        lines.append(f"| {dataset} | {len(issues)} | {len(issues & repaired)} | {len(issues-repaired)} | {len(fresh)} | "
                     f"{n('task', True)} / {n('task', False)} | {persona_scored} / {joint} | "
                     f"{n('physical', True)} / {n('physical', False)} / {n('physical', None)} |")
    lines += ['', 'Counts of repaired source IDs include the previous repair round; fresh episode counts cover this continuation only. '
        'A source can have several attempts, so these columns have different denominators. '
        'Gait history scores are weak behavioral proxies. New sign amplitude checks are development criteria; original pending persona rules are retained separately. '
        'Physical PASS refers to each runner’s documented scope, not universal balance/grasp/semantic validation.', '']
    (args.out/'readiness.md').write_text('\n'.join(lines))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
