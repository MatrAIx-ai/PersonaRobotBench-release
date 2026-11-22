#!/usr/bin/env python3
"""CPU-only, once-per-episode v2.1 scoring observer; never starts native/model jobs."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

import actionsense_persona20_pacing_v21 as correction

pilot = correction.pilot


def process_identity(pid):
    """Bind PID to start ticks, command and boot; a recycled PID is not active."""
    proc = Path('/proc')/str(pid)
    try:
        stat = (proc/'stat').read_text().split(') ', 1)[1].split()
        if stat[0] == 'Z':
            return None
        command = [x.decode() for x in (proc/'cmdline').read_bytes().split(b'\0') if x]
        return dict(pid=pid, start_ticks=int(stat[19]), command=command,
                    boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())
    except (FileNotFoundError, ProcessLookupError):
        return None


def source_is_active(identity):
    return identity is not None and process_identity(identity['pid']) == identity


def atomic_json(path, value):
    path = Path(path); temporary = path.with_name(path.name+'.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')
    temporary.replace(path)


def verify_result(result_path, entry, protocol_path, full=True):
    result = pilot.read(result_path)
    pilot.require(result['schema'] == 'actionsense.persona20.policy_pause_result/2.1' and
                  result['clip_id'] == entry['clip_id'], 'Foreign correction result')
    pilot.require(result['protocol'] == pilot.artifact(protocol_path) and
                  result['source_criterion'] == entry['criterion'], 'Correction/source binding differs')
    pilot.require(pilot.artifact(entry['plan']['path']) == entry['plan'], 'Frozen plan changed')
    plan = pilot.read(entry['plan']['path'])
    expected_run = Path(plan['actual_run'])/'run.json'
    pilot.require(result['source_run'] == pilot.artifact(expected_run), 'Foreign or changed original episode')
    native = pilot.read(expected_run)
    pilot.require(native['status'] == 'COMPLETED' and native['valid_executions'] == 1 and
                  result['task_success'] == native['task_success'] and
                  result['physical_quality'] == native.get('physical_quality'), 'Native outcomes differ')
    pilot.require(result['v1_result'] == pilot.artifact(Path(entry['plan']['path']).parent/'persona_result.json'),
                  'Foreign original v1 score')
    pilot.require(result['status'] in ('SCORED', 'PERSONA_UNMEASURABLE') and
                  result['valid_executions'] == 1, 'Invalid corrected score status')
    measured = result['persona_constraints_pass'] is not None
    pilot.require(result['measured_persona_executions'] == int(measured) and
                  (result['status'] == 'SCORED') == measured, 'Unknown persona denominator mismatch')
    expected_joint = bool(result['task_success'] and result['persona_constraints_pass']) if measured else None
    pilot.require(result['joint_task_persona_success'] == expected_joint, 'Incorrect joint outcome')
    for artifact in result['evidence'] if full else [result['source_run'], result['v1_result']]:
        pilot.require(pilot.sha(artifact['path']) == artifact['sha256'], 'Bound scoring evidence changed: '+artifact['path'])
    return result


def empty_row(entry, status, reason=None):
    return dict(clip_id=entry['clip_id'], dataset='actionsense', execution_status=status,
                score_status=status, task_success=None, persona_constraints_pass=None,
                joint_task_persona_success=None, physical_quality=None, valid_executions=None,
                measured_persona_executions=0, model_calls=None, result_path=None, reason=reason)


def inspect_case(entry, protocol_path, active, cache):
    """Missing v1 waits; only JSON write races are transient while its writer lives."""
    plan_path = Path(entry['plan']['path'])
    result_path = Path(protocol_path).parent/f"clip{entry['clip_id']}_recompute01/result.json"
    original_path = plan_path.parent/'persona_result.json'
    if result_path.exists():
        digest = pilot.sha(result_path)
        if str(result_path) in cache:
            pilot.require(cache[str(result_path)] == digest, 'Existing v2.1 result changed')
        result = verify_result(result_path, entry, protocol_path, full=str(result_path) not in cache)
        cache[str(result_path)] = digest
    elif not original_path.exists():
        return empty_row(entry, 'WAITING_FOR_V1' if active else 'MISSING_AFTER_SOURCE_STOP',
                         'No completed valid v1 score is available; no native outcome is inferred.')
    else:
        try:
            original = pilot.read(original_path)
            pilot.require(original['status'] in ('SCORED', 'PERSONA_UNMEASURABLE'),
                          'Unexpected v1 score status')
            result = correction.score(plan_path, protocol_path, result_path.parent)
        except json.JSONDecodeError as exc:
            if active:
                key = f'incomplete-json:{entry["clip_id"]}'
                fingerprint = (exc.msg, exc.pos, hashlib.sha256(exc.doc.encode()).hexdigest())
                previous = cache.get(key)
                pilot.require(previous is None or previous['fingerprint'] != fingerprint,
                              'Stable malformed JSON is not a transient write')
                attempts = 1 if previous is None else previous['attempts']+1
                pilot.require(attempts <= 3, 'Incomplete JSON exceeded bounded write-race retries')
                cache[key] = dict(fingerprint=fingerprint, attempts=attempts)
                return empty_row(entry, 'TRANSIENT_INCOMPLETE_JSON',
                                 'Source batch is the same live process; incomplete JSON will be reread, without model/action retry.')
            raise
        cache.pop(f'incomplete-json:{entry["clip_id"]}', None)
        verify_result(result_path, entry, protocol_path)
        cache[str(result_path)] = pilot.sha(result_path)
    return dict(clip_id=result['clip_id'], dataset='actionsense', user_id=result['user_id'],
                execution_status='COMPLETED', score_status=result['status'],
                **{name: result[name] for name in ('task_success', 'persona_constraints_pass',
                   'joint_task_persona_success', 'physical_quality', 'valid_executions',
                   'measured_persona_executions', 'model_calls')},
                result_path=str(result_path), result_sha256=pilot.sha(result_path),
                source_run=result['source_run'], reason=result.get('reason'))


def summarize(rows, active):
    measured = [r for r in rows if r['measured_persona_executions'] == 1]
    return dict(schema='actionsense.persona20.pacing_v21_status/1', updated_at=datetime.now(timezone.utc).isoformat(),
        primary_external_score_version='2.1', source_batch_active=active, rows=rows,
        selected=len(rows), scored=len(measured),
        unmeasurable=sum(r['score_status'] == 'PERSONA_UNMEASURABLE' for r in rows),
        missing=sum(r['score_status'] in ('WAITING_FOR_V1', 'MISSING_AFTER_SOURCE_STOP', 'TRANSIENT_INCOMPLETE_JSON') for r in rows),
        scoring_errors=sum(r['score_status'] == 'SCORING_ERROR' for r in rows),
        task_pass=sum(r['task_success'] is True for r in rows),
        physical_pass=sum(r['physical_quality'] is True for r in rows),
        persona_pass=sum(r['persona_constraints_pass'] is True for r in measured),
        persona_denominator=len(measured),
        persona_rate=sum(r['persona_constraints_pass'] is True for r in measured)/len(measured) if measured else None,
        joint_task_persona_pass=sum(r['joint_task_persona_success'] is True for r in measured),
        model_calls_recorded=sum(r['model_calls'] or 0 for r in rows),
        original_v1_v2_retained=True, current_native_batch_changed=False,
        new_model_calls=0, new_simulations=0)


def run(protocol_path, source_launch, out, watch=False):
    protocol_path, source_launch, out = [Path(p).resolve() for p in (protocol_path, source_launch, out)]
    pilot.require(not out.exists(), 'Fresh watcher output required')
    protocol = correction.verify_declaration(protocol_path)
    launch = pilot.read(source_launch)
    identity = process_identity(launch['pid'])
    if identity is not None:
        pilot.require(identity['command'] == launch['command'], 'Source PID command differs from launch receipt')
    command = launch['command']
    cohort = str(Path(protocol['original_selection']['path']).parent)
    pilot.require(any(Path(arg).name == 'actionsense_persona20_batch.py' for arg in command) and
                  '--cohort' in command and command[command.index('--cohort')+1] == cohort,
                  'Source launch is not the original cohort batch')
    out.mkdir(parents=True, exist_ok=False)
    # A single observer owns only its own derived output; never a native lock.
    with (protocol_path.parent/'watcher.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pilot.write(out/'launch.json', dict(schema='actionsense.persona20.pacing_v21_watcher/1',
            watcher_pid=os.getpid(), watcher_script=pilot.artifact(__file__),
            source_launch=pilot.artifact(source_launch), source_process=identity,
            protocol=pilot.artifact(protocol_path), watch=watch,
            existing_results=[pilot.artifact(p) for p in sorted(protocol_path.parent.glob('clip*_recompute01/result.json'))],
            new_model_calls=0, new_simulations=0))
        cache, errors = {}, {}
        while True:
            correction.verify_declaration(protocol_path)
            active = source_is_active(identity)
            rows = []
            for entry in protocol['cases']:
                clip = entry['clip_id']
                if clip in errors:
                    rows.append(empty_row(entry, 'SCORING_ERROR', errors[clip])); continue
                try:
                    rows.append(inspect_case(entry, protocol_path, active, cache))
                except (ValueError, KeyError, FileNotFoundError, TypeError) as exc:
                    # Persistent per-case failure, never an automatic retry or
                    # a substitute FAIL score. Other measurable cases continue.
                    errors[clip] = f'{type(exc).__name__}: {exc}'
                    pilot.write(out/f'clip{clip}_error.json', dict(clip_id=clip, error=errors[clip],
                        plan=entry['plan'], new_model_calls=0, new_simulations=0))
                    rows.append(empty_row(entry, 'SCORING_ERROR', errors[clip]))
            summary = summarize(rows, active)
            summary.update(protocol=pilot.artifact(protocol_path), watcher_launch=pilot.artifact(out/'launch.json'))
            atomic_json(out/'summary.json', summary)
            atomic_json(protocol_path.parent/'sample_results.json', summary)
            if not watch or not active or summary['missing'] == 0:
                # Repeat the entire retained-input closure at the final boundary.
                for entry in protocol['cases']:
                    path = protocol_path.parent/f"clip{entry['clip_id']}_recompute01/result.json"
                    if path.exists() and entry['clip_id'] not in errors:
                        verify_result(path, entry, protocol_path, full=True)
                pilot.write(out/'terminal.json', dict(status='COMPLETED' if not summary['missing'] and not errors else 'INCOMPLETE_OR_ERROR',
                    summary=pilot.artifact(out/'summary.json'), final_evidence_rehashed=True,
                    no_original_files_changed=True, new_model_calls=0, new_simulations=0))
                return summary
            time.sleep(20)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('protocol', 'source-launch', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    result = run(args.protocol, args.source_launch, args.out, args.watch)
    print(json.dumps({k: v for k, v in result.items() if k != 'rows'}, indent=2))
    raise SystemExit(1 if result['scoring_errors'] else 0)
