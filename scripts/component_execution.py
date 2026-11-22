"""Supervise one component trial; process completion is not task success.

Only this trial's process groups are stopped. Receipts survive launch failures,
timeouts, missing reports and changed frozen files. Semantic and physical
outcomes remain in the original checker report and are never inferred here.
"""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def stop(process, grace_seconds=20):
    """Stop this job's whole session, even if its group leader already exited.

    Call only for children launched with start_new_session=True. Waiting for the
    leader alone does not establish that a CLI/SDK descendant has stopped.
    """
    if process is None:
        return
    process.poll()  # Reap a finished leader without treating it as group exit.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + grace_seconds
    try:
        process.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        pass
    while True:
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            break
        time.sleep(min(.05, remaining))
    if process.poll() is None:
        process.wait(timeout=10)


def inspect_outputs(job, manifest, report_path, expected_status):
    """Check execution artifacts, preserving valid semantic FAIL outcomes."""
    job, report_path = Path(job), Path(report_path)
    failures, changed = [], []
    files = manifest.get('source_files', {})
    if not files:
        failures.append('missing_frozen_source_inventory')
    for name, expected in files.items():
        path = job / name
        try:
            same = hashlib.sha256(path.read_bytes()).hexdigest() == expected
        except OSError:
            same = False
        if not same:
            changed.append(name)
    if changed:
        failures.append('frozen_sources_changed_or_missing')
    report, report_hash = {}, None
    try:
        raw = report_path.read_bytes()
        report_hash = hashlib.sha256(raw).hexdigest()
        report = json.loads(raw)
        if not isinstance(report, dict):
            raise ValueError('Report must be an object')
    except (OSError, ValueError, UnicodeError):
        report = {}
        failures.append('missing_or_invalid_terminal_report')
    else:
        if report.get('status') != expected_status:
            failures.append('incomplete_terminal_report')
        if report.get('error'):
            failures.append('recorded_driver_error')
        if report.get('terminal_scoring_error'):
            failures.append('terminal_scoring_error')
    loop = report.get('loop')
    events = loop.get('events') if isinstance(loop, dict) else None
    events = events if isinstance(events, list) else []
    return dict(frozen_source_hashes_intact=bool(files) and not changed,
                changed_or_missing_sources=changed, report_path=str(report_path),
                report_sha256=report_hash, report_status=report.get('status'),
                termination_contract=manifest.get('termination_contract'),
                termination_reason=report.get('termination_reason'),
                recorded_error=report.get('error'),
                terminal_scoring_error=report.get('terminal_scoring_error'),
                model_done_sent=any(isinstance(e, dict) and
                    isinstance(e.get('action'), dict) and e['action'].get('skill') == 'done'
                    for e in events),
                failures=failures)


def run_component(runtime, out, job, manifest, driver, broker, environment,
                  *, report_name, expected_status, timeout=1500):
    """Return 0 for completed transport/artifacts, 2 for execution failure.

    A zero exit still requires the task, persona, physical-quality and model
    provenance audits. No task threshold or checker output is changed.
    """
    out, job = Path(out), Path(job)
    start = time.monotonic()
    driver_process = broker_process = None
    error = None
    failures = []
    cleanup_errors = []

    def cleanup(phase, action):
        nonlocal error
        try:
            action()
        except Exception as exc:
            if 'cleanup_error' not in failures:
                failures.append('cleanup_error')
            cleanup_errors.append(dict(phase=phase, exception_type=type(exc).__name__))
            if error is None:
                error = exc

    with runtime.lock():
        try:
            with (out / 'broker.log').open('x') as blog, (out / 'physics.log').open('x') as plog:
                broker_process = subprocess.Popen(broker, cwd=job, env=environment,
                    stdout=blog, stderr=subprocess.STDOUT, start_new_session=True)
                time.sleep(.5)
                if broker_process.poll() is not None:
                    raise RuntimeError('Broker exited before driver launch')
                driver_process = subprocess.Popen(driver, cwd=job, env=environment,
                    stdout=plog, stderr=subprocess.STDOUT, start_new_session=True)
                driver_process.wait(timeout=timeout)
        except BaseException as exc:
            error = exc
            failures.append('driver_timeout' if isinstance(exc, subprocess.TimeoutExpired)
                            else 'launch_or_execution_exception')
        finally:
            # One failed cleanup step must not skip the other child's cleanup
            # or suppress the execution receipt.
            cleanup('driver_stop', lambda: stop(driver_process))
            cleanup('broker_drain_signal', lambda: (job / 'broker.drain').touch())
            if broker_process is not None:
                def drain_broker():
                    try:
                        broker_process.wait(timeout=90)
                    except subprocess.TimeoutExpired:
                        failures.append('broker_drain_timeout')
                cleanup('broker_drain_wait', drain_broker)
                cleanup('broker_stop', lambda: stop(broker_process))
            driver_exit = driver_process.returncode if driver_process else None
            broker_exit = broker_process.returncode if broker_process else None
            if driver_exit != 0:
                failures.append('driver_nonzero_or_not_started')
            if broker_exit != 0:
                failures.append('broker_nonzero_or_not_started')
            receipt = inspect_outputs(job, manifest, job / 'evidence' / report_name, expected_status)
            receipt['failures'] = failures + receipt['failures']
            receipt.update(schema='component_execution_v1', driver_exit=driver_exit,
                broker_exit=broker_exit, wall_seconds=time.monotonic() - start,
                exception_type=type(error).__name__ if error else None,
                cleanup_errors=cleanup_errors,
                execution_status='EXECUTION_ERROR' if receipt['failures'] else 'FINISHED_REQUIRES_CHECKER_REVIEW',
                task_success_not_implied=True)
            with (out / 'execution.json').open('x', encoding='utf-8') as stream:
                json.dump(receipt, stream, indent=2)
                stream.write('\n')
    if error is not None and not isinstance(error, Exception):
        raise error
    return 2 if receipt['failures'] else 0
