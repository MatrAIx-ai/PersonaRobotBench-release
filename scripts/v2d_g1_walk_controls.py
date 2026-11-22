"""Run the scripted G1 walking controls and bind their verdicts to source hashes.

Each control is one Isaac process under the shared runtime GPU lock, released
between controls. A process that never reaches PHYSICAL_CONTROL_READY after
acquiring the lock has simulated nothing, so it is stopped and retried; every
such startup failure is recorded. Evidence: controls/<name>/, summary:
controls/walking_controls.json (same shape b09_walking_run.py asserts on).
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

from astra_process import terminate_group
from components_runtime import resolve_runtime

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'outputs/v2d_tasks/_g1_walk_dev'
STARTUP_S = 120.
RUN_S = 240.
RETRIES = 3
# name, driver mode, expected verdict, checks that must be among the failures
CONTROLS = [('forward_walk', 'forward', 'PASS', []),
            ('forward_walk_repeat', 'forward', 'PASS', []),
            ('forward_slow', 'forward_slow', 'PASS', []),
            ('idle_stand', 'stand', 'FAIL', ['forward_locomotion']),
            ('no_action', 'noaction', 'FAIL', ['forward_locomotion']),
            ('wrong_backward', 'backward', 'FAIL', ['forward_locomotion']),
            ('wrong_sideways', 'sideways', 'FAIL', ['forward_locomotion', 'bounded_lateral_drift']),
            ('wrong_spin', 'spin', 'FAIL', ['forward_locomotion'])]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_once(runtime, env, command, log_path):
    """Returns None once the driver exits, or a reason when it was stopped."""
    with runtime.lock(), log_path.open('w') as log:
        child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        begin = time.monotonic()
        try:
            while child.poll() is None:
                elapsed = time.monotonic()-begin
                if elapsed > STARTUP_S and 'PHYSICAL_CONTROL_READY' not in log_path.read_text(errors='replace'):
                    return f'no PHYSICAL_CONTROL_READY after {elapsed:.0f} s'
                if elapsed > RUN_S:
                    return f'run exceeded {RUN_S:.0f} s'
                time.sleep(1)
            return None if child.returncode == 0 else f'driver exit {child.returncode}'
        finally:
            if child.poll() is None:
                terminate_group(child)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=BASE/'controls')
    p.add_argument('--assets', type=Path, default=BASE/'assets')
    p.add_argument('--only', nargs='*')
    a = p.parse_args()
    runtime = resolve_runtime(ROOT)
    env = runtime.environment(ROOT/'scripts')
    logs = a.out/'_logs'
    logs.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, mode, expected, must_fail in CONTROLS:
        if a.only and name not in a.only:
            continue
        folder = a.out/name
        command = runtime.command(['scripts/v2d_g1_walk_control.py', '--out', str(folder), '--mode', mode, '--assets', str(a.assets)])
        failures = []
        for attempt in range(1, RETRIES+1):
            if folder.exists():
                shutil.rmtree(folder)
            problem = run_once(runtime, env, command, logs/f'{name}.attempt{attempt}.log')
            if problem is None:
                break
            failures.append(dict(attempt=attempt, reason=problem))
            print(name, 'attempt', attempt, problem, flush=True)
        else:
            raise RuntimeError(f'{name}: no completed run in {RETRIES} attempts: {failures}')
        with (folder/'score.log').open('w') as log:
            subprocess.run(runtime.command(['scripts/v2d_g1_walk_score.py', '--run', str(folder)]), cwd=ROOT, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        result = json.loads((folder/'walking_results.json').read_text())
        report = json.loads((folder/'verification.json').read_text())
        failed = sorted(k for k, v in result['checks'].items() if not v)
        row = dict(name=name, path=str(folder.resolve()), mode=mode, expected=expected, outcome=result['outcome'],
                   measurement_status=report['status'], failed_checks=failed, metrics=result['metrics'],
                   trace_sha256=result['trace_sha256'], startup_failures=failures,
                   matches_expectation=(report['status'] == 'MEASURED_CONTROL_COMPLETED' and result['outcome'] == expected
                                        and set(must_fail) <= set(failed)))
        rows.append(row)
        print(json.dumps({k: row[k] for k in ('name', 'outcome', 'expected', 'failed_checks', 'matches_expectation')}), flush=True)
    summary = dict(status='PASS_CONTROLS' if rows and all(r['matches_expectation'] for r in rows) else 'FAIL_CONTROLS',
                   controls=rows, driver_sha256=sha(ROOT/'scripts/v2d_g1_walk_control.py'),
                   checker_sha256=sha(ROOT/'scripts/v2d_g1_walk_score.py'), runner_sha256=sha(__file__),
                   runtime=runtime.record())
    name = 'walking_controls.json' if not a.only else 'walking_controls_subset.json'
    (a.out/name).write_text(json.dumps(summary, indent=2)+'\n')
    print(summary['status'], flush=True)
    return 0 if summary['status'] == 'PASS_CONTROLS' else 1


if __name__ == '__main__':
    sys.exit(main())
