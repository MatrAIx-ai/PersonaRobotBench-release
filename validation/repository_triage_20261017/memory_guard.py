"""Run one long physics check with host-memory limits and live resource receipts."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def rss_tree(pid):
    try:
        proc = Path('/proc') / str(pid)
        status = dict(line.split(':', 1) for line in (proc / 'status').read_text().splitlines() if ':' in line)
        own = int(status.get('VmRSS', '0 kB').split()[0]) * 1024
        children = (proc / 'task' / str(pid) / 'children').read_text().split()
        return own + sum(rss_tree(int(child)) for child in children)
    except (OSError, ValueError):
        return 0


def available_memory():
    return next(int(line.split()[1]) * 1024 for line in Path('/proc/meminfo').read_text().splitlines()
                if line.startswith('MemAvailable:'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--label', required=True)
    parser.add_argument('--cwd', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--wall-seconds', type=int, default=7200)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command or args.wall_seconds <= 0 or Path(args.label).name != args.label:
        parser.error('A command, positive wall limit and plain label are required')
    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / (args.label + '.log')
    receipt = args.out / (args.label + '.resources.json')
    # Unique labels keep failed attempts and their exact receipts reviewable.
    if log_path.exists() or receipt.exists():
        parser.error('Output label already exists; choose a new attempt label')
    environment = os.environ.copy()
    environment.update(MALLOC_ARENA_MAX='2', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                       MKL_NUM_THREADS='1', PYTHONUNBUFFERED='1')
    maximum = int(6.5 * 1024 ** 3)
    reserve = 3 * 1024 ** 3
    started = time.monotonic()
    report = {'status': 'running', 'command': command, 'cwd': str(args.cwd.resolve()),
              'log': str(log_path.resolve()), 'max_rss_bytes': maximum,
              'min_host_available_bytes_limit': reserve, 'wall_time_limit_s': args.wall_seconds,
              'peak_rss_bytes': 0, 'min_host_available_bytes': None, 'stop_reason': None}

    def checkpoint():
        report['wall_time_s'] = round(time.monotonic() - started, 2)
        temporary = receipt.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(report, indent=2) + '\n')
        temporary.replace(receipt)

    def interrupted(signum, _frame):
        # Do not raise during child cleanup. Repeated termination requests must
        # not bypass the owned process group's TERM/KILL and final receipt.
        if report['stop_reason'] is None:
            report['stop_reason'] = 'guard_interrupted'
        report.setdefault('interrupted_signal', signum)

    previous_handlers = {kind: signal.signal(kind, interrupted)
                         for kind in (signal.SIGTERM, signal.SIGINT)}
    try:
        with log_path.open('w') as log:
            process = subprocess.Popen(command, cwd=args.cwd, env=environment, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            report['pid'] = process.pid
            try:
                checkpoint()
                next_checkpoint = time.monotonic() + 5
                while process.poll() is None:
                    if report['stop_reason']:
                        break
                    report['peak_rss_bytes'] = max(report['peak_rss_bytes'], rss_tree(process.pid))
                    available = available_memory()
                    previous = report['min_host_available_bytes']
                    report['min_host_available_bytes'] = available if previous is None else min(previous, available)
                    if report['stop_reason']:
                        break
                    if report['peak_rss_bytes'] > maximum:
                        report['stop_reason'] = 'process_tree_rss_limit'
                    elif available < reserve:
                        report['stop_reason'] = 'host_available_memory_limit'
                    elif time.monotonic() - started > args.wall_seconds:
                        report['stop_reason'] = 'wall_time_limit'
                    if report['stop_reason']:
                        break
                    if time.monotonic() >= next_checkpoint:
                        checkpoint()
                        next_checkpoint = time.monotonic() + 5
                    time.sleep(.1)
            except BaseException:
                report['stop_reason'] = report['stop_reason'] or 'guard_interrupted'
                raise
            finally:
                if process.poll() is None:
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        process.wait()
                report.update(status='finished', returncode=process.wait())
                checkpoint()
    finally:
        for kind, handler in previous_handlers.items():
            signal.signal(kind, handler)
    print(json.dumps(report), flush=True)
    raise SystemExit(75 if report['stop_reason'] else report['returncode'])


if __name__ == '__main__':
    main()
