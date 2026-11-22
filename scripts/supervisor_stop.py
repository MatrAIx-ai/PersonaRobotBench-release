#!/usr/bin/env python3
"""Drain an explicitly pinned parallel supervisor without signaling a reused PID.

SIGTERM asks the supervisor to stop admitting work and let active trials finish.
This helper never signals worker groups and never escalates to SIGKILL. A Linux
pidfd binds the signal and the exit wait to the validated process instance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import select
import signal
import sys
import time


class Refused(RuntimeError):
    """An ownership or provenance check failed; no signal is permitted."""


class LinuxRuntime:
    def boot_id(self):
        return Path('/proc/sys/kernel/random/boot_id').read_text().strip()

    def identity(self, pid):
        try:
            text = Path(f'/proc/{pid}/stat').read_text()
            fields = text.rsplit(')', 1)[1].split()
            if fields[0] in ('Z', 'X'):
                return None
            return {'pid': pid, 'start_ticks': fields[19]}
        except (FileNotFoundError, ProcessLookupError):
            return None
        except (OSError, IndexError, ValueError) as exc:
            raise Refused(f'Cannot inspect process {pid}: {exc}') from exc

    def uid(self, pid):
        return Path(f'/proc/{pid}').stat().st_uid

    def cmdline(self, pid):
        raw = Path(f'/proc/{pid}/cmdline').read_bytes()
        return [part.decode('utf-8', errors='strict') for part in raw.split(b'\0') if part]

    def open_pidfd(self, pid):
        if not hasattr(os, 'pidfd_open') or not hasattr(signal, 'pidfd_send_signal'):
            raise Refused('Linux pidfd support is required; refusing a PID-only signal')
        return os.pidfd_open(pid, 0)

    def send_term(self, pidfd):
        signal.pidfd_send_signal(pidfd, signal.SIGTERM)

    def exited(self, pidfd):
        return bool(select.select([pidfd], [], [], 0)[0])

    def close(self, pidfd):
        os.close(pidfd)

    def now(self):
        return time.monotonic()

    def sleep(self, seconds):
        time.sleep(seconds)


def regular_bytes(path):
    if path.is_symlink() or not path.is_file():
        raise Refused(f'Expected a regular non-symlink file: {path}')
    return path.read_bytes()


def validate_cmdline(argv, implementation, plan_path):
    script = str(implementation)
    if argv.count(script) != 1:
        raise Refused('Process command does not contain exactly the pinned supervisor')
    index = argv.index(script)
    if index + 1 >= len(argv) or argv[index + 1] != 'run':
        raise Refused('Process is not running the supervisor run command')
    if argv.count('--plan') != 1:
        raise Refused('Process command has no unique --plan')
    index = argv.index('--plan')
    if index + 1 >= len(argv) or argv[index + 1] != str(plan_path):
        raise Refused('Process command belongs to a different queue plan')


def drain(queue, implementation, implementation_sha256, plan_id, timeout,
          *, check_only=False, runtime=None):
    runtime = runtime or LinuxRuntime()
    if timeout <= 0:
        raise ValueError('Positive timeout required')
    if not re.fullmatch(r'[0-9a-f]{64}', implementation_sha256):
        raise ValueError('Expected a lowercase SHA256 implementation pin')
    if not re.fullmatch(r'[0-9a-f]{64}', plan_id):
        raise ValueError('Expected a lowercase SHA256 plan ID')
    queue = Path(queue).resolve(strict=True)
    implementation = Path(implementation).absolute()
    if implementation.is_symlink() or implementation != implementation.resolve(strict=True):
        raise Refused('Pinned implementation must use its canonical non-symlink path')
    if hashlib.sha256(regular_bytes(implementation)).hexdigest() != implementation_sha256:
        raise Refused('Pinned supervisor implementation hash differs')
    plan_path = queue / 'plan.json'
    if json.loads(regular_bytes(plan_path)).get('plan_id') != plan_id:
        raise Refused('Queue plan differs from the explicitly authorized plan ID')
    owner_path = queue / 'supervisor_process.json'
    if not owner_path.exists():
        return {'state': 'no_owner_record', 'signal_sent': False}
    owner_bytes = regular_bytes(owner_path)
    owner = json.loads(owner_bytes)
    if owner.get('plan_id') != plan_id:
        raise Refused('Owner plan differs; refusing to signal')
    if owner.get('boot_id') != runtime.boot_id():
        # A process instance from another boot cannot still be running. Treat
        # this as an idempotent no-op, never as authorization for the reused PID.
        return {'state': 'stale_previous_boot', 'signal_sent': False}
    if (owner.get('implementation') != str(implementation)
            or owner.get('implementation_sha256') != implementation_sha256):
        raise Refused('Owner implementation path or hash differs from the explicit pin')
    expected = owner.get('process')
    if (not isinstance(expected, dict) or set(expected) != {'pid', 'start_ticks'}
            or type(expected['pid']) is not int or expected['pid'] <= 1
            or not isinstance(expected['start_ticks'], str)
            or not expected['start_ticks'].isdecimal()):
        raise Refused('Owner process identity is malformed')
    pid = expected['pid']
    if runtime.identity(pid) != expected:
        return {'state': 'stale_owner_record', 'signal_sent': False, 'process': expected}
    if runtime.uid(pid) != os.geteuid():
        raise Refused('Owner process belongs to a different user')
    validate_cmdline(runtime.cmdline(pid), implementation, plan_path)
    if check_only:
        return {'state': 'validated_live_owner', 'signal_sent': False, 'process': expected}
    try:
        pidfd = runtime.open_pidfd(pid)
    except ProcessLookupError:
        return {'state': 'exited_before_signal', 'signal_sent': False, 'process': expected}
    try:
        # Revalidate after obtaining the instance-bound handle. If a PID was
        # recycled between stat and pidfd_open, no signal may reach its successor.
        if runtime.identity(pid) != expected or runtime.exited(pidfd):
            return {'state': 'exited_before_signal', 'signal_sent': False, 'process': expected}
        if runtime.uid(pid) != os.geteuid():
            raise Refused('Owner process user changed before signaling')
        validate_cmdline(runtime.cmdline(pid), implementation, plan_path)
        if regular_bytes(owner_path) != owner_bytes:
            raise Refused('Owner record changed during validation; retry against the new owner')
        if (runtime.boot_id() != owner['boot_id']
                or json.loads(regular_bytes(plan_path)).get('plan_id') != plan_id
                or hashlib.sha256(regular_bytes(implementation)).hexdigest() != implementation_sha256):
            raise Refused('Boot, plan, or implementation changed during validation')
        try:
            runtime.send_term(pidfd)
        except ProcessLookupError:
            return {'state': 'exited_before_signal', 'signal_sent': False, 'process': expected}
        deadline = runtime.now() + timeout
        while not runtime.exited(pidfd):
            remaining = deadline - runtime.now()
            if remaining <= 0:
                raise TimeoutError('Supervisor did not finish draining within the stop timeout; '
                                   'this helper did not kill any worker')
            runtime.sleep(min(.5, remaining))
        return {'state': 'drained', 'signal_sent': True, 'process': expected}
    finally:
        runtime.close(pidfd)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--queue', type=Path, required=True)
    parser.add_argument('--implementation', type=Path, required=True)
    parser.add_argument('--implementation-sha256', required=True)
    parser.add_argument('--plan-id', required=True)
    parser.add_argument('--timeout-seconds', type=int, default=1860)
    parser.add_argument('--check-only', action='store_true',
                        help='Validate ownership only; do not signal or wait')
    args = parser.parse_args(argv)
    try:
        result = drain(args.queue, args.implementation, args.implementation_sha256,
                       args.plan_id, args.timeout_seconds, check_only=args.check_only)
    except TimeoutError as exc:
        print(json.dumps({'state': 'timeout', 'error': str(exc)}), flush=True)
        return 124
    except (Refused, OSError, ValueError, TypeError, KeyError) as exc:
        print(json.dumps({'state': 'refused', 'error': str(exc)}), flush=True)
        return 2
    print(json.dumps(result), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
