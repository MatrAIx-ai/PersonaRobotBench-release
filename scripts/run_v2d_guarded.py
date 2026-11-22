#!/usr/bin/env python3
"""Run one declared zero-model physics/control command under host guards.

Example: python scripts/run_v2d_guarded.py --out outputs/control_guard_01 \
    --timeout 240 -- /absolute/isaac-python.sh scripts/control.py --out outputs/control_01

This Linux resource supervisor accepts an arbitrary local argv after ``--``.
It does not enforce a model-call ban or authenticate task/checker success.
Authentication belongs in the caller's environment, never command arguments.
Only this launcher and its recorded child lineage may be cleaned up. Descendants
that create another session remain included in memory accounting and cleanup.
"""
from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
GIB = 1024**3
ADMIT_BYTES, FLOOR_BYTES, CAP_BYTES = int(4.5*GIB), int(1.5*GIB), 3*GIB
ENV_FIELDS = ("PRB_ISAAC_LOCK", "PRB_ISAAC_LOCK_HELD", "PRB_GPU_INDEX",
              "CUDA_VISIBLE_DEVICES", "ISAAC_GPU_INDEX", "OMP_NUM_THREADS",
              "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "PYTHONDONTWRITEBYTECODE",
              "PYTHONUNBUFFERED")


class QueueTimeout(TimeoutError):
    """The shared lock was not acquired within its separate queue budget."""


def bounded_blocking_lock(stream, timeout):
    """Join the kernel lock queue without spending the child's active budget."""
    if signal.getitimer(signal.ITIMER_REAL) != (0., 0.):
        raise RuntimeError("Blocking queue admission requires an unused alarm timer")
    previous = signal.getsignal(signal.SIGALRM)
    def expired(signum, frame):
        raise QueueTimeout("Shared-lock queue budget exhausted before child launch")
    signal.signal(signal.SIGALRM, expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, timeout)
        fcntl.flock(stream, fcntl.LOCK_EX)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.)
        signal.signal(signal.SIGALRM, previous)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_report(path, value):
    path = Path(path)
    temporary = path.with_name(path.name+"."+uuid.uuid4().hex+".tmp")
    try:
        with os.fdopen(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n"); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try: os.fsync(directory)
        finally: os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def available():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1])*1024
    raise RuntimeError("MemAvailable is missing; resource admission is unavailable")


def process_snapshot(proc=Path("/proc")):
    rows = {}
    for path in Path(proc).iterdir():
        if not path.name.isdigit(): continue
        try:
            fields = (path/"stat").read_text().rsplit(")", 1)[1].split()
            rss = (next(int(line.split()[1])*1024 for line in (path/"status").read_text().splitlines()
                        if line.startswith("VmRSS:")) if fields[0] != "Z" else 0)
            pid = int(path.name)
            rows[pid] = dict(pid=pid, ppid=int(fields[1]), pgid=int(fields[2]),
                             start=int(fields[19]), state=fields[0], rss=rss)
        except (OSError, ValueError, IndexError, StopIteration):
            pass  # Process exit races never establish ownership of a reused PID.
    return rows


class OwnedProcesses:
    """Linux subreaper tracking with PID birth identity and safe group checks."""
    def __init__(self, parent=None, baseline=None, snapshot=None):
        self.parent = os.getpid() if parent is None else parent
        self.snapshot = snapshot or process_snapshot
        before = self.snapshot() if baseline is None else baseline
        self.baseline = {(row["pid"], row["start"]) for row in before.values()}
        self.known, self.roots, self.subreaper = {}, {}, False
        self.original_subreaper = None

    def enable_subreaper(self):
        if sys.platform != "linux":
            raise RuntimeError("This guard requires Linux /proc and child subreaping")
        library = ctypes.CDLL(None, use_errno=True)
        previous = ctypes.c_int()
        if library.prctl(37, ctypes.byref(previous), 0, 0, 0) != 0:  # PR_GET_CHILD_SUBREAPER
            raise OSError(ctypes.get_errno(), "Cannot inspect child subreaper state")
        self.original_subreaper = previous.value
        if library.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
            raise OSError(ctypes.get_errno(), "Cannot enable child subreaper")
        self.subreaper = True

    def restore_subreaper(self):
        if self.original_subreaper is not None:
            library = ctypes.CDLL(None, use_errno=True)
            if library.prctl(36, self.original_subreaper, 0, 0, 0) != 0:
                raise OSError(ctypes.get_errno(), "Cannot restore child subreaper state")

    def register(self, process, snapshot=None):
        rows = self.snapshot() if snapshot is None else snapshot
        self.roots[process.pid] = process
        row = rows.get(process.pid)
        if row is None and process.poll() is not None:
            self.update(rows)
            return
        if row is None or row["ppid"] != self.parent or row["pgid"] != process.pid:
            raise RuntimeError("Command did not start in an authenticated child process group")
        self.known[process.pid] = row["start"]
        self.update(rows)

    def update(self, snapshot=None):
        rows = self.snapshot() if snapshot is None else snapshot
        changed = True
        while changed:
            changed = False
            for pid, row in rows.items():
                if self.known.get(pid) == row["start"]: continue
                parent = rows.get(row["ppid"])
                parent_owned = parent is not None and self.known.get(parent["pid"]) == parent["start"]
                adopted = (self.subreaper and row["ppid"] == self.parent and
                           (pid, row["start"]) not in self.baseline and pid not in self.roots)
                if parent_owned or adopted:
                    self.known[pid] = row["start"]; changed = True
        return rows

    def rss(self, rows=None):
        rows = self.update(rows)
        return sum(row["rss"] for pid, row in rows.items() if self.known.get(pid) == row["start"])

    def cleanup_plan(self, rows=None):
        rows = self.update(rows)
        groups = {row["pgid"] for pid, row in rows.items()
                  if self.known.get(pid) == row["start"] and row["state"] != "Z"}
        plans = []
        for pgid in sorted(groups):
            members = [row for row in rows.values() if row["pgid"] == pgid and row["state"] != "Z"]
            safe = (pgid > 1 and pgid != os.getpgrp() and
                    all(self.known.get(row["pid"]) == row["start"] for row in members))
            plans.append(dict(pgid=pgid, safe=safe, members=[row["pid"] for row in members]))
        return plans

    def reap(self):
        for process in self.roots.values(): process.poll()
        rows = self.update()
        for pid, row in rows.items():
            if pid in self.roots or self.known.get(pid) != row["start"]: continue
            try: os.waitpid(pid, os.WNOHANG)
            except ChildProcessError: pass

    def cleanup(self, grace=3., clock=time.monotonic, sleep=time.sleep):
        actions = []
        for sig, duration in ((signal.SIGTERM, grace), (signal.SIGKILL, 2.)):
            deadline, signalled = clock()+duration, set()
            while True:
                self.reap()
                plans = self.cleanup_plan()
                if not plans: break
                for plan in plans:
                    identity = (plan["pgid"], tuple(plan["members"]))
                    if identity in signalled: continue
                    signalled.add(identity)
                    outcome = dict(plan, signal=sig.name, signalled=False)
                    if plan["safe"]:
                        try: os.killpg(plan["pgid"], sig); outcome["signalled"] = True
                        except ProcessLookupError: pass
                    actions.append(outcome)
                if clock() >= deadline: break
                sleep(min(.05, max(0., deadline-clock())))
        self.reap()
        return dict(actions=actions, remaining=self.cleanup_plan())


class StopRequested(Exception):
    def __init__(self, signum): self.signum = signum; super().__init__("Signal "+str(signum))


def stop_requested(signum, _frame):
    raise StopRequested(signum)


def disable_child_core_dump():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def public_argv(command):
    """Do not serialize obvious credential arguments; raw argv is hash-bound."""
    sensitive = ("api-key", "api_key", "password", "token", "authorization", "secret")
    result, hide_next = [], False
    for value in command:
        if hide_next:
            result.append("<redacted>"); hide_next = False; continue
        key, separator, _ = value.partition("=")
        if any(word in key.lower() for word in sensitive):
            result.append(key+"=<redacted>" if separator else key)
            hide_next = not separator
        else: result.append(value)
    return result


def run_guard(command, out, *, timeout=240., gpu_index=0, lock=None, cwd=ROOT,
              poll=.25, cleanup_grace=3., environ=None, popen=None, clock=None,
              sleep=None, memory_probe=None, tracker_factory=None, queue_timeout=0.,
              max_rss_bytes=CAP_BYTES):
    """Run one fresh attempt. JSON status is resource evidence, never task PASS."""
    if (not command or not all(isinstance(value, str) for value in command) or not command[0]
            or any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0
                   for x in (timeout, poll, cleanup_grace))
            or type(gpu_index) is not int or gpu_index < 0
            or type(queue_timeout) not in (int, float) or not math.isfinite(queue_timeout) or queue_timeout < 0
            or type(max_rss_bytes) is not int or max_rss_bytes <= 0):
        raise ValueError("Use a command, finite positive timing values and a nonnegative GPU index")
    admit_bytes = max(ADMIT_BYTES, max_rss_bytes + FLOOR_BYTES)
    popen, clock, sleep = popen or subprocess.Popen, clock or time.monotonic, sleep or time.sleep
    memory_probe, tracker_factory = memory_probe or available, tracker_factory or OwnedProcesses
    environment = dict(os.environ if environ is None else environ)
    lock = Path(lock or environment.get("PRB_ISAAC_LOCK") or
                f"/tmp/prb-model-gpu-{os.getuid()}-{gpu_index}.lock").expanduser().absolute()
    out, cwd = Path(out).expanduser().absolute(), Path(cwd).expanduser().absolute()
    out.mkdir(parents=True, exist_ok=False)
    start = invocation_start = clock()
    admitted = False
    report = dict(schema_version="v2d.control_resource_guard/1", command=public_argv(command),
        command_sha256=hashlib.sha256(json.dumps(command, ensure_ascii=False).encode()).hexdigest(),
        cwd=str(cwd), lock=str(lock), gpu_index=gpu_index, model_calls_allowed=None,
        model_call_restriction_enforced=False, task_success_not_implied=True,
        declared_use="Resource guard for arbitrary argv; model usage requires independent runner/inference receipts",
        model_usage="NOT_INSPECTED_BY_RESOURCE_GUARD",
        guard_source=dict(path=str(Path(__file__).resolve()), sha256=sha(__file__)),
        limits=dict(admit_available_bytes=admit_bytes, min_available_bytes=FLOOR_BYTES,
                    max_group_rss_bytes=max_rss_bytes, wall_s=timeout, queue_timeout_s=queue_timeout),
        admission="bounded_blocking_shared_lock" if queue_timeout else "nonblocking_shared_lock",
        queue_wait_s=0.,
        memory_accounting="All authenticated owned descendants, including separate sessions",
        status="not_started", peak_group_rss_bytes=0, min_host_available_bytes=None,
        stop_reason=None, child_exit_code=None, child_exit_before_cleanup=None,
        cleanup=None, cleanup_errors=[], core_dump_disabled_in_child=False,
        started_at_utc=datetime.now(timezone.utc).isoformat())
    process = tracker = lock_stream = None
    code, previous_handlers = 1, {}
    try:
        atomic_report(out/"guard.json", report)
        for sig in (signal.SIGTERM, signal.SIGINT):
            previous_handlers[sig] = signal.signal(sig, stop_requested)
        if not cwd.is_dir(): raise ValueError("Command cwd is not an existing directory")
        lock.parent.mkdir(parents=True, exist_ok=True)
        lock_stream = lock.open("a")
        try:
            if queue_timeout:
                report["status"] = "waiting_shared_gpu_lock"
                atomic_report(out/"guard.json", report)
                bounded_blocking_lock(lock_stream, queue_timeout)
                report["queue_wait_s"] = clock()-invocation_start
                start = clock()
            else:
                fcntl.flock(lock_stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            report["status"], code = "blocked_shared_gpu_lock", 3
        except QueueTimeout:
            report["status"], code = "blocked_shared_gpu_queue_timeout", 3
        else:
            admitted = True
            report["admitted_at_utc"] = datetime.now(timezone.utc).isoformat()
            free = memory_probe()
            report["min_host_available_bytes"] = free
            if free < admit_bytes:
                report["status"], code = "blocked_host_memory", 3
            else:
                tracker = tracker_factory(); tracker.enable_subreaper()
                environment.update(PRB_ISAAC_LOCK=str(lock), PRB_ISAAC_LOCK_HELD="1",
                    PRB_GPU_INDEX=str(gpu_index), CUDA_VISIBLE_DEVICES=str(gpu_index), ISAAC_GPU_INDEX=str(gpu_index),
                    OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
                    PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
                report["environment_overrides"] = {key: environment[key] for key in ENV_FIELDS}
                with (out/"physics.log").open("x") as stream:
                    process = popen(command, cwd=cwd, env=environment, stdin=subprocess.DEVNULL,
                        stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
                        preexec_fn=disable_child_core_dump)
                    report.update(child_pid=process.pid, core_dump_disabled_in_child=True,
                                  status="running", elapsed_s=clock()-start,
                                  heartbeat_at_utc=datetime.now(timezone.utc).isoformat())
                    tracker.register(process)
                    atomic_report(out/"guard.json", report)
                    last_heartbeat = clock()
                    while process.poll() is None:
                        rss, free = tracker.rss(), memory_probe()
                        report["peak_group_rss_bytes"] = max(rss, report["peak_group_rss_bytes"])
                        report["min_host_available_bytes"] = min(free, report["min_host_available_bytes"])
                        if clock()-last_heartbeat >= 5.:
                            report.update(elapsed_s=clock()-start,
                                          heartbeat_at_utc=datetime.now(timezone.utc).isoformat())
                            atomic_report(out/"guard.json", report)
                            last_heartbeat = clock()
                        reason = ("memory_cap" if rss > max_rss_bytes else
                                  "host_memory_floor" if free < FLOOR_BYTES else
                                  "wall_timeout" if clock()-start >= timeout else None)
                        if reason:
                            report["stop_reason"] = reason; break
                        sleep(poll)
                    report["child_exit_before_cleanup"] = process.poll()
                    if report["stop_reason"]:
                        report["status"], code = "guard_stopped", 2
                    else:
                        report["status"] = "exited"
                        code = process.returncode if process.returncode >= 0 else 128-process.returncode
    except BaseException as exc:
        report["status"] = "interrupted" if isinstance(exc, (StopRequested, KeyboardInterrupt)) else "error"
        report["error"] = type(exc).__name__+": "+str(exc)
        code = 128+exc.signum if isinstance(exc, StopRequested) else 130 if isinstance(exc, KeyboardInterrupt) else 1
    finally:
        previous_mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM, signal.SIGINT})
        try:
            if tracker is not None:
                try:
                    report["cleanup"] = tracker.cleanup(grace=cleanup_grace)
                    if report["cleanup"]["remaining"]:
                        report["cleanup_errors"].append("Owned descendants remain; unsafe groups are never signalled")
                except BaseException as exc:
                    report["cleanup_errors"].append(type(exc).__name__+": "+str(exc))
            if process is not None:
                report["child_exit_code"] = process.poll()
                if report["child_exit_code"] is None:
                    report["cleanup_errors"].append("Command leader is still running after owned-process cleanup")
            if tracker is not None and hasattr(tracker, "restore_subreaper"):
                try: tracker.restore_subreaper()
                except BaseException as exc:
                    report["cleanup_errors"].append(type(exc).__name__+": "+str(exc))
            if report["cleanup_errors"]:
                report["status"], code = "cleanup_failed", 1
            if queue_timeout and not admitted:
                report["queue_wait_s"] = clock()-invocation_start
            report.update(wall_s=0. if queue_timeout and not admitted else clock()-start,
                          total_wall_s=clock()-invocation_start, launcher_exit=code,
                          finished_at_utc=datetime.now(timezone.utc).isoformat())
            atomic_report(out/"guard.json", report)
        finally:
            if lock_stream is not None: lock_stream.close()
            for sig, handler in previous_handlers.items(): signal.signal(sig, handler)
            signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)
    return code


def positive(value):
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("Value must be finite and positive")
    return parsed


def queue_seconds(value):
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError("Queue timeout must be finite and nonnegative; zero keeps nonblocking admission")
    return parsed


def nonnegative(value):
    try: parsed = int(value)
    except ValueError as exc: raise argparse.ArgumentTypeError("GPU index must be a nonnegative integer") from exc
    if parsed < 0: raise argparse.ArgumentTypeError("GPU index must be a nonnegative integer")
    return parsed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Fresh guard/log directory; existing paths are never overwritten")
    parser.add_argument("--timeout", type=positive, default=240.)
    parser.add_argument("--queue-timeout", type=queue_seconds, default=0.,
                        help="Optional shared-lock queue budget, separate from active --timeout; default0 keeps nonblocking admission")
    parser.add_argument("--gpu-index", type=nonnegative, default=os.environ.get("PRB_GPU_INDEX", "0"))
    parser.add_argument("--lock", type=Path, help="Host-wide lock; defaults to PRB_ISAAC_LOCK or /tmp/prb-model-gpu-UID-GPU.lock")
    parser.add_argument("--cwd", type=Path, default=ROOT)
    parser.add_argument("--poll", type=positive, default=.25)
    parser.add_argument("--cleanup-grace", type=positive, default=3.)
    parser.add_argument("--max-rss-gib", type=positive, default=CAP_BYTES/GIB,
                        help="Explicit child-tree RSS cap; admission also reserves the unchanged host-memory floor")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command: parser.error("Supply a local command after --")
    code = run_guard(command, args.out, timeout=args.timeout, gpu_index=args.gpu_index,
        lock=args.lock, cwd=args.cwd, poll=args.poll, cleanup_grace=args.cleanup_grace,
        queue_timeout=args.queue_timeout, max_rss_bytes=int(args.max_rss_gib*GIB))
    print(json.dumps({key: json.loads((args.out/"guard.json").read_text())[key]
                      for key in ("status", "stop_reason", "child_exit_code", "launcher_exit")}))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
