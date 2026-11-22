"""Bounded cleanup for launcher-owned process groups (stdlib only)."""
import os
import signal
import subprocess
import threading
import time

STOPPING = threading.Event()
_LOCK = threading.RLock()
_PROCESSES = set()


def group_exists(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False


def terminate_group(process, grace_s=2.):
    """Terminate descendants even when their original leader already exited.

    A killed orphan can remain a zombie until its new parent reaps it. Report
    that remaining group explicitly; SIGKILL has already stopped its execution.
    """
    report = {"pgid": process.pid, "term_sent": False, "kill_sent": False}
    try:
        os.killpg(process.pid, signal.SIGTERM)
        report["term_sent"] = True
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + grace_s
    while group_exists(process.pid) and time.monotonic() < deadline:
        process.poll()  # Reap the leader, but do not confuse it with its group.
        time.sleep(min(.05, max(0., deadline - time.monotonic())))
    if group_exists(process.pid):
        try:
            os.killpg(process.pid, signal.SIGKILL)
            report["kill_sent"] = True
        except ProcessLookupError:
            pass
    process.wait(timeout=5)
    report["group_present_after_kill"] = group_exists(process.pid)
    return report


def install_shutdown_handlers():
    def stop(signum, _frame):
        STOPPING.set()
        with _LOCK:
            processes = list(_PROCESSES)
        for process in processes:
            terminate_group(process)
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)


def run_group(command, *, input=None, capture_output=False, timeout=None,
              check=False, cleanup_grace_s=2., **kwargs):
    """subprocess.run semantics, with a new session and bounded group cleanup."""
    if capture_output:
        kwargs.update(stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if input is not None:
        kwargs["stdin"] = subprocess.PIPE
    with _LOCK:
        if STOPPING.is_set():
            raise RuntimeError("launcher is shutting down; no new subprocess may start")
        process = subprocess.Popen(command, start_new_session=True, **kwargs)
        _PROCESSES.add(process)
    cleaned = False
    try:
        stdout, stderr = process.communicate(input=input, timeout=timeout)
        result = subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
        if check:
            result.check_returncode()
        return result
    except BaseException as exc:
        cleanup = terminate_group(process, cleanup_grace_s)
        cleaned = True
        if hasattr(exc, "add_note"):  # Python 3.10 supervisors lack PEP 678.
            exc.add_note("Process-group cleanup: " + repr(cleanup))
        else:
            exc.process_group_cleanup = cleanup
        raise
    finally:
        # Also clean a child that outlived a successful shell/wrapper.
        if not cleaned and group_exists(process.pid):
            terminate_group(process, cleanup_grace_s)
        with _LOCK:
            _PROCESSES.discard(process)
