"""Lightweight persistent oversight for the balanced frozen-label bulk queue.

This monitor reads runner-owned progress and PID files. It never launches model
requests, modifies predictions, or restarts the worker. Alerts are always saved
locally; desktop and optional sound delivery are best-effort and audited.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

VERSION = "cue-balanced-bulk-monitor/1.0"


def _iso(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat()


def _stamp(value):
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed.timestamp() if parsed.tzinfo is not None else None
    except (AttributeError, ValueError, TypeError):
        return None


def _read(path):
    return json.loads(Path(path).read_text())


def _atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with os.fdopen(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _append(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "a") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def available_ram_gib():
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024 ** 2)
    except (OSError, ValueError, IndexError):
        pass
    return None


def process_status(pid):
    if type(pid) is not int or pid <= 0:
        return {"pid": pid, "alive": False, "start_ticks": None, "state": "missing"}
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return {"pid": pid, "alive": False, "start_ticks": None, "state": "dead"}
    except PermissionError:
        return {"pid": pid, "alive": True, "start_ticks": None, "state": "permission_denied"}
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return {"pid": pid, "alive": fields[0] not in ("Z", "X"), "start_ticks": fields[19], "state": fields[0]}
    except (OSError, IndexError):
        return {"pid": pid, "alive": True, "start_ticks": None, "state": "unverified"}


def notify_desktop(title, body, *, audible=False):
    """Record actual delivery outcomes; absence of desktop DBus is explicit."""
    result = {"desktop": {"attempted": False, "status": "unavailable", "returncode": None},
              "sound": {"attempted": False, "status": "disabled" if not audible else "unavailable", "returncode": None}}
    if not os.environ.get("DBUS_SESSION_BUS_ADDRESS"):
        result["desktop"]["status"] = "desktop_dbus_unavailable"
        if audible:
            result["sound"]["status"] = "desktop_dbus_unavailable"
        return result
    executable = shutil.which("notify-send")
    if executable:
        try:
            sent = subprocess.run([executable, title, body], capture_output=True, timeout=5, check=False)
            result["desktop"] = {"attempted": True, "status": "sent" if sent.returncode == 0 else "failed",
                                 "returncode": sent.returncode}
        except (OSError, subprocess.TimeoutExpired):
            result["desktop"] = {"attempted": True, "status": "failed", "returncode": None}
    sound = shutil.which("canberra-gtk-play") if audible else None
    if sound:
        try:
            played = subprocess.run([sound, "--id", "bell"], capture_output=True, timeout=5, check=False)
            result["sound"] = {"attempted": True, "status": "played" if played.returncode == 0 else "failed",
                               "returncode": played.returncode}
        except (OSError, subprocess.TimeoutExpired):
            result["sound"] = {"attempted": True, "status": "failed", "returncode": None}
    return result


class Monitor:
    def __init__(self, bulk_dir, *, monitor_dir=None, interval_s=300, stall_s=600,
                 heartbeat_max_age_s=180, min_ram_gib=2, expected_total=1000,
                 audible=False, clock=time.time, process_probe=process_status,
                 ram_probe=available_ram_gib, notifier=None):
        for name, value in (("interval_s", interval_s), ("stall_s", stall_s),
                            ("heartbeat_max_age_s", heartbeat_max_age_s)):
            if type(value) not in (int, float) or not 1 <= value <= 86400:
                raise ValueError(name + " must be between one second and one day")
        if type(min_ram_gib) not in (int, float) or not 0 <= min_ram_gib <= 100000:
            raise ValueError("min_ram_gib must be finite and nonnegative")
        if type(expected_total) is not int or expected_total < 1:
            raise ValueError("expected_total must be a positive integer")
        self.bulk_dir = Path(bulk_dir).resolve()
        self.output = Path(monitor_dir).resolve() if monitor_dir else self.bulk_dir / "monitor"
        self.output.mkdir(parents=True, exist_ok=True)
        if self.output == self.bulk_dir or self.output in (self.bulk_dir / "runtime", self.bulk_dir / "records"):
            raise ValueError("Monitor output must be separate from runner-owned files")
        self.interval_s, self.stall_s, self.heartbeat_max_age_s = interval_s, stall_s, heartbeat_max_age_s
        self.min_ram_gib, self.expected_total = min_ram_gib, expected_total
        self.clock, self.process_probe, self.ram_probe = clock, process_probe, ram_probe
        self.notifier = notifier or (lambda title, body: notify_desktop(title, body, audible=audible))
        self.status_path = self.output / "watch_status.json"
        self.identity = hashlib.sha256(str(self.bulk_dir).encode()).hexdigest()
        self.state = _read(self.status_path) if self.status_path.exists() else {
            "protocol": VERSION, "bulk_identity": self.identity, "started_at_utc": _iso(self.clock()),
            "active_issues": {}, "alert_episodes": {}, "last_completed": None,
            "last_progress_at": self.clock(), "completion_notified": False,
        }
        if self.state.get("protocol") != VERSION or self.state.get("bulk_identity") != self.identity:
            raise ValueError("Monitor status belongs to another queue or protocol")

    def _alert(self, key, message, *, recovered=False, completed=0):
        now = self.clock()
        episode = self.state["alert_episodes"].get(key, 0)
        if not recovered:
            episode += 1
            self.state["alert_episodes"][key] = episode
        event = {"protocol": VERSION, "time_utc": _iso(now), "issue": key,
                 "state": "recovered" if recovered else "active", "episode": episode,
                 "completed": completed, "message": message}
        try:
            outcome = self.notifier("PersonaRobotBench: " + ("recovered" if recovered else key.replace("_", " ")), message)
            event["delivery"] = outcome if isinstance(outcome, dict) else {"status": "unverified"}
        except Exception:
            event["delivery"] = {"status": "failed", "attempted": True}
        _append(self.output / "alerts.jsonl", event)
        _atomic(self.output / "alert.json", event)
        self.state["last_alert"] = event

    def _snapshot(self):
        path = self.bulk_dir / "progress.json"
        raw = _read(path)
        if not isinstance(raw, dict):
            raise ValueError("Bulk progress must be a JSON object")
        counts = {key: raw.get(key, 0 if key == "errors" else None) for key in ("completed", "total", "errors", "pending")}
        if any(type(value) is not int or value < 0 for value in counts.values()):
            raise ValueError("Invalid bulk progress counts")
        if counts["completed"] + counts["errors"] + counts["pending"] != counts["total"]:
            raise ValueError("Bulk progress counts do not cover its cohort")
        pid = raw.get("runner_pid")
        if not pid:
            runtime = self.bulk_dir / "runtime/runner.json"
            pid = _read(runtime).get("runner_pid") if runtime.exists() else None
        worker = self.process_probe(pid)
        if not isinstance(worker, dict):
            worker = {"pid": pid, "alive": bool(worker), "start_ticks": None}
        previous = self.state.get("worker", {})
        if (worker.get("pid") == previous.get("pid") and worker.get("start_ticks")
                and previous.get("start_ticks") and worker["start_ticks"] != previous["start_ticks"]):
            worker = {**worker, "alive": False, "state": "pid_reused"}
        heartbeat = _stamp(raw.get("heartbeat_at_utc"))
        active = raw.get("active_queries", [])
        if not isinstance(active, list):
            raise ValueError("Invalid active-query list")
        active_starts = [_stamp(row.get("started_at_utc")) for row in active if isinstance(row, dict)]
        return {**counts, "worker": worker, "heartbeat_at": heartbeat,
                "progress_mtime": path.stat().st_mtime, "active_count": len(active),
                "oldest_active_started_at": min((stamp for stamp in active_starts if stamp is not None), default=None),
                "runner_state": raw.get("status", raw.get("state")), "paused_reason": raw.get("paused_reason"),
                "global_launch_reservations": raw.get("global_launch_reservations"),
                "global_launch_cap": raw.get("global_launch_cap")}

    def tick(self):
        now, issues = self.clock(), {}
        try:
            snapshot = self._snapshot()
            completed = snapshot["completed"]
            previous_completed = self.state["last_completed"]
            if previous_completed is not None and completed < previous_completed:
                issues["completed_count_regressed"] = "The durable completed count decreased; immutable-result accounting needs inspection."
            elif previous_completed != completed:
                self.state["last_completed"] = completed
                self.state["last_progress_at"] = now
            complete = completed == snapshot["total"] == self.expected_total and snapshot["errors"] == 0
            if snapshot["total"] != self.expected_total:
                issues["cohort_size_mismatch"] = "Bulk total differs from the configured frozen cohort."
            paused = snapshot["runner_state"] in ("paused", "halted", "blocked") or bool(snapshot["paused_reason"])
            if not complete:
                if paused:
                    reason = str(snapshot["paused_reason"] or snapshot["runner_state"])[:160]
                    issues["queue_paused"] = "Balanced inference paused: " + reason
                elif not snapshot["worker"].get("alive"):
                    issues["worker_dead"] = "Balanced inference has unfinished cases and its recorded worker is not alive."
                if snapshot["errors"] and not paused:
                    issues["saved_errors"] = f"Balanced inference contains {snapshot['errors']} saved error records."
                if not paused and snapshot["worker"].get("alive"):
                    heartbeat = snapshot["heartbeat_at"]
                    if heartbeat is None or now - heartbeat > self.heartbeat_max_age_s:
                        issues["heartbeat_stale"] = "The live worker's durable heartbeat is missing or stale."
                    oldest = snapshot["oldest_active_started_at"]
                    if (now - self.state["last_progress_at"] >= self.stall_s
                            or oldest is not None and now - oldest >= self.stall_s):
                        issues["progress_stalled"] = "No additional completed inference for at least the configured stall interval."
            phase = "completed" if complete else ("paused" if paused else ("alert" if issues else "running"))
        except (OSError, ValueError, KeyError, TypeError):
            snapshot, complete, completed = {}, False, self.state.get("last_completed") or 0
            issues["progress_unavailable"] = "Bulk progress is missing, unreadable or inconsistent; worker state cannot be verified."
            phase = "alert"
        ram = self.ram_probe()
        ram_low = ram is not None and ram < self.min_ram_gib
        if ram_low and not complete:
            issues["low_available_ram"] = "Available RAM is below the inference admission threshold."
        if issues and phase == "running":
            phase = "alert"
        previous_issues = self.state["active_issues"]
        for key, message in issues.items():
            if previous_issues.get(key) != message:
                self._alert(key, message, completed=completed)
        for key in set(previous_issues) - set(issues):
            self._alert(key, "Balanced inference monitor: " + key.replace("_", " ") + " cleared.",
                        recovered=True, completed=completed)
        if complete and not self.state["completion_notified"]:
            self._alert("queue_complete", f"All {self.expected_total} balanced profiles have completed inference.", completed=completed)
            self.state["completion_notified"] = True
        self.state.update(
            checked_at_utc=_iso(now), phase=phase, all_complete=complete, active_issues=issues,
            completed=completed, total=snapshot.get("total", self.expected_total), errors=snapshot.get("errors"),
            pending=snapshot.get("pending"), active_count=snapshot.get("active_count"),
            worker=snapshot.get("worker", {}), heartbeat_age_s=(max(0, now - snapshot["heartbeat_at"])
            if snapshot.get("heartbeat_at") is not None else None),
            progress_file_age_s=(max(0, now - snapshot["progress_mtime"]) if snapshot.get("progress_mtime") else None),
            seconds_since_completed_progress=max(0, now - self.state["last_progress_at"]),
            available_ram_gib=ram, min_ram_gib=self.min_ram_gib, ram_below_threshold=ram_low,
            global_launch_reservations=snapshot.get("global_launch_reservations"),
            global_launch_cap=snapshot.get("global_launch_cap"), interval_s=self.interval_s,
            monitor_pid=os.getpid(), runner_state=snapshot.get("runner_state"),
        )
        _atomic(self.status_path, self.state)
        return self.state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bulk-dir", required=True)
    parser.add_argument("--monitor-dir")
    parser.add_argument("--interval", type=float, default=300)
    parser.add_argument("--stall-seconds", type=float, default=600)
    parser.add_argument("--heartbeat-max-age", type=float, default=180)
    parser.add_argument("--min-ram-gib", type=float, default=2)
    parser.add_argument("--expected-total", type=int, default=1000)
    parser.add_argument("--audible", action="store_true")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args(argv)
    monitor = Monitor(args.bulk_dir, monitor_dir=args.monitor_dir, interval_s=args.interval,
                      stall_s=args.stall_seconds, heartbeat_max_age_s=args.heartbeat_max_age,
                      min_ram_gib=args.min_ram_gib, expected_total=args.expected_total, audible=args.audible)
    with (monitor.output / ".monitor.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another monitor owns this output directory")
        _atomic(monitor.output / "monitor_process.json", {"protocol": VERSION, "pid": os.getpid(),
                "process": process_status(os.getpid()), "started_at_utc": _iso(time.time())})
        while True:
            state = monitor.tick()
            print(json.dumps({key: state.get(key) for key in ("checked_at_utc", "phase", "completed", "total", "errors", "pending", "active_issues")}), flush=True)
            if args.once or state["all_complete"]:
                return
            time.sleep(monitor.interval_s)


if __name__ == "__main__":
    main()
