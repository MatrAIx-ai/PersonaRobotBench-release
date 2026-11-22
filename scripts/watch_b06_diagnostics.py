#!/usr/bin/env python3
"""Resume a frozen serial queue of zero-model G1 engineering diagnostics.

Config keys: root, python_sdk, shared_lock, status_path, interval_s (300),
min_ram_gib (4.5), guard_timeout_s (240), jobs. Each job has id, kind
(motor/grasp_control), command, worker_out, guard_base, and optional inputs
(absolute files), expected ({task, quality} for grasp controls), timeout_s.
Commands use only the existing motor-control or frozen grasp-control CLIs.
The first invocation writes a .frozen.json sidecar; changed inputs halt work.
Failed physical attempts are retained for review and are never rerun here.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from run_v2d_guarded import available, atomic_report, process_snapshot, sha
from build_b06_task_delivery import read, artifact, bound_artifact, motor_evidence

WORKERS = {"prepare_arctic_g1_candidate.py": ("motor", "control"),
           "prepare_arctic_g1_sources.py": ("motor", "control"),
           "prepare_arctic_g1_initial_state.py": ("motor", "control"),
           "arctic_g1_grasp_run.py": ("grasp_control", "run")}


def require(value, message):
    if not value: raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def stamp():
    return datetime.now(timezone.utc).isoformat()


def options(command):
    require(len(command) >= 3 and len(command[3:]) % 2 == 0, "Expected a known control argv and paired options")
    pairs = list(zip(command[3::2], command[4::2]))
    require(len(dict(pairs)) == len(pairs), "Duplicate worker options")
    return dict(pairs)


def pinned_artifacts(value):
    """Only the frozen candidate/job's declared file closure, no source glob."""
    if isinstance(value, dict):
        if set(value) == {"path", "bytes", "sha256"}:
            bound_artifact(value, value["path"]); return {value["path"]}
        return set().union(*(pinned_artifacts(item) for item in value.values()))
    if isinstance(value, list): return set().union(*(pinned_artifacts(item) for item in value))
    return set()


def freeze_config(path):
    path = Path(path).absolute(); raw = read(path)
    frozen_path = path.with_suffix(".frozen.json")
    if frozen_path.exists():
        frozen = read(frozen_path)
        require(frozen.get("raw_config_sha256") == digest(raw), "Queue config changed; prepare a new reviewed config")
        return frozen
    cfg = json.loads(json.dumps(raw))
    cfg.update(root=str(Path(raw["root"]).absolute()), python_sdk=str(Path(raw["python_sdk"]).absolute()),
               shared_lock=str(Path(raw["shared_lock"]).absolute()), status_path=str(Path(raw["status_path"]).absolute()))
    require(Path(cfg["status_path"]) not in (path, frozen_path), "Status must not overwrite the config or frozen sidecar")
    for key, default in (("interval_s", 300), ("min_ram_gib", 4.5), ("guard_timeout_s", 240)):
        cfg[key] = cfg.get(key, default)
        require(type(cfg[key]) in (int, float) and math.isfinite(cfg[key]) and cfg[key] > 0, "Invalid positive queue limit: "+key)
    require(cfg["min_ram_gib"] >= 4.5, "Physical diagnostic admission must retain at least 4.5 GiB")
    root = Path(cfg["root"]); require(root.is_dir() and os.access(cfg["python_sdk"], os.X_OK), "Missing root or SDK launcher")
    pins = {str(Path(__file__).absolute()), str(root/"scripts/run_v2d_guarded.py"), cfg["python_sdk"],
            str(root/"scripts/build_b06_task_delivery.py")}
    ids = set(); require(isinstance(cfg.get("jobs"), list) and cfg["jobs"], "Supply a nonempty diagnostic queue")
    for job in cfg["jobs"]:
        require(isinstance(job.get("id"), str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", job["id"]) and job["id"] not in ids, "Duplicate/invalid job ID")
        ids.add(job["id"])
        command = job["command"]; require(isinstance(command, list) and len(command) >= 3 and all(isinstance(x, str) for x in command), "Command must be an argv")
        require(command[0] == cfg["python_sdk"] and Path(command[1]).parent == root/"scripts" and
                Path(command[1]).name in WORKERS and WORKERS[Path(command[1]).name] == (job["kind"], command[2]), "Only existing zero-model diagnostic CLIs are supported")
        opts = options(command)
        allowed = {"--prepared", "--out", "--mode", "--wall-seconds", "--joint", "--delta-rad", "--experience"} if job["kind"] == "motor" else {"--job", "--out", "--wall-seconds"}
        require(set(opts) <= allowed and opts.get("--out") == job["worker_out"], "Unknown options or mismatched worker output")
        worker_out, guard_base = Path(job["worker_out"]), Path(job["guard_base"])
        require(worker_out.is_absolute() and guard_base.is_absolute() and worker_out != guard_base and
                not guard_base.is_relative_to(worker_out), "Worker/guard outputs must be distinct absolute paths")
        pins.add(command[1]); pins.update(map(str, job.get("inputs", [])))
        if job["kind"] == "motor":
            require(opts.get("--mode") in ("no_action", "joint_nudge") and "--prepared" in opts, "Invalid motor diagnostic")
            spec_path = Path(opts["--prepared"])/"g1_candidate.json"; spec = read(spec_path)
            pins.add(str(spec_path)); pins.add(str(spec_path.parent/spec.get("scene", "initial.usda")))
            pins.update(pinned_artifacts(spec))
            job.update(number=spec["number"], mode=opts["--mode"])
        else:
            require("--job" in opts, "Frozen grasp control requires --job")
            spec_path = Path(opts["--job"])/"job.json"; spec = read(spec_path)
            require(spec.get("model_calls_allowed") == 0 and spec.get("mode") in ("positive", "no_action", "wrong_action"), "Invalid zero-model grasp-control contract")
            expected = {"task": "PASS", "quality": "PASS"} if spec["mode"] == "positive" else {"task": "FAIL", "quality": "FAIL"}
            require(job.get("expected", expected) == expected, "Control expectation must match its frozen positive/negative role")
            job.update(number=spec["number"], mode=spec["mode"], expected=expected)
            pins.add(str(spec_path)); pins.update(row["path"] for row in [spec["candidate_spec"], spec["worker_snapshot"], *spec["worker_sources"]])
            pins.update(pinned_artifacts(spec)); pins.update(pinned_artifacts(read(spec["candidate_spec"]["path"])))
            if spec.get("motor_plan_file") is not None: pins.add(spec["motor_plan_file"]["path"])
        require(type(job["number"]) is int and 404 <= job["number"] <= 453, "Only B06 clips are in this queue")
        job["timeout_s"] = job.get("timeout_s", job.get("guard_timeout_s", cfg["guard_timeout_s"]))
        require(type(job["timeout_s"]) in (int, float) and math.isfinite(job["timeout_s"]) and job["timeout_s"] > 0, "Invalid guard timeout")
    cfg.update(raw_config_sha256=digest(raw), input_files={name: artifact(name) for name in sorted(pins)})
    atomic_report(frozen_path, cfg)
    return cfg


def lock_available(path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        try: fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: return False
    return True


def notify(title, body):
    try: return subprocess.run(["notify-send", title, body], capture_output=True, timeout=5).returncode
    except (OSError, subprocess.TimeoutExpired): return None


def guard_attempts(job):
    base = Path(job["guard_base"])
    names = [base] if base.exists() else []
    names += sorted(path for path in base.parent.glob(base.name+"_attempt*")
                    if re.fullmatch(re.escape(base.name)+r"_attempt0*[1-9][0-9]*", path.name))
    return names


def assess(cfg, job):
    """Existing physical work is either verified once or handed back for review."""
    final = []
    for folder in guard_attempts(job):
        report = read(folder/"guard.json")
        require(report.get("command") == job["command"], "Guard argv differs from frozen job")
        if report.get("status") in ("blocked_shared_gpu_lock", "blocked_host_memory"):
            require(report.get("child_pid") is None and report.get("child_exit_code") is None, "Blocked guard unexpectedly launched a child")
        else: final.append(report)
    require(len(final) <= 1, "Multiple physical guard attempts exist for this fixed worker output")
    out = Path(job["worker_out"])
    if not final:
        require(not out.exists(), "Existing worker output has no healthy finalized guard; review rather than rerun")
        return False
    guard = final[0]
    require(guard.get("status") == "exited" and guard.get("child_exit_code") == 0 and guard.get("stop_reason") is None and
            not guard.get("cleanup_errors") and (guard.get("cleanup") is None or guard["cleanup"].get("remaining") == []), "Physical guard failed or is incomplete; review required")
    opts = options(job["command"])
    if job["kind"] == "motor":
        module = importlib.import_module(Path(job["command"][1]).stem)
        prepared = Path(opts["--prepared"]); spec = module.preflight(prepared)
        family = {"prepare_arctic_g1_sources.py":"use", "prepare_arctic_g1_initial_state.py":"initial_state"}.get(Path(job["command"][1]).name, "grab")
        result = motor_evidence(Path(cfg["root"]), job["number"], prepared, spec, job["mode"], isaac_lock=Path(cfg["shared_lock"]), family=family)
        require(result["status"] == "PASS_RESET_STEP_ACTUATION_ONLY", "Motor evidence rejected: "+str(result.get("reason", result["status"])))
    else:
        report = read(out/"verification.json"); cleanup = read(out/"cleanup.json")
        require(report.get("schema_version") == "arctic.g1_grasp_execution/1" and report.get("number") == job["number"] and
                report.get("mode") == job["mode"] and report.get("status") == "PHYSICAL_CONTROL_COMPLETED" and
                report.get("physical_execution_completed") is True and report.get("model_calls") == 0, "Frozen grasp control did not execute cleanly")
        bound_artifact(report["job"], Path(opts["--job"])/"job.json")
        require(report.get("strict_task_outcome") == job["expected"]["task"] and
                report.get("physical_quality", {}).get("status") == job["expected"]["quality"], "Physical control violates its frozen expected task/quality outcome")
        require(report.get("trace_file") == "trace.jsonl.gz" and sha(out/"trace.jsonl.gz") == report.get("trace_sha256"), "Physical trace hash mismatch")
        require(cleanup.get("worker_exit_code_requested") == 0 and cleanup.get("timeline_stopped") is True and
                not (out/"candidate_callback_cleanup_error.json").exists(), "Physical control cleanup failed")
    return True


class Watcher:
    def __init__(self, config, *, clock=None, spawn=None, memory=None, lock_probe=None, notifier=None, assessor=None):
        self.cfg = freeze_config(config); self.identity = digest(self.cfg)
        self.clock, self.spawn = clock or time.time, spawn or subprocess.Popen
        self.memory, self.lock_probe, self.notifier = memory or available, lock_probe or lock_available, notifier or notify
        self.assessor = assessor or assess; self.process = None
        self.path = Path(self.cfg["status_path"])
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.state = read(self.path) if self.path.exists() else dict(completed=[], current=None, notifications=[], phase="prepared")
        require(self.state.get("configuration_sha256", self.identity) == self.identity, "Status belongs to another frozen queue")
        self.state["configuration_sha256"] = self.identity
        self.state.update(watcher_pid=os.getpid(), started_at_utc=self.state.get("started_at_utc", stamp()))

    def alert(self, reason, job=None):
        key = reason+":"+str(len(self.state["completed"]))+":"+(job or "queue")
        if key not in self.state["notifications"]:
            try: delivery = self.notifier("PersonaRobotBench: "+reason.replace("_", " "), "B06 diagnostics: "+(job or "queue")+"; "+str(len(self.state["completed"]))+" completed.")
            except Exception: delivery = None
            self.state.setdefault("notification_delivery", []).append({"key":key,"returncode":delivery,"time_utc":stamp()})
            self.state["notifications"].append(key)

    def tick(self):
        now = self.clock(); self.state["checked_at_utc"] = stamp()
        try:
            if self.state["phase"] == "halted": return self.save()
            current = self.state["current"]
            if current is not None:
                row = process_snapshot().get(current["pid"])
                active = self.process.poll() is None if self.process is not None else bool(row and row["start"] == current["pid_start"] and row["state"] != "Z")
                if active:
                    if now-current["started_at"] >= self.cfg["interval_s"]: self.alert("stuck", current["id"])
                    return self.save()
                receipt = Path(current["guard_directory"])/"guard.json"
                if receipt.exists() and read(receipt).get("status") in ("blocked_shared_gpu_lock", "blocked_host_memory"):
                    self.alert(read(receipt)["status"], current["id"])
                self.process = None; self.state["current"] = None
            for name, record in self.cfg["input_files"].items(): bound_artifact(record, name)
            for job in self.cfg["jobs"]:
                if job["id"] in self.state["completed"]: continue
                if self.assessor(self.cfg, job):
                    self.state["completed"].append(job["id"]); self.state["last_progress_at_utc"] = stamp()
                    self.state["next_launch_at"] = 0
                    continue
                if now < self.state.get("next_launch_at", 0):
                    self.state["phase"] = "backoff"; return self.save()
                if not self.lock_probe(self.cfg["shared_lock"]):
                    self.state["phase"] = "waiting_for_shared_gpu_lock"; self.alert(self.state["phase"], job["id"]); return self.save()
                if self.memory() < self.cfg["min_ram_gib"]*1024**3:
                    self.state["phase"] = "waiting_for_ram"; self.alert("waiting_for_ram", job["id"]); return self.save()
                require(not Path(job["worker_out"]).exists(), "Worker output already exists; no automatic physical rerun")
                base = Path(job["guard_base"]); attempt = 2 if base.exists() else 1
                while base.with_name(base.name+f"_attempt{attempt:02d}").exists(): attempt += 1
                output = base.with_name(base.name+f"_attempt{attempt:02d}")
                output.parent.mkdir(parents=True, exist_ok=True)
                command = [sys.executable, str(Path(self.cfg["root"])/"scripts/run_v2d_guarded.py"), "--out", str(output),
                    "--timeout", str(job["timeout_s"]), "--lock", self.cfg["shared_lock"], "--cwd", self.cfg["root"], "--", *job["command"]]
                with output.with_suffix(".watcher.log").open("x") as stream:
                    self.process = self.spawn(command, cwd=self.cfg["root"], stdin=subprocess.DEVNULL,
                        stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                row = process_snapshot().get(self.process.pid, {})
                self.state.update(phase="running", current=dict(id=job["id"], pid=self.process.pid, pid_start=row.get("start"),
                    started_at=now, guard_directory=str(output)), next_launch_at=now+self.cfg["interval_s"])
                return self.save()
            self.state["phase"] = "complete"; self.alert("complete")
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as exc:
            self.state.update(phase="halted", error=type(exc).__name__+": "+str(exc)); self.alert("error_review_required")
        return self.save()

    def save(self):
        self.state.update(total=len(self.cfg["jobs"]), completed_count=len(self.state["completed"]),
                          pending_count=len(self.cfg["jobs"])-len(self.state["completed"]),
                          current_job=self.state["current"]["id"] if self.state["current"] else None)
        atomic_report(self.path, self.state); return self.state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True); parser.add_argument("--once", action="store_true")
    args = parser.parse_args(argv); watcher = Watcher(args.config)
    lock_path = watcher.path.with_suffix(".watcher.lock"); lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as stream:
        try: fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: parser.error("Another watcher owns this queue")
        while True:
            state = watcher.tick(); print(json.dumps(state), flush=True)
            if args.once or state["phase"] in ("complete", "halted"): return 1 if state["phase"] == "halted" else 0
            time.sleep(1 if state["current"] is not None else watcher.cfg["interval_s"])


if __name__ == "__main__": raise SystemExit(main())
