"""Supervise one source-specific bounded authored ARCTIC grasp trial.

Controls, input hashes, actual worker exit, runtime health and inference receipts
are independent gates. Process exit zero alone never establishes task success.
This launcher does not validate source-scene reconstruction or source personas.
Runtime/authentication configuration stays in the caller's environment.
"""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import contextmanager
import ctypes
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

from astra_process import terminate_group
from components_runtime import resolve_runtime, source_state
from arctic_autonomous_policy import build_task, response_schema, SUPPORTED
from arctic_motor_skills import validate_motor_capabilities
from arctic_grasp_quality import QUALITY_CONTRACT, check_quality, quality_contract_sha256
from arctic_grasp_measurements import evaluate
from arctic_grasp_physx import EXECUTION_DEPENDENCIES, scripted_interface_actions
from arctic_grab_registry import CANDIDATES, SOURCE_SHA256 as GRAB_SOURCE_SHA256, USE_IDS, checker_goals, entry as registry_entry
from arctic_trace_io import iter_trace
from persona_robot_bench.external_controller import _validate, ControllerError

GIB = 1024**3
PARAMETERS = dict(model="gpt-6-astra", reasoning_effort="medium",
                  prompt_policy="v1", workers=1, max_decisions=20, max_actions=80,
                  max_sim_seconds=180, planner_timeout_s=180, broker_timeout_s=170,
                  broker_drain_timeout_s=200, wall_timeout_s=1500,
                  admit_available_bytes=int(4.5*GIB), min_available_bytes=int(1.5*GIB),
                  max_sdk_group_rss_bytes=3*GIB, contact_link="right_index_PP",
                  thumb_contact_link="right_thumb_elastomer", workspace_limit_m=1.2,
                  closure_fraction=.9, final_hold_duration_s=2, sdk_shutdown="fast", solver_profile="baseline")
SOLVER_PROFILES = {"baseline", "articulation_32_8", "tgs_external_forces_each_iteration", "pgs"}
BROKER_ENV_REMOVED = ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "CONDA_PREFIX", "CONDA_DEFAULT_ENV",
                      "PYTHONPLATLIBDIR", "PYTHONEXECUTABLE", "__PYVENV_LAUNCHER__", "PRB_ISAAC_LOCK_HELD")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def parameters_for(number, spec=None):
    require(type(number) is int and number in CANDIDATES, "Unsupported or source-blocked ARCTIC grab ID")
    result = dict(PARAMETERS, number=number)
    if spec is not None:
        require(spec.get("number") == number, "Prepared parameters belong to a different source ID")
        links = spec.get("hand_links", {})
        require(isinstance(links, dict), "Prepared native hand-link inventory missing")
        for parameter, body_key, prefix in (("contact_link", "contact_body", "right_index_"),
                ("thumb_contact_link", "thumb_contact_body", "right_thumb_")):
            names = [name for name, path in links.items() if path == spec.get(body_key) and
                     isinstance(name, str) and name.startswith(prefix)]
            require(len(names) == 1, "Prepared contact body lacks a unique declared native index/thumb link")
            result[parameter] = names[0]
        require(spec["contact_body"] != spec["thumb_contact_body"], "Prepared fingers must be distinct")
        profile = spec.get("solver_configuration", {}).get("profile", "baseline")
        require(profile in SOLVER_PROFILES, "Unrecognized frozen physics solver profile")
        result["solver_profile"] = profile
    else:
        result["solver_profile"] = "baseline"
    return result


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            result.update(chunk)
    return result.hexdigest()


def read(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), "Missing or symlinked evidence: "+str(path))
    value = json.loads(path.read_text())
    canonical(value)
    return value


def write(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def record(path):
    path = Path(path).absolute()
    require(path.is_file() and not path.is_symlink(), "Expected regular file: "+str(path))
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path))


def absolute(value):
    path = Path(value)
    require(path.is_absolute() and ".." not in path.parts, "Evidence paths must be absolute without traversal")
    require(not any(p.is_symlink() for p in [path, *path.parents]), "Symlinked evidence path: "+str(path))
    return path


def within(root, relative):
    path = Path(relative)
    require(not path.is_absolute() and ".." not in path.parts, "Escaping repository input")
    return absolute(Path(root)/path)


def same(a, b):
    return canonical(a) == canonical(b)


def available(meminfo=Path("/proc/meminfo")):
    for line in Path(meminfo).read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1])*1024
    raise RuntimeError("MemAvailable is unavailable; cannot admit SDK worker")


def process_snapshot(proc=Path("/proc")):
    """PID identity includes kernel start ticks; stale PID/PGID numbers are unsafe."""
    result = {}
    for folder in Path(proc).iterdir():
        if not folder.name.isdigit():
            continue
        try:
            fields = (folder/"stat").read_text().rsplit(")", 1)[1].split()
            rss = next(int(s.split()[1])*1024 for s in (folder/"status").read_text().splitlines()
                       if s.startswith("VmRSS:")) if fields[0] != "Z" else 0
            result[int(folder.name)] = dict(pid=int(folder.name), ppid=int(fields[1]),
                pgid=int(fields[2]), start=int(fields[19]), state=fields[0], rss=rss)
        except (OSError, ValueError, StopIteration, IndexError):
            continue  # Raced a process exit; never infer ownership from a reused PID.
    return result


def group_rss(pgid, snapshot=None):
    return sum(p["rss"] for p in (process_snapshot() if snapshot is None else snapshot).values()
               if p["pgid"] == pgid)


def guard_reason(host_available, sdk_rss, elapsed, parameters=PARAMETERS):
    if host_available < parameters["min_available_bytes"]:
        return "host_available_below_floor"
    if sdk_rss > parameters["max_sdk_group_rss_bytes"]:
        return "sdk_process_group_rss_above_cap"
    if elapsed >= parameters["wall_timeout_s"]:
        return "parent_wall_timeout"
    return None


class OwnedGroups:
    """Track only registered child lineages, including their separate sessions.

    A dedicated parent enables Linux subreaping before starting children, so
    short-lived Codex launchers cannot hide orphaned session descendants. Group
    cleanup is refused if *any* living member lacks a captured PID identity.
    """
    def __init__(self, parent=None, baseline=None):
        self.parent = os.getpid() if parent is None else parent
        self.baseline = set((p["pid"], p["start"]) for p in
                            (process_snapshot() if baseline is None else baseline).values())
        self.known = {}
        self.roots = {}
        self.subreaper = False

    def enable_subreaper(self):
        require(sys.platform == "linux", "Owned session cleanup requires Linux /proc/subreaping")
        library = ctypes.CDLL(None, use_errno=True)
        if library.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
            raise OSError(ctypes.get_errno(), "Cannot enable child subreaper")
        self.subreaper = True

    def register(self, process, role, snapshot=None):
        snapshot = process_snapshot() if snapshot is None else snapshot
        row = snapshot.get(process.pid)
        if row is None and process.poll() is not None:
            self.roots[process.pid] = process
            self.update(snapshot)
            return
        require(row is not None and row["ppid"] == self.parent and row["pgid"] == process.pid,
                "Child did not start in its own authenticated process group")
        self.known[process.pid] = (row["start"], role)
        self.roots[process.pid] = process
        self.update(snapshot)

    def update(self, snapshot=None):
        snapshot = process_snapshot() if snapshot is None else snapshot
        changed = True
        while changed:
            changed = False
            for pid, row in snapshot.items():
                if self.known.get(pid, (None,))[0] == row["start"]:
                    continue
                parent = snapshot.get(row["ppid"])
                parent_owned = (parent is not None and self.known.get(parent["pid"], (None,))[0] == parent["start"])
                orphan = (self.subreaper and row["ppid"] == self.parent and
                          (pid, row["start"]) not in self.baseline and pid not in self.roots)
                if parent_owned or orphan:
                    role = self.known[parent["pid"]][1] if parent_owned else "reaped_owned_descendant"
                    self.known[pid] = (row["start"], role)
                    changed = True
        return snapshot

    def cleanup_plan(self, snapshot=None):
        snapshot = self.update(snapshot)
        groups = {row["pgid"] for pid, row in snapshot.items()
                  if self.known.get(pid, (None,))[0] == row["start"] and row["state"] != "Z"}
        result = []
        for pgid in sorted(groups):
            members = [r for r in snapshot.values() if r["pgid"] == pgid and r["state"] != "Z"]
            safe = (pgid > 1 and pgid != os.getpgrp() and
                    all(self.known.get(r["pid"], (None,))[0] == r["start"] for r in members))
            result.append(dict(pgid=pgid, safe=safe, members=[r["pid"] for r in members]))
        return result

    def cleanup(self, roots=(), grace=3.):
        reports = []
        # Existing helper handles successful wrapper exits with live descendants.
        for process in roots:
            plans = {p["pgid"]: p for p in self.cleanup_plan()}
            if process.pid in plans and plans[process.pid]["safe"]:
                reports.append(terminate_group(process, grace_s=grace))
            else:
                process.poll()
        for sig in (signal.SIGTERM, signal.SIGKILL):
            plans = self.cleanup_plan()
            for plan in plans:
                if plan["safe"]:
                    try:
                        os.killpg(plan["pgid"], sig)
                    except ProcessLookupError:
                        pass
                reports.append(dict(plan, signal=sig.name, signalled=plan["safe"]))
            deadline = time.monotonic()+(grace if sig == signal.SIGTERM else 2.)
            while self.cleanup_plan() and time.monotonic() < deadline:
                for process in self.roots.values():
                    process.poll()
                # Reap only our adopted children; no unrelated process is signalled.
                try:
                    while os.waitpid(-1, os.WNOHANG)[0]:
                        pass
                except ChildProcessError:
                    pass
                time.sleep(.05)
        return dict(actions=reports, remaining=self.cleanup_plan())


@contextmanager
def shared_lock(runtime):
    """One nonblocking shared GPU lock, retained through broker drain/cleanup."""
    runtime.lock_path.parent.mkdir(parents=True, exist_ok=True)
    with runtime.lock_path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def prepared_grasp_binding(spec):
    """Freeze one declared object body; never search body contacts after execution."""
    bodies = spec.get("object_bodies")
    require(isinstance(bodies, list) and 1 <= len(bodies) <= 2 and
            all(isinstance(body, str) and body.startswith("/") for body in bodies) and
            len(set(bodies)) == len(bodies), "Invalid prepared object bodies")
    part = spec.get("grasp_object_part", "base")
    require(part in {"base", "top"}, "Invalid frozen grasp object part")
    require(part == "base" or len(bodies) == 2, "Top grasp requires the exact second object body")
    body = bodies[0 if part == "base" else 1]
    require(spec.get("grasp_object_body", body) == body, "Frozen grasp part/body mismatch")
    return {"grasp_object_part": part, "grasp_object_body": body}


def prepared_motor_capabilities(spec):
    value = spec.get("motor_capabilities")
    if value is None:
        return None
    value = validate_motor_capabilities(value)
    require(same(value["finger_joint_limits_rad"], spec.get("hand_joint_limits_rad")),
            "Prepared motor capabilities differ from native hand limits")
    return value


def quality_binding(spec):
    return dict(selected_body=spec["contact_body"], opposing_body=spec["thumb_contact_body"],
        object_body=prepared_grasp_binding(spec)["grasp_object_body"], object_bodies=spec["object_bodies"])


def runtime_file_binding(runtime, manifest_path=None, *, require_manifest=False):
    """Pin launchers and explicit caller-declared bootstrap inputs as data only.

    No dynamic dependency discovery or whole-SDK hermeticity is implied. Exact
    regular paths are required. Symlink routing/venv semantics must be reviewed
    separately, never silently resolved to a different invocation path.
    """
    def regular(value):
        require(isinstance(value,(str,Path)), 'Runtime file path must be explicit')
        return record(absolute(Path(value).expanduser()))
    primary={'python':regular(runtime.python),
             'wrapper':regular(runtime.wrapper) if runtime.wrapper is not None else None}
    records={value['path']:value for value in primary.values() if value is not None}
    manifest_record=None;declared=[]
    require(not require_manifest or manifest_path is not None,
            'This runtime requires an explicit bootstrap file manifest')
    if manifest_path is not None:
        manifest_record=regular(manifest_path)
        def unique(pairs):
            value={}
            for key,item in pairs:
                require(key not in value,'Duplicate runtime manifest JSON key')
                value[key]=item
            return value
        value=json.loads(Path(manifest_record['path']).read_text(),object_pairs_hook=unique)
        require(isinstance(value,dict) and set(value)=={'schema_version','files'} and
                value['schema_version']=='arctic.runtime_file_manifest/1',
                'Runtime manifest accepts only its version and files, no commands or task data')
        require(isinstance(value['files'],list) and 1<=len(value['files'])<=256,
                'Declare1..256 explicit runtime files')
        seen=set()
        for row in value['files']:
            require(isinstance(row,dict) and set(row)=={'path','bytes','sha256'} and isinstance(row['path'],str) and
                    type(row['bytes']) is int and row['bytes']>=0 and
                    isinstance(row['sha256'],str) and len(row['sha256'])==64 and
                    all(char in '0123456789abcdef' for char in row['sha256']),
                    'Runtime entries require exact path, byte count and lowercase SHA256 only')
            item=regular(row['path'])
            require(item['path'] not in seen and item['path']!=manifest_record['path'],
                    'Duplicate or self-referential runtime manifest path')
            require(item['sha256']==row['sha256'] and item['bytes']==row['bytes'],
                    'Runtime manifest file bytes/hash differ: '+item['path'])
            seen.add(item['path']);declared.append(item);records[item['path']]=item
        require(regular(manifest_record['path'])==manifest_record,'Runtime manifest changed while binding')
        records[manifest_record['path']]=manifest_record
    binding={'schema_version':'arctic.runtime_file_binding/1','primary_launchers':primary,
             'declared_manifest':manifest_record,'declared_runtime_files':declared,
             'manifest_required':bool(require_manifest),
             'scope':('PRIMARY_LAUNCHERS_AND_CALLER_DECLARED_BOOTSTRAP_FILES' if manifest_record else
                      'PRIMARY_LAUNCHERS_ONLY_EXTERNAL_SDK_PLATFORM_ASSUMPTION'),
             'closure_policy':'DECLARED_FILES_ONLY_NOT_DYNAMIC_DEPENDENCY_DISCOVERY',
             'installed_SDK_distribution_hermetic':False}
    return binding,records


def verify_prepared(directory, root=ROOT, number=None):
    directory, root = absolute(directory), absolute(root)
    spec, receipt = read(directory/"scene.json"), read(directory/"verification.json")
    driver_hash = sha(root/"scripts/arctic_grasp_physx.py")
    require(receipt.get("status") == "BUILT_ONLY_NOT_EXECUTED" and
            receipt.get("producer_sha256") == driver_hash and receipt.get("model_calls") == 0,
            "Prepared fixture must be CPU-built by the exact current driver without inference")
    number = spec.get("number") if number is None else number
    parameters = parameters_for(number, spec)
    goals = checker_goals(root, number)
    sample_id = goals["sample"]["sample_id"]
    family = registry_entry(number)["object_family"]
    require(spec.get("number") == number and spec.get("object_family") == family and
            spec.get("workspace_limit_m") == PARAMETERS["workspace_limit_m"], "Wrong prepared fixture")
    require(spec.get("contact_body") == spec["hand_links"].get(parameters["contact_link"]) and
            spec.get("thumb_contact_body") == spec["hand_links"].get(parameters["thumb_contact_link"]) and
            spec["contact_body"] != spec["thumb_contact_body"], "Prepared contact-body mismatch")
    prepared_grasp_binding(spec)
    capabilities = prepared_motor_capabilities(spec)
    require(same(spec.get("physical_quality_contract"), QUALITY_CONTRACT),
            "Missing or changed prospective physical quality contract")
    require(receipt.get("scene_sha256") == sha(directory/"initial.usda") and
            receipt.get("scene_spec_sha256") == sha(directory/"scene.json"), "Prepared bytes changed")
    source = spec["source"]
    samples = read(root/"motion_player/index.json")["samples"]
    rows = [s for s in samples if s.get("number") == number]
    require(len(rows) == 1, "Missing/duplicate source index identity")
    sample = rows[0]
    build_task(number, sample, "0"*64, workspace_limit_m=1.2,
               max_decisions=PARAMETERS["max_decisions"], max_actions=PARAMETERS["max_actions"], max_sim_seconds=180,
               motor_capabilities=capabilities)
    require(same(source.get("source_sample"), sample), "Prepared sample does not match exact current index")
    binding = source["native_binding"]
    require(binding.get("sample_id") == sample_id and binding.get("object_family") == family,
            "Native binding identity mismatch")
    require(source.get("source_sha256") == GRAB_SOURCE_SHA256[number], "Prepared numerical source belongs to a different registry sequence")
    require(spec.get("config_sha256") == goals["config_sha256"], "Prepared checker differs from the pinned original config")
    inputs = [record(root/"scripts/arctic_grasp_physx.py"), record(directory/"initial.usda"),
              record(directory/"scene.json"), record(directory/"verification.json")]
    declared = [(within(root, source["source_file"]), source["source_sha256"]),
                (absolute(spec["config"]), spec["config_sha256"]),
                (within(root, binding["native_receipt_file"]), binding["native_receipt_sha256"])]
    declared += [(within(root, r["path"]), r["sha256"]) for r in binding["identity_files"]]
    require(spec.get("asset_dependencies"), "Unbound transitive actor assets")
    declared += [(absolute(v["path"]), v["sha256"]) for v in spec["assets"].values()]
    declared += [(absolute(v["path"]), v["sha256"]) for v in spec["asset_dependencies"]]
    for path, expected in declared:
        r = record(path)
        require(r["sha256"] == expected, "Prepared dependency changed: "+str(path))
        inputs.append(r)
    for dependency in spec["asset_dependencies"]:
        require(Path(dependency["path"]).stat().st_size == dependency["bytes"], "Asset length changed")
    config = read(spec["config"])
    require(config.get("sample") == {"dataset": "arctic", "sample_id": sample_id} and
            config.get("task_rules", {}).get("require_lift") is False,
            "Wrong unchanged checker config")
    return spec, sample, {r["path"]: r for r in inputs}


def option(command, key):
    require(isinstance(command, list) and command.count(key) == 1, "Ambiguous/missing guard option "+key)
    i = command.index(key)
    require(i+1 < len(command), "Guard option lacks value "+key)
    return command[i+1]


def reported_trace_path(episode, verification, *, allow_undeclared_gzip=True):
    """Resolve lossless traces; inferred gzip is for diagnostics, not acceptance.

    Complete-episode verification disables inference and retains the historical
    plain-trace default. A complete gzip worker must declare its name/encoding.
    """
    name = verification.get("trace_file")
    undeclared = name is None
    if undeclared:
        # Older error reports omit the name; only a lone gzip trace is inferred.
        gzip_only = allow_undeclared_gzip and (Path(episode)/"trace.jsonl.gz").is_file() and not (Path(episode)/"trace.jsonl").exists()
        name = "trace.jsonl.gz" if gzip_only else "trace.jsonl"
    require(type(name) is str and name in {"trace.jsonl", "trace.jsonl.gz"}, "Unsupported or escaping reported trace filename")
    path = Path(episode)/name
    record(path)
    with path.open("rb") as stream:
        compressed = stream.read(2) == b"\x1f\x8b"
    encoding = verification.get("trace_encoding")
    if undeclared and name.endswith(".gz"):
        require(compressed, "Inferred compressed trace lacks gzip bytes")
    elif name.endswith(".gz"):
        require(compressed and encoding == "gzip-jsonl", "Compressed trace declaration/bytes differ")
    else:
        require(not compressed and encoding in (None, "jsonl"), "Historical plain trace declaration/bytes differ")
    return path


def incomplete_worker_trace_evidence(episode):
    """Retain actual trace files after an error without authenticating a trial.

    Older errored workers may not have reached their trace declaration. Inspect
    both fixed filenames for diagnostics instead of assuming the legacy plain
    name. This helper never supplies missing checker or execution evidence.
    """
    paths = [Path(episode)/name for name in ("trace.jsonl", "trace.jsonl.gz")]
    return {"scope": "INCOMPLETE_WORKER_DIAGNOSTIC_ONLY",
            "task_success_implied": False,
            "artifacts": [record(path) for path in paths if path.exists()]}


def verify_trace_clock(path, verification, clock, telemetry, expected_object_bodies=None):
    """Stream all samples, retaining only the unchanged fixed32-sample tail."""
    tail = deque(maxlen=32)
    count = sleeping = invalid = 0
    initial_penetration = 0.
    strict_safety = any(key in verification for key in ("sleeping_object_observation_count",
        "invalid_contact_observation_count", "initial_contact_penetration_max_m"))
    if strict_safety:
        require(all(key in verification for key in ("sleeping_object_observation_count",
            "invalid_contact_observation_count", "initial_contact_penetration_max_m")),
            "Incomplete whole-episode trace safety counters")
    first_time = last_time = last_tick = None
    for count, frame in enumerate(iter_trace(path), 1):
        tick, timestamp = frame.get("observed_physics_step_callbacks"), frame.get("t")
        require(type(tick) is int and tick == count*4 and
                type(timestamp) in (int, float) and math.isfinite(timestamp) and
                frame.get("clock_source") == "sum_of_verified_PhysX_step_callback_dt" and
                abs(timestamp-tick*clock["callback_dt_s"]) <= tick*1e-7+1e-9,
                "Raw trace clock/stride differs from actual callback accounting")
        require(last_time is None or timestamp > last_time, "Raw trace timestamps are not strictly increasing")
        if first_time is None: first_time = timestamp
        last_time, last_tick = timestamp, tick
        sleep = frame.get("object_sleep_states", {})
        valid, separations = frame.get("contact_measurements_valid"), frame.get("contact_separations_m")
        if strict_safety:
            require(isinstance(sleep, dict) and bool(sleep) and all(type(v) is bool for v in sleep.values()) and
                    type(valid) is bool and valid is (not any(sleep.values())) and
                    isinstance(separations, list) and all(type(v) in (int, float) and math.isfinite(v) for v in separations),
                    "Invalid whole-episode measured safety fields")
            if expected_object_bodies is not None:
                require(set(sleep) == set(expected_object_bodies), "Raw object sleep-state coverage differs from frozen bodies")
            invalid += int(not valid)
            if frame.get("phase") == "initial_settle":
                initial_penetration = max(initial_penetration, max([-v for v in separations]+[0.]))
        sleeping += int(any(sleep.values()))
        tail.append(timestamp)
    require(count == verification.get("frames") and count >= 32 and
            0 <= clock["callback_events"]-last_tick < 4 and
            last_time <= clock["callback_time_s"]+1e-9,
            "Raw trace is incomplete or disagrees with global frame/callback counts")
    require(verification.get("sleeping_object_observation_count", sleeping) == sleeping,
            "Raw trace sleep accounting differs from global receipt")
    if strict_safety:
        require(type(verification["sleeping_object_observation_count"]) is int and
                type(verification["invalid_contact_observation_count"]) is int and
                verification["invalid_contact_observation_count"] == invalid and
                verification["initial_contact_penetration_max_m"] == initial_penetration and
                initial_penetration <= .002, "Raw safety counters or original initial-overlap guard disagree")
    windows = telemetry.get("final_window")
    require(isinstance(windows, list) and [r.get("t") for r in windows] == list(tail),
            "Checker telemetry does not use the fixed final32 actual observations")
    return dict(frames=count, sleeping_observations=sleeping, invalid_observations=invalid,
                initial_contact_penetration_max_m=initial_penetration,
                first_time_s=first_time, last_time_s=last_time, final_window_observations=len(tail))


def authenticated_control_plan(arguments, spec):
    """Bind a zero-model expert control file; never feed it to model requests."""
    path, plan = arguments.get("control_actions"), arguments.get("control_plan")
    require((path is None) is (plan is None), "Unbound scripted control file or plan")
    if path is None: return None
    require(isinstance(path, str) and isinstance(plan, dict) and
            set(plan) == {"file", "sha256", "schema_version", "actions"}, "Invalid explicit control-plan metadata")
    require(arguments.get("mode") == "close_hand" and arguments.get("control_via_policy_env") is True and
            not arguments.get("neutral_preshape") and not arguments.get("approach_plan") and
            not arguments.get("approach_waypoints") and all(arguments.get("approach_"+axis, 0.) == 0. for axis in "xyz"),
            "Explicit positive control conflicts with automatic interventions")
    path = absolute(path)
    require(absolute(plan["file"]) == path and plan["sha256"] == sha(path), "Control file path/hash changed")
    document = read(path)
    require(isinstance(document, dict) and set(document) == {"schema_version", "actions"} and
            document["schema_version"] == plan["schema_version"] == "arctic.scripted_motor_control/1" and
            same(document["actions"], plan["actions"]), "Control file schema/actions differ from the frozen plan")
    actions = plan["actions"]
    require(isinstance(actions, list) and 1 <= len(actions) <= PARAMETERS["max_actions"] and
            isinstance(actions[-1], dict) and actions[-1].get("skill") == "done" and
            all(isinstance(a, dict) and a.get("skill") != "done" for a in actions[:-1]),
            "Explicit control must terminate once with done within its action bound")
    schema = response_schema(spec["workspace_limit_m"], motor_capabilities=prepared_motor_capabilities(spec))
    schema = schema["properties"]["steps"]["items"]["properties"]["action"]
    try:
        for action in actions: _validate(action, schema)
    except ControllerError as error:
        raise ValueError("Explicit control action differs from the frozen motor schema") from error
    return record(path)


def verify_scripted_control(episode, verification, kind, clock, spec=None):
    """Bind real callback-interface controls to their recorded physics intervals."""
    require(kind in {"positive", "no_action", "wrong_action", "contact_ablation"}, "Missing callback control kind")
    arguments = verification.get("arguments", {})
    require(arguments.get("control_via_policy_env") is True,
            "Legacy direct controls cannot validate the autonomous callback interface")
    path = Path(episode)/"scripted_interface_controls.json"
    control = read(path)
    require(same(control, verification.get("scripted_interface_control")) and
            set(control) == {"kind", "model_calls", "events"} and
            control["kind"] == "scripted_physical_interface_control" and
            type(control["model_calls"]) is int and control["model_calls"] == 0,
            "Scripted callback-control artifact differs from worker verification")
    forbidden = {"request_id", "attempt_id", "model", "model_id", "expected_model", "reasoning_effort"}
    def reject_model_identity(value):
        if isinstance(value, dict):
            require(not set(value).intersection(forbidden), "Scripted controls must not invent model/request identities")
            for child in value.values(): reject_model_identity(child)
        elif isinstance(value, list):
            for child in value: reject_model_identity(child)
    reject_model_identity(control)
    plan_record = authenticated_control_plan(arguments, spec) if spec is not None else None
    require(plan_record is None or kind in {"positive", "contact_ablation"}, "Explicit motor calibration is permitted only for the positive control and its matched ablation")
    sequence = scripted_interface_actions(SimpleNamespace(**arguments))
    if plan_record is not None:
        require(same(sequence, arguments["control_plan"]["actions"]), "Driver did not execute the exact explicit control plan")
    events = control["events"]
    require(isinstance(events, list) and len(events) == len(sequence) and events,
            "Missing or extraneous callback control actions")
    if kind == "no_action":
        require([a["skill"] for a in sequence] == ["hold", "done"], "Invalid no-action interface sequence")
        statuses = ["success", "success"]
    elif kind == "wrong_action":
        require([a["skill"] for a in sequence] == ["open_hand", "close_hand", "done"],
                "Wrong-action control must test opening/failed closing without Cartesian motion")
        statuses = ["success", "failed", "success"]
    else:
        statuses = ["success"]*len(sequence)
    dt, tolerance = clock["callback_dt_s"], 1e-7
    boundaries = {}
    # Retain only action boundaries, not full frames or an episode-sized list.
    wanted = {round(1./dt)}
    end_tick = round(1./dt)
    for action in sequence:
        duration = 2. if action["skill"] == "done" else 0. if action["skill"] == "observe" else action["duration_s"]
        end_tick += round(duration/dt)
        wanted.add(end_tick)
    row_count, last_tick, last_timestamp = 0, None, None
    trace_path = reported_trace_path(episode, verification)
    for index, frame in enumerate(iter_trace(trace_path)):
            tick, timestamp = frame.get("observed_physics_step_callbacks"), frame.get("t")
            require(type(tick) is int and tick == (index+1)*4 and
                    type(timestamp) in (int, float) and math.isfinite(timestamp) and
                    frame.get("clock_source") == "sum_of_verified_PhysX_step_callback_dt" and
                    abs(timestamp-tick*dt) <= tick*tolerance+1e-9,
                    "Control trace callback clock/sampling interval is invalid")
            if tick in wanted: boundaries[tick] = timestamp
            row_count += 1; last_tick, last_timestamp = tick, timestamp
    require(row_count > 0 and row_count == verification.get("frames") and
            0 <= clock["callback_events"]-last_tick < 4 and
            last_timestamp <= clock["callback_time_s"]+1e-9,
            "Control trace does not cover the complete measured callback clock")
    tick = round(1./dt)  # Driver's explicit one-second initial settle.
    require(tick in boundaries, "Missing measured initial-settle boundary")
    intervals = [(0, tick, "initial_settle")]
    previous_time = boundaries[tick]
    for index, (event, action, status) in enumerate(zip(events, sequence, statuses)):
        require(isinstance(event, dict) and set(event) == {"index", "action", "start_s", "end_s", "result"} and
                type(event.get("index")) is int and event["index"] == index and same(event["action"], action),
                "Unordered, changed or extraneous scripted callback command")
        result = event["result"]
        require(isinstance(result, dict) and result.get("status") == status and
                result.get("finished") is (index == len(events)-1) and result.get("task_success_granted") is False,
                "Callback control skill did not produce its required measured postcondition")
        duration = 2. if action["skill"] == "done" else 0. if action["skill"] == "observe" else action["duration_s"]
        steps = int(round(duration/dt))
        commanded = steps*dt
        end_tick = tick+steps
        require(type(event["start_s"]) in (int, float) and type(event["end_s"]) in (int, float) and
                math.isfinite(event["start_s"]) and math.isfinite(event["end_s"]) and
                math.isclose(event["start_s"], previous_time, rel_tol=0, abs_tol=1e-9) and
                (math.isclose(event["end_s"], boundaries[end_tick], rel_tol=0, abs_tol=1e-9)
                 if end_tick in boundaries else abs(event["end_s"]-end_tick*dt) <= end_tick*tolerance+1e-9),
                "Scripted control event is not bound to actual trace callback boundaries")
        elapsed = event["end_s"]-event["start_s"]
        timing = result.get("timing", {})
        require(set(timing) == {"requested_duration_s", "commanded_physics_steps", "commanded_duration_s",
                "maximum_elapsed_s", "physics_step_s", "per_step_tolerance_s", "quantization",
                "actual_duration_s", "observed_physics_callback_steps"} and
                same(timing["requested_duration_s"], float(duration)) and
                type(timing["commanded_physics_steps"]) is int and timing["commanded_physics_steps"] == steps and
                type(timing["observed_physics_callback_steps"]) is int and timing["observed_physics_callback_steps"] == steps and
                timing["physics_step_s"] == dt and timing["per_step_tolerance_s"] == tolerance and
                timing["quantization"] == "nearest whole physics step; Python round ties to even" and
                math.isclose(timing["commanded_duration_s"], commanded, rel_tol=0, abs_tol=1e-12) and
                math.isclose(timing["maximum_elapsed_s"], steps*(dt+tolerance), rel_tol=0, abs_tol=1e-12) and
                math.isclose(timing["actual_duration_s"], elapsed, rel_tol=0, abs_tol=1e-9) and
                abs(elapsed-commanded) <= steps*tolerance+1e-9,
                "Scripted control whole-step duration/callback evidence differs")
        if "elapsed_sim_seconds" in result:
            require(math.isclose(result["elapsed_sim_seconds"], elapsed, rel_tol=0, abs_tol=1e-9), "Skill elapsed time changed")
        if steps: intervals.append((tick, end_tick, "scripted_control:"+action["skill"]))
        previous_time = event["end_s"]
        tick = end_tick
    require(tick == clock["callback_events"], "Physics steps exist outside declared callback control actions")
    interval = 0
    for frame in iter_trace(trace_path):
        tick, phase = frame["observed_physics_step_callbacks"], frame.get("phase")
        while interval < len(intervals) and tick > intervals[interval][1]: interval += 1
        require(interval < len(intervals) and intervals[interval][0] < tick <= intervals[interval][1] and
                phase == intervals[interval][2], "Trace contains an undeclared control phase/command")
    return record(path)


def verify_model_trace_actions(episode, verification, clock):
    """Bind every recorded physics row to initial settle or one policy action.

    This authenticates physical intervals only; the inference auditor separately
    authenticates each event's actual model request and response-plan prefix.
    """
    path = Path(episode)/"autonomous_events.json"
    events = read(path)
    require(isinstance(events, list) and events, "Missing actual policy action events")
    dt, tolerance = clock["callback_dt_s"], 1e-7
    tick = round(1./dt)
    intervals = [(0, tick, "initial_settle")]
    previous_time = None
    for index, event in enumerate(events):
        require(isinstance(event, dict) and event.get("index") == index and
                isinstance(event.get("action"), dict) and isinstance(event.get("result"), dict),
                "Invalid actual policy event")
        start, end, result = event.get("start_s"), event.get("end_s"), event["result"]
        require(type(start) in (int, float) and type(end) in (int, float) and
                math.isfinite(start) and math.isfinite(end) and end >= start and
                abs(start-tick*dt) <= tick*tolerance+1e-9 and
                (previous_time is None or math.isclose(start, previous_time, rel_tol=0, abs_tol=1e-9)) and
                result.get("task_success_granted") is False,
                "Policy actions contain an unrecorded physics gap or grant unchecked success")
        if end > start:
            timing = result.get("timing", {})
            steps = timing.get("observed_physics_callback_steps")
            require(type(steps) is int and steps > 0 and
                    steps == timing.get("commanded_physics_steps") and
                    abs(end-start-steps*dt) <= steps*tolerance+1e-9 and
                    math.isclose(timing.get("actual_duration_s", -1), end-start, rel_tol=0, abs_tol=1e-9),
                    "Policy event duration is not bound to actual physics callbacks")
            intervals.append((tick, tick+steps, "policy:"+event["action"].get("skill", "")))
            tick += steps
        previous_time = end
    require(tick == clock["callback_events"] and
            math.isclose(previous_time, clock["callback_time_s"], rel_tol=0, abs_tol=1e-9),
            "Physics steps exist outside actual policy action intervals")
    interval = 0
    for frame in iter_trace(reported_trace_path(episode, verification)):
        tick = frame["observed_physics_step_callbacks"]
        while interval < len(intervals) and tick > intervals[interval][1]: interval += 1
        require(interval < len(intervals) and intervals[interval][0] < tick <= intervals[interval][1] and
                frame.get("phase") == intervals[interval][2], "Raw physics phase is not an actual policy action")
    return record(path)


def verify_episode(episode, spec, producer_hash, *, control=True, root=ROOT, control_kind=None):
    """Authenticate local evidence bindings and rerun the unchanged CPU checker."""
    episode = absolute(episode)
    v = read(episode/"verification.json")
    # Preserve the causal worker error before trying a trace filename that an
    # incomplete worker may never have had a chance to declare.
    require("error" not in v,
            "Worker error, stale producer or incomplete PhysX execution. "
            "Worker error before completion assessment: "+str(v.get("error")))
    require(v.get("producer_sha256") == producer_hash and
            v.get("physical_execution_completed") is True and v.get("physics_engine") == "physx",
            "Worker error, stale producer or incomplete PhysX execution")
    trace_path = reported_trace_path(episode, v, allow_undeclared_gzip=False)
    names = ["verification.json", trace_path.name, "telemetry.json", "binding.json", "scene.json",
             "initial.usda", "prepared_fixture.json", "physics_clock_audit.json", "sensor_preflight.json",
             "physics_scene_preflight.json", "subscription_cleanup.json", "cleanup.json"]
    evidence = [record(episode/name) for name in names]
    v, scene, clock = (read(episode/name) for name in ["verification.json", "scene.json", "physics_clock_audit.json"])
    dependency_files = [record(within(root, relative)) for relative in EXECUTION_DEPENDENCIES]
    expected_dependencies = dict(zip(EXECUTION_DEPENDENCIES, (r["sha256"] for r in dependency_files)))
    require(same(v.get("execution_dependency_sha256"), expected_dependencies),
            "Missing, changed or unexpected execution dependency hashes")
    evidence.extend(dependency_files)
    require(v.get("arguments", {}).get("number") == spec["number"] and same(scene, spec), "Control identity/config/assets differ")
    require(v.get("trace_sha256") == sha(trace_path), "Trace hash mismatch")
    require(v.get("initial_overlap_guard_pass") is True, "Initial overlap guard failed")
    require(clock.get("clock_source") == "sum_of_verified_PhysX_step_callback_dt" and
            clock.get("all_commanded_steps_had_one_callback") is True and clock.get("issues") == [] and
            type(clock.get("callback_events")) is int and clock["callback_events"] > 0 and
            clock["callback_events"] == clock.get("commanded_steps") == v.get("physical_step_callback_count") and
            math.isclose(clock.get("callback_dt_s", 0), 1/240, rel_tol=1e-7, abs_tol=1e-9) and
            math.isclose(clock["callback_time_s"], clock["callback_events"]*clock["callback_dt_s"], rel_tol=1e-6, abs_tol=1e-5) and
            math.isclose(clock["callback_time_s"], v["simulation_time_s"], rel_tol=1e-8, abs_tol=1e-6),
            "Measured physics clock binding failed")
    telemetry = read(episode/"telemetry.json")
    verify_trace_clock(trace_path, v, clock, telemetry, spec["object_bodies"])
    prepared = read(episode/"prepared_fixture.json")
    require(prepared.get("authored_before_sdk_startup") is True and
            prepared.get("scene_sha256") == sha(episode/"initial.usda") and
            prepared.get("scene_spec_sha256") == sha(episode/"scene.json"), "Episode prepared fixture mismatch")
    sensors = read(episode/"sensor_preflight.json")
    require(sensors.get("status") == "PASS" and sensors.get("before_setup_simulation") is True,
            "Contact sensor preflight failed")
    registered = read(episode/"physics_scene_preflight.json")["after_setup"]
    require(registered.get("usd_scenes") == ["/World/Physics"] and
            len(registered.get("registered_scenes", [])) == 1 and
            registered["registered_scenes"][0].get("path") == "/World/Physics", "Physics scene registration failed")
    require(read(episode/"subscription_cleanup.json").get("status") == "physics_step_subscription_unsubscribed",
            "Physics callback subscription not released")
    cleanup = read(episode/"cleanup.json")
    require(cleanup.get("timeline_stopped") is True and
            cleanup.get("status") in {"official_sdk_fast_worker_exit_requested", "sdk_close_returned"},
            "SDK worker cleanup evidence missing")
    binding = read(episode/"binding.json")
    grasp = prepared_grasp_binding(spec)
    capabilities = prepared_motor_capabilities(spec)
    parameters = parameters_for(spec["number"], spec)
    require(all(v["arguments"].get(key, PARAMETERS[key]) == parameters[key] for key in
                ("contact_link", "thumb_contact_link", "solver_profile")),
            "Executed native contact pair or physics solver differs from the prepared scene")
    require(v["arguments"].get("grasp_object_part", "base") == grasp["grasp_object_part"] and
            v["arguments"].get("enable_wrist_rotation", False) is
            (capabilities is not None and capabilities["wrist_enabled"]),
            "Executed grasp part or wrist capability differs from the prepared scene")
    require(binding.get("hand_body") == spec["contact_body"] and
            binding.get("object_body") == grasp["grasp_object_body"] and
            binding.get("support_body") == spec["support_body"], "Measured contact body binding differs")
    require(same(spec.get("physical_quality_contract"), QUALITY_CONTRACT),
            "Prospective quality criteria differ from the prepared contract")
    final_frames = deque(maxlen=QUALITY_CONTRACT["window"]["fixed_tail_rows"])
    for frame in iter_trace(trace_path): final_frames.append(frame)
    quality = check_quality(list(final_frames), quality_binding(spec))
    require(same(v.get("physical_quality"), quality),
            "Worker physical quality does not reproduce from the fixed raw trace tail")
    if spec["number"] in USE_IDS:
        from arctic_use_subaction_b05 import score_trace
        scored = score_trace(read(spec["config"]), trace_path, spec["object_bodies"])
    else:
        scored = evaluate(read(spec["config"]), telemetry, binding)
    require(scored.get("status") == "READY_FOR_CHECKER" and not scored.get("issues") and
            scored.get("task_outcome") == v.get("strict_task_outcome") == v.get("unchanged_checker_outcome") and
            same(scored.get("bound_config"), v.get("checker", {}).get("bound_config")),
            "Unchanged strict checker cannot reproduce the recorded outcome")
    if control:
        require(v.get("status") == "PHYSICAL_CONTROL_COMPLETED" and type(v.get("model_calls")) is int and v["model_calls"] == 0,
                "Preflight controls must have zero model calls")
        evidence.append(verify_scripted_control(episode, v, control_kind, clock, spec))
        plan_record = authenticated_control_plan(v["arguments"], spec)
        if plan_record is not None: evidence.append(plan_record)
    else:
        require(v["arguments"].get("control_actions") is None and v["arguments"].get("control_plan") is None and
                not v["arguments"].get("control_via_policy_env"), "Model execution used an expert control plan")
        evidence.append(verify_model_trace_actions(episode, v, clock))
    return v, evidence


def required_control_kinds(number):
    """A hinged part can fall open, so use clips also need a matched contact-ablation negative."""
    kinds = {"positive", "no_action", "wrong_action"}
    return kinds | {"contact_ablation"} if number in USE_IDS else kinds


def verify_controls(manifest_path, prepared_directory, spec, root=ROOT):
    manifest_path = absolute(manifest_path)
    manifest = read(manifest_path)
    kinds = required_control_kinds(spec["number"])
    use_clip = spec["number"] in USE_IDS
    require(set(manifest) == {"number", "controls"} and type(manifest["number"]) is int and
            manifest["number"] == spec["number"] and isinstance(manifest["controls"], list) and len(manifest["controls"]) == len(kinds),
            "Exactly the required source-specific controls are required")
    require({r.get("kind") for r in manifest["controls"]} == kinds,
            "One control of each required kind is required")
    evidence, summaries, episodes, guards, motor_profiles = [record(manifest_path)], [], set(), set(), {}
    checkers, plan_hashes = {}, {}
    for row in sorted(manifest["controls"], key=lambda r: r["kind"]):
        require(set(row) == {"kind", "episode", "guard"}, "Unexpected control manifest fields")
        episode, guard_path = absolute(row["episode"]), absolute(row["guard"])
        require(episode not in episodes and guard_path not in guards, "Reused control episode/guard")
        episodes.add(episode); guards.add(guard_path)
        guard = read(guard_path)
        require(guard.get("status") == "exited" and guard.get("child_exit_code") == 0 and
                guard.get("stop_reason") is None and type(guard.get("model_calls_allowed")) is int and
                guard["model_calls_allowed"] == 0,
                "Control guard did not observe a clean zero-model actual worker exit")
        limits = guard.get("limits", {})
        require(limits.get("admit_available_bytes", 0) >= PARAMETERS["admit_available_bytes"] and
                limits.get("min_available_bytes", 0) >= PARAMETERS["min_available_bytes"] and
                0 < limits.get("max_group_rss_bytes", 0) <= PARAMETERS["max_sdk_group_rss_bytes"] and
                0 <= guard.get("peak_group_rss_bytes", -1) <= limits["max_group_rss_bytes"] and
                0 < guard.get("wall_s", 0) <= limits.get("wall_s", 0) <= PARAMETERS["wall_timeout_s"],
                "Control memory/wall guard evidence is absent or unsafe")
        require((row["kind"] == "contact_ablation") == ("--contact-ablation" in guard["command"]),
                "Only the matched ablation control may filter hand/object contacts")
        require(option(guard["command"], "--number") == str(spec["number"]) and
                absolute(option(guard["command"], "--out")) == episode and
                absolute(option(guard["command"], "--prepared-scene")) == absolute(prepared_directory),
                "Guard command does not bind this clip/episode/prepared scene")
        grasp = prepared_grasp_binding(spec)
        command = guard["command"]
        require((option(command, "--grasp-object-part") if "--grasp-object-part" in command else "base") ==
                grasp["grasp_object_part"], "Guard command selects a different grasp part")
        capabilities = prepared_motor_capabilities(spec)
        require(command.count("--enable-wrist-rotation") == int(capabilities is not None and capabilities["wrist_enabled"]),
                "Guard wrist capability differs from prepared controls")
        parameters = parameters_for(spec["number"], spec)
        for key in ("contact_link", "thumb_contact_link", "solver_profile"):
            flag = "--"+key.replace("_", "-")
            require((option(command, flag) if flag in command else PARAMETERS[key]) == parameters[key],
                    "Guard command selects a different fixed native contact pair")
        v, files = verify_episode(episode, spec, sha(Path(root)/"scripts/arctic_grasp_physx.py"), root=root,
                                 control_kind=row["kind"])
        control_path = v["arguments"].get("control_actions")
        require((absolute(option(command, "--control-actions")) == absolute(control_path))
                if control_path is not None else "--control-actions" not in command,
                "Guard does not bind the exact explicit control file")
        require(v["arguments"].get("prepared_scene") == str(absolute(prepared_directory)), "Control prepared path differs")
        expected = "PASS" if row["kind"] == "positive" else "FAIL"
        require(v["strict_task_outcome"] == expected, "Required control outcome missing: "+row["kind"])
        require(use_clip or v.get("physical_quality", {}).get("status") == expected,
                "Required prospective quality control outcome missing: "+row["kind"])
        require(option(guard["command"], "--mode") == v["mode"] and
                (v["mode"] == "no_action" if row["kind"] == "no_action" else v["mode"] == "close_hand"),
                "Control kind/mode mismatch")
        motor_profiles[row["kind"]] = {k: v["arguments"].get(k) for k in
            ("neutral_preshape", "closure_fraction", "approach_x", "approach_y", "approach_z",
             "approach_duration", "approach_waypoints", "approach_plan", "final_hold_duration")}
        motor_profiles[row["kind"]]["explicit_control_plan_sha256"] = (v["arguments"].get("control_plan") or {}).get("sha256")
        evidence.extend(files+[record(guard_path)])
        checkers[row["kind"]] = v["checker"]
        plan_hashes[row["kind"]] = motor_profiles[row["kind"]]["explicit_control_plan_sha256"]
        summaries.append(dict(kind=row["kind"], outcome=expected,
            physical_quality_outcome=v["physical_quality"]["status"],
            physical_quality_contract_sha256=quality_contract_sha256(),
            verification_sha256=sha(episode/"verification.json"), guard_sha256=sha(guard_path),
            trace_sha256=v["trace_sha256"], trace_file=reported_trace_path(episode,v).name,
            trace_encoding=v.get("trace_encoding","jsonl"), model_calls=0))
    require(not same(motor_profiles["positive"], motor_profiles["wrong_action"]),
            "Wrong-action control must declare a different motor intervention from the positive")
    if use_clip:
        from arctic_use_subaction_b05 import compare_ablation
        comparison = compare_ablation(read(spec["config"]), checkers["positive"], checkers["contact_ablation"],
                                      positive_plan_sha256=plan_hashes["positive"], ablated_plan_sha256=plan_hashes["contact_ablation"])
        require(comparison["status"] == "PASS", "Contact-ablation comparison failed: "+json.dumps(comparison["checks"]))
        summaries.append(dict(kind="contact_ablation_comparison", outcome=comparison["status"], comparison=comparison))
    return summaries, {r["path"]: r for r in evidence}


def contract_digest(contract):
    require("contract_sha256" not in contract, "Contract must not contain its own digest")
    return hashlib.sha256(canonical(contract)).hexdigest()


def broker_environment(job, caller_env=None):
    """Keep broker/local python3 on the caller's stdlib, outside the SDK setup.

    Authentication/proxy values remain in memory and are inherited as provided;
    none are serialized. In particular, never pass Runtime.environment() here:
    its SDK paths can poison the broker's `bash -c python3` local transport.
    """
    result = dict(os.environ if caller_env is None else caller_env)
    for key in BROKER_ENV_REMOVED:
        result.pop(key, None)
    result.update(PYTHONPATH=str(Path(job).resolve()), PYTHONDONTWRITEBYTECODE="1")
    return result


def commands(runtime, job, out, contract_hash, parameters=None, spec=None):
    parameters = parameters_for(412) if parameters is None else parameters
    number = parameters["number"]
    task_filter = f"v2d_clip{number}_authored_use" if number in USE_IDS else f"v2d_clip{number}_authored_grasp"
    require(parameters == parameters_for(number, spec), "Command parameters differ from the frozen bounded protocol")
    grasp = prepared_grasp_binding(spec) if spec is not None else {"grasp_object_part": "base"}
    capabilities = prepared_motor_capabilities(spec) if spec is not None else None
    worker = runtime.command([job/"scripts/arctic_grasp_physx.py", "--mode", "astra", "--number", str(number),
        "--prepared-scene", job/"prepared_scene", "--out", out/"episode", "--planner-spool", out/"spool",
        "--frozen-contract-sha256", contract_hash, "--planner-timeout", "180", "--max-decisions", str(parameters["max_decisions"]),
        "--max-actions", str(parameters["max_actions"]), "--max-sim-seconds", "180", "--contact-link", parameters["contact_link"],
        "--thumb-contact-link", parameters["thumb_contact_link"], "--workspace-limit-m", "1.2",
        "--closure-fraction", "0.9", "--final-hold-duration", "2", "--sdk-shutdown", "fast",
        "--grasp-object-part", grasp["grasp_object_part"], "--solver-profile", parameters["solver_profile"],
        *(["--enable-wrist-rotation"] if capabilities is not None and capabilities["wrist_enabled"] else [])])
    broker = [sys.executable, str(job/"scripts/astra_broker.py"), "--host", "local",
        "--remote-spool", str(out/"spool"), "--work", str(out/"inference"),
        "--reasoning-effort", "medium", "--workers", "1", "--task-filter", task_filter,
        "--prompt-policy", "v1", "--max-requests", str(parameters["max_decisions"]), "--timeout", "170", "--poll", "1",
        "--idle-exit", "300", "--drain-file", str(out/"broker.drain")]
    audit = runtime.command([job/"scripts/audit_arctic_inference.py", "--number", str(number),
        "--events", str(out/"episode/autonomous_events.json"), "--spool", str(out/"spool"),
        "--inference", str(out/"inference"), "--frozen-contract-sha256", contract_hash,
        "--out", str(out/"inference_audit.json")])
    return dict(worker=worker, broker=broker, audit=audit)


def prepare(args, out, runtime, root=ROOT):
    """No processes launched. Raw control payloads stay outside the frozen job."""
    root, out = absolute(root), absolute(out)
    spec, sample, inputs = verify_prepared(args.prepared_scene, root, getattr(args,"number",None))
    profile_path = getattr(args, "profile_policy_input", None)
    public_profile = None
    if profile_path is not None:
        from v2d_profile_handoff import load_public_handoff
        profile_path = absolute(Path(profile_path).expanduser())
        inputs[str(profile_path)] = record(profile_path)
        _, public_profile = load_public_handoff(profile_path, spec["number"], root)
    parameters = parameters_for(spec["number"], spec)
    capabilities, grasp = prepared_motor_capabilities(spec), prepared_grasp_binding(spec)
    controls, control_inputs = verify_controls(args.controls_manifest, args.prepared_scene, spec, root)
    inputs.update(control_inputs)
    manifest_path=(getattr(args,'runtime_files_manifest',None) or os.environ.get('PRB_RUNTIME_FILES_MANIFEST'))
    bound_runtime,runtime_inputs=runtime_file_binding(runtime,manifest_path,
        require_manifest=getattr(args,'require_runtime_file_manifest',False))
    inputs.update(runtime_inputs)
    job = out/"job"
    (job/"scripts").mkdir(parents=True, exist_ok=False)
    for source in sorted((root/"scripts").glob("*.py")):
        require(not source.is_symlink(), "Symlinked executable source")
        shutil.copy2(source, job/"scripts"/source.name)
        inputs[str(source)] = record(source)
    selected_experience = (getattr(args, "experience", None) or
                           os.environ.get("PRB_ISAAC_EXPERIENCE") or root/"scripts/arctic_physics_minimal.kit")
    selected_experience = absolute(Path(selected_experience).expanduser())
    experience_input = record(selected_experience)
    inputs[str(selected_experience)] = experience_input
    shutil.copy2(selected_experience, job/"scripts/arctic_runtime_experience.kit")
    # These read-only inputs are checked again after execution. No raw control
    # reports or expert waypoint files are copied into the model's cwd.
    for name in ("data", "motion_player", "manifests", "reports", "success_check", "persona_robot_bench"):
        require((root/name).is_dir(), "Missing runtime input directory: "+name)
        (job/name).symlink_to(root/name, target_is_directory=True)
    # Registry first-state validation may consult the pinned hand URDF; expose
    # this resource mount only when present, with its exact files frozen below.
    if (root/"examples").is_dir():
        (job/"examples").symlink_to(root/"examples", target_is_directory=True)
        for source in sorted((root/"examples").rglob("*.urdf")):
            inputs[str(source)] = record(source)
    for name in ("success_check", "persona_robot_bench", "motion_player"):
        for source in sorted((root/name).rglob("*.py")):
            inputs[str(source)] = record(source)
    prepared = job/"prepared_scene"
    prepared.mkdir()
    for name in ("scene.json", "initial.usda"):
        shutil.copy2(Path(args.prepared_scene)/name, prepared/name)
    original = read(Path(args.prepared_scene)/"verification.json")
    write(prepared/"verification.json", {k: original[k] for k in
          ("status", "producer_sha256", "model_calls", "scene_sha256", "scene_spec_sha256")})
    profile_metadata = None
    if public_profile is not None:
        # Freeze only public context and the exact query's released identity
        # records. Private criteria, support motion and reference trajectories
        # are never copied to this context adapter.
        manifest_path = root/"manifests"/(sample["dataset"]+".json")
        inputs[str(manifest_path)] = record(manifest_path)
        rows = read(manifest_path)["samples"]
        row = next(row for row in rows if str(row["sample_id"]) == str(sample["sample_id"]))
        binding_root = job/"profile_binding"
        (binding_root/"motion_player").mkdir(parents=True)
        (binding_root/"manifests").mkdir()
        write(binding_root/"motion_player/index.json", {"samples": [sample]})
        write(binding_root/"manifests"/(sample["dataset"]+".json"), {"samples": [row]})
        (job/"profile_policy_input.json").write_bytes(public_profile)
        profile_metadata = {"file": "profile_policy_input.json", "sha256": hashlib.sha256(public_profile).hexdigest(),
            "scope": "Public source context only; task and persona checks remain separate",
            "binding_files": {str(p.relative_to(binding_root)): sha(p) for p in sorted(binding_root.rglob("*.json"))}}
        write(job/"prepared.json", {"profile_handoff": profile_metadata})
        from v2d_profile_handoff import attach_public_handoff
        attach_public_handoff({"clip_id": spec["number"]}, job)
    frozen = {str(p.relative_to(out)): record(p) for p in sorted(job.rglob("*")) if p.is_file() and not p.is_symlink()}
    contract = dict(schema_version="arctic.astra_frozen_trial/3", number=spec["number"],
        created_at_utc=datetime.now(timezone.utc).isoformat(), source_state=source_state(root),
        scope="AUTHORED_MOUNTED_HAND_SKILL_PLANNING_NOT_SOURCE_RECONSTRUCTION",
        source_persona_outcome="NOT_VALIDATED", designed_persona_outcome="N/A",
        source_identity={k: sample[k] for k in ("number", "dataset", "sample_id", "key", "action", "user_id")},
        parameters=parameters, motor_capabilities=capabilities, grasp_binding=grasp,
        physical_quality_contract=QUALITY_CONTRACT,
        action_schema=response_schema(parameters["workspace_limit_m"], motor_capabilities=capabilities), controls=controls,
        runtime=runtime.record(), runtime_file_binding=bound_runtime, input_files=list(inputs.values()), frozen_files=frozen,
        broker_runtime=dict(python=sys.executable, python_version=sys.version.split()[0],
            environment_policy="sanitized caller environment, never SDK Runtime.environment",
            pythonpath_scope="frozen job only; no SDK dependency paths",
            removed_environment_keys=list(BROKER_ENV_REMOVED),
            proxy_and_authentication="inherited in memory; values never serialized"),
        source_hashes={str(p.relative_to(job)): sha(p) for p in sorted((job/"scripts").glob("*.py"))},
        runtime_experience=dict(source=experience_input, frozen_path=str(job/"scripts/arctic_runtime_experience.kit")),
        model_inference=dict(permitted=True, model="gpt-6-astra", reasoning_effort="medium",
                             max_decisions=parameters["max_decisions"], max_actions=parameters["max_actions"],
                             max_sim_seconds=parameters["max_sim_seconds"], planner_timeout=180),
        prepared_scene_sha256=sha(prepared/"initial.usda"), prepared_spec_sha256=sha(prepared/"scene.json"),
        control_manifest_sha256=sha(args.controls_manifest),
        memory_guard_scope="3 GiB cap covers SDK worker process group only; broker/Codex excluded; host floor covers all processes")
    contract["wall_timeout_scope"] = "1500s supervision/drain deadline; bounded emergency process termination may extend shutdown"
    if profile_metadata is not None:
        contract["profile_handoff"] = profile_metadata
    write(out/"contract.json", contract)
    write(out/"commands.json", commands(runtime, job, out, contract_digest(contract), parameters, spec))
    return job, contract, spec


def verify_inputs(out, contract):
    changed = []
    for r in [*contract["input_files"], *contract["frozen_files"].values()]:
        try:
            intact = record(r["path"]) == r
        except (OSError, ValueError):
            intact = False
        if not intact:
            changed.append(r["path"])
    try:
        current = read(Path(out)/"contract.json")
        contract_intact = same(current, contract) and contract_digest(current) == contract_digest(contract)
    except (OSError, ValueError):
        contract_intact = False
    return dict(intact=not changed and contract_intact, contract_intact=contract_intact,
                changed_or_missing_paths=changed)


def invocation_inventory(out):
    """Count retained attempt records separately from accepted policy decisions.

    A broker writes invocation.json before starting Codex. Its presence records
    an attempted invocation, not successful inference or a validated decision.
    Incomplete records and errors remain evidence, including after forced exits.
    """
    records, errors = [], []
    invocation_paths = sorted((Path(out)/"inference").glob("*/invocation.json"))
    for path in invocation_paths:
        try:
            invocation = read(path)
            records.append(dict(**record(path), request_id=invocation.get("request_id"),
                status=invocation.get("status", "INCOMPLETE"), model=invocation.get("model"),
                reasoning_effort=invocation.get("reasoning_effort"),
                completed=invocation.get("status") == "inference_complete"))
        except (OSError, ValueError, TypeError) as exc:
            errors.append(dict(path=str(path), error=type(exc).__name__+": "+str(exc)))
    artifacts = []
    for pattern in ("*/broker-error.json", "*/delivery-error-*.json", "*/events.jsonl", "*/response.json"):
        for path in sorted((Path(out)/"inference").glob(pattern)):
            try:
                artifacts.append(record(path))
            except (OSError, ValueError) as exc:
                errors.append(dict(path=str(path), error=type(exc).__name__+": "+str(exc)))
    return dict(model_invocation_attempts=len(invocation_paths),
        model_invocation_attempts_definition="retained broker invocation.json records; includes failed/incomplete attempts, not just accepted policy decisions",
        attempt_records=records, retained_raw_artifacts=artifacts, inventory_errors=errors,
        absence_of_completed_receipts_does_not_prove_no_model_attempt=True)


def trial_outcome(verification, audit, health, integrity, parameters=None, spec=None):
    number = verification.get("arguments", {}).get("number")
    parameters = parameters_for(number, spec) if parameters is None else parameters
    require(parameters == parameters_for(number, spec), "Reported trial identity/budgets differ from the frozen protocol")
    require(all(verification.get("arguments", {}).get(key) == parameters[key] for key in
                ("max_decisions","max_actions","max_sim_seconds")),
            "Executed worker budget arguments differ from frozen request/action/simulation limits")
    expected = SUPPORTED[number]
    require(audit.get("clip_id") == number and same(audit.get("source_identity"), {
        "clip_id":number,"dataset":expected["dataset"],"sample_id":expected["sample_id"],
        "user_id":expected["user_id"],"semantic_action":expected["action"]}),
        "Task provenance cannot transfer between source IDs")
    require(same(audit.get("budget"), dict(max_decisions=parameters["max_decisions"],
            max_actions=parameters["max_actions"], max_sim_seconds=float(parameters["max_sim_seconds"]))) and
            same(audit.get("motor_capabilities"), prepared_motor_capabilities(spec) if spec is not None else None) and
            audit.get("checker_config_sha256") == checker_goals(ROOT, number)["config_sha256"],
            "Authenticated task budget, capabilities or numeric goals differ from the prepared protocol")
    require(health.get("worker_exit_before_cleanup") == 0 and health.get("worker_exit") == 0 and
            health.get("broker_exit_before_cleanup") == 0 and health.get("broker_exit") == 0 and
            not health.get("broker_drain_timed_out", True) and not health.get("stop_reason") and
            health.get("remaining_owned_groups") == [] and not health.get("cleanup_errors"),
            "Runtime exit/guard/drain/owned-group health failed")
    require(integrity.get("intact") is True, "Frozen/source inputs changed")
    require(verification.get("mode") == "astra" and "error" not in verification and
            verification.get("physical_execution_completed") is True and
            type(verification.get("model_calls")) is int and 1 <= verification["model_calls"] <= parameters["max_decisions"] and
            verification.get("model_calls_definition") == "receipt_validated_policy_decisions_only" and
            verification.get("validated_model_decisions") == verification["model_calls"] and
            verification.get("strict_task_outcome") in {"PASS", "FAIL"}, "Worker did not record the bounded Astra trial")
    require(0 < verification.get("policy_elapsed_sim_seconds", float("inf")) <= 180+1e-6 and
            0 < verification.get("simulation_time_s", float("inf")) <= 181+1e-6,
            "Simulation budget exceeded (180s policy plus initial 1s settle)")
    require(audit.get("status") == "PASS_ARCTIC_INFERENCE_ACTION_PROVENANCE" and
            audit.get("model_calls") == verification["model_calls"] and
            1 <= audit.get("executed_actions", 0) <= parameters["max_actions"],
            "Inference/action provenance or model/action count audit failed")
    quality = verification.get("physical_quality", {})
    require(quality.get("contract_sha256") == quality_contract_sha256() and
            quality.get("status") in {"PASS", "FAIL"} and
            audit.get("physical_quality_contract_sha256") == quality_contract_sha256(),
            "Missing, invalid or unfrozen prospective physical quality outcome")
    if verification.get("autonomous", {}).get("status") == "decision_budget_exhausted":
        return "FAIL"  # No terminal done: the measured outcomes stay on record, but the policy did not finish.
    if number in USE_IDS:  # Declared waiver for review: the pinch quality gate stays a diagnostic here; the subaction contract decides.
        return "PASS" if verification["strict_task_outcome"] == "PASS" else "FAIL"
    return "PASS" if verification["strict_task_outcome"] == quality["status"] == "PASS" else "FAIL"


def finish_processes(tracker, worker, broker, out, report, start):
    """Drain and clean up while the caller still owns the shared GPU lock.

    Defer additional termination signals during bounded cleanup. One failed
    cleanup operation must not skip the other owned sessions or release the
    lock before the final cleanup attempt.
    """
    previous_mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM, signal.SIGINT})
    try:
        if worker is not None:
            report["worker_exit_before_cleanup"] = worker.poll()
            try:
                if worker.poll() is None:
                    plans = {p["pgid"]: p for p in tracker.cleanup_plan()}
                    if plans.get(worker.pid, {}).get("safe"):
                        report["cleanup"].append(terminate_group(worker, grace_s=10))
                report["worker_exit"] = worker.poll()
            except BaseException as exc:
                report["cleanup_errors"].append("SDK cleanup: "+type(exc).__name__+": "+str(exc))
        try:
            (Path(out)/"broker.drain").touch(exist_ok=False)
            if broker is not None:
                deadline = min(start+PARAMETERS["wall_timeout_s"], time.monotonic()+PARAMETERS["broker_drain_timeout_s"])
                while broker.poll() is None and time.monotonic() < deadline:
                    tracker.update()
                    if available() < PARAMETERS["min_available_bytes"]:
                        report["stop_reason"] = report["stop_reason"] or "host_available_below_floor_during_drain"
                        break
                    time.sleep(.25)
                report["broker_exit_before_cleanup"] = broker.poll()
                report["broker_drain_timed_out"] = broker.poll() is None
        except BaseException as exc:
            report["cleanup_errors"].append("Broker drain: "+type(exc).__name__+": "+str(exc))
        for attempt in range(2):
            try:
                result = tracker.cleanup(roots=[p for p in (worker, broker) if p is not None], grace=3)
                report["cleanup"].append(result)
                if not result["remaining"]:
                    break
            except BaseException as exc:
                report["cleanup_errors"].append(f"Owned-session cleanup {attempt+1}: {type(exc).__name__}: {exc}")
        report["broker_exit"] = broker.poll() if broker is not None else None
        report["worker_exit"] = worker.poll() if worker is not None else None
        try:
            report["remaining_owned_groups"] = tracker.cleanup_plan()
        except BaseException as exc:
            report["remaining_owned_groups"] = ["UNVERIFIABLE"]
            report["cleanup_errors"].append("Final process inventory: "+type(exc).__name__+": "+str(exc))
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)


class StopRequested(Exception):
    pass


def request_stop(signum, _frame):
    raise StopRequested("Received signal "+str(signum))


def execute(args):
    out = absolute(args.out.expanduser().absolute())
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    number = getattr(args,"number",412)
    report = dict(status="PREFLIGHT", number=number, model_calls_allowed=PARAMETERS["max_decisions"], model="gpt-6-astra",
        reasoning_effort="medium", worker_exit=None, broker_exit=None, task_outcome="NOT_VALIDATED",
        source_persona_outcome="NOT_VALIDATED", designed_persona_outcome="N/A",
        peak_sdk_group_rss_bytes=0, memory_guard_scope="SDK process group only; excludes broker/Codex",
        simulation_budget_scope="180 policy seconds, plus initial settle; at most 181 total measured seconds",
        min_host_available_bytes=None, stop_reason=None, cleanup=[], cleanup_errors=[])
    contract = job = worker = broker = tracker = None
    code = 1
    try:
        environment = dict(os.environ)
        # Force the shared model/Isaac lock even when an old component default
        # points elsewhere. Runtime overrides remain available via PRB_*.
        environment.setdefault("PRB_ISAAC_LOCK", f"/tmp/prb-model-gpu-{os.getuid()}-{environment.get('PRB_GPU_INDEX', '0')}.lock")
        report["failure_stage"] = "control_and_input_preflight"
        runtime = resolve_runtime(ROOT, environment)
        job, contract, spec = prepare(args, out, runtime)
        report["number"] = spec["number"]
        command = commands(runtime, job, out, contract_digest(contract), contract["parameters"], spec)
        if args.prepare_only:
            report["status"] = "PREPARED_NOT_EXECUTED"
            report["model_calls_allowed"] = 0
            code = 0
        else:
            env = runtime.environment(job, environment)
            env.pop("PRB_ISAAC_LOCK_HELD", None)
            env.update(PRB_ISAAC_LOCK=str(runtime.lock_path),
                       PRB_ISAAC_EXPERIENCE=contract["runtime_experience"]["frozen_path"],
                       OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
            broker_env = broker_environment(job, environment)
            # Model cwd contains only its inference artifacts; never control plans.
            (out/"inference").mkdir()
            (out/"spool").mkdir()
            tracker = OwnedGroups()
            tracker.enable_subreaper()
            with shared_lock(runtime):
                report["failure_stage"] = "memory_admission"
                require(available() >= PARAMETERS["admit_available_bytes"], "Insufficient memory for safe SDK admission")
                require(verify_inputs(out, contract)["intact"], "Inputs changed before launch")
                with (out/"broker.log").open("x") as blog, (out/"physics.log").open("x") as wlog:
                    try:
                        report["failure_stage"] = "broker_startup"
                        broker = subprocess.Popen(command["broker"], cwd=out/"inference", env=broker_env,
                            stdout=blog, stderr=subprocess.STDOUT, start_new_session=True)
                        tracker.register(broker, "broker")
                        time.sleep(.5); tracker.update()
                        require(broker.poll() is None, "Broker exited during startup")
                        require(available() >= PARAMETERS["admit_available_bytes"], "Insufficient memory after broker startup")
                        require(verify_inputs(out, contract)["intact"], "Runtime/source changed before worker launch")
                        worker = subprocess.Popen(command["worker"], cwd=job, env=dict(env, PRB_ISAAC_LOCK_HELD="1"),
                            stdout=wlog, stderr=subprocess.STDOUT, start_new_session=True)
                        tracker.register(worker, "sdk_worker")
                        report["status"] = "RUNNING"
                        report["failure_stage"] = "runtime_supervision"
                        while worker.poll() is None:
                            snapshot = tracker.update()
                            free, rss = available(), group_rss(worker.pid, snapshot)
                            report["peak_sdk_group_rss_bytes"] = max(report["peak_sdk_group_rss_bytes"], rss)
                            report["min_host_available_bytes"] = min(report["min_host_available_bytes"] or free, free)
                            reason = guard_reason(free, rss, time.monotonic()-start)
                            if reason:
                                report["stop_reason"] = reason
                                break
                            if broker.poll() is not None and broker.returncode != 0:
                                report["stop_reason"] = "broker_failed_during_worker"
                                break
                            time.sleep(.25)
                    finally:
                        finish_processes(tracker, worker, broker, out, report, start)
                # Keep lock until all owned session cleanup is complete.
            report["failure_stage"] = "worker_checker_verification"
            verification, _ = verify_episode(out/"episode", spec,
                    contract["frozen_files"]["job/scripts/arctic_grasp_physx.py"]["sha256"], control=False, root=ROOT)
            report["worker_checker_outcome"] = verification["strict_task_outcome"]
            report["worker_quality_outcome"] = verification.get("physical_quality", {}).get("status")
            report["policy_status"] = verification.get("autonomous", {}).get("status")
            audit_timeout = min(90., PARAMETERS["wall_timeout_s"]-(time.monotonic()-start))
            require(audit_timeout > 0, "No parent wall budget remains for inference audit")
            report["failure_stage"] = "inference_provenance_audit"
            require(verify_inputs(out, contract)["intact"], "Runtime/source changed before inference-audit launch")
            with (out/"inference_audit.log").open("x") as log:
                completed = subprocess.run(command["audit"], cwd=job, env=env,
                    stdout=log, stderr=subprocess.STDOUT, timeout=audit_timeout, check=False)
            report["inference_audit_exit"] = completed.returncode
            audit = read(out/"inference_audit.json")
            require(completed.returncode == 0 and audit.get("status") == "PASS_ARCTIC_INFERENCE_ACTION_PROVENANCE",
                    "Inference/action provenance audit failed")
            report["inference_audit_sha256"] = sha(out/"inference_audit.json")
            attempts = invocation_inventory(out)
            require(attempts["model_invocation_attempts"] == audit.get("model_calls") and not attempts["inventory_errors"],
                    "Successful inference audit does not match retained invocation attempts")
            report["failure_stage"] = "combined_runtime_freeze_and_task_gates"
            report["task_outcome"] = trial_outcome(verification, audit, report, verify_inputs(out, contract), contract["parameters"], spec)
            report["status"] = "EXECUTED_AUTHORED_TASK_"+report["task_outcome"]
            report["failure_stage"] = None
            code = 0  # A genuine, audited task FAIL is a completed trial, not a transport error.
    except BaseException as exc:
        report["status"] = "INTERRUPTED" if isinstance(exc, (StopRequested, KeyboardInterrupt)) else "EXECUTION_FAILED"
        report["error"] = type(exc).__name__+": "+str(exc)
        report["traceback"] = traceback.format_exc()
    finally:
        report.update(invocation_inventory(out))
        verification_path = out/"episode/verification.json"
        if verification_path.is_file():
            try:
                partial = read(verification_path)
                report["worker_receipt_validated_policy_decisions"] = partial.get("validated_model_decisions")
                report["worker_model_calls_definition"] = partial.get("model_calls_definition")
                report["worker_report_sha256"] = sha(verification_path)
                if "error" in partial or partial.get("physical_execution_completed") is not True:
                    report["worker_error"] = partial.get("error")
                    report["incomplete_worker_trace_evidence"] = incomplete_worker_trace_evidence(out/"episode")
                report["worker_trace"] = record(reported_trace_path(out/"episode", partial))
            except (OSError, ValueError, TypeError) as exc:
                report["worker_report_read_error"] = type(exc).__name__+": "+str(exc)
        if report["model_invocation_attempts"] > PARAMETERS["max_decisions"] or report["inventory_errors"]:
            report["status"], report["task_outcome"], code = "INVALID_MODEL_ATTEMPT_INVENTORY", "NOT_VALIDATED", 1
        if contract is not None:
            report["input_integrity"] = verify_inputs(out, contract)
            if not report["input_integrity"]["intact"]:
                report["status"], report["task_outcome"], code = "INVALID_INPUT_MUTATION", "NOT_VALIDATED", 1
        report.update(wall_seconds=time.monotonic()-start, launcher_exit=code,
                      finished_at_utc=datetime.now(timezone.utc).isoformat())
        write(out/"execution.json", report)
    print(json.dumps({k: report[k] for k in ("status", "task_outcome", "launcher_exit")}))
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--number", type=int, choices=sorted(CANDIDATES), default=412)
    for name in ("prepared-scene", "controls-manifest", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true", help="Validate/freeze only; never start SDK, broker or model")
    parser.add_argument("--experience", type=Path, help="Explicit Kit experience to freeze; defaults to PRB_ISAAC_EXPERIENCE or the minimal physics experience")
    parser.add_argument("--runtime-files-manifest", type=Path,
                        help="File/hash-only bootstrap closure; defaults to PRB_RUNTIME_FILES_MANIFEST")
    parser.add_argument("--require-runtime-file-manifest", action="store_true",
                        help="Require explicit declared bootstrap closure for this custom runtime")
    parser.add_argument("--profile-policy-input", type=Path,
                        help="Optional public V2D source-profile policy_input.json; private criteria are rejected")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    return execute(args)


if __name__ == "__main__":
    raise SystemExit(main())
