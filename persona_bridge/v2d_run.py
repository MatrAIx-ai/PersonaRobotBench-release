"""Source profile -> existing Astra skills -> measured Isaac checkers.

This adapter orchestrates the released runtime; it does not redefine task goals,
replace physics with reference replay, or count an authored A/B preference as
a dataset-persona result. Unknown/unavailable checks retain JSON null.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CONTACT_IDS = (116, 196, 177, 197, 601, 602, 611, 612, 613, 614,
               603, 604, 615, 616, 617, 618, 119)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def outcome(value):
    return {"PASS": True, "FAIL": False}.get(value)


def joint(task, persona):
    if task is False or persona is False:
        return False
    return True if task is True and persona is True else None


def task_verdict(checker, strict):
    """Missing/ineligible measurements cannot become evaluated failures."""
    native = strict.get("results", {}).get("execution", {})
    states = [checker["original_uploaded_checker"].get("outcome"),
              checker["release_object_state_checker"].get("outcome"), native.get("status")]
    if (not strict.get("session_complete") or not native.get("complete")
            or native.get("benchmark_eligible") is not True
            or any(s not in ("PASS", "FAIL") for s in states)):
        raise ValueError("Task checker is incomplete/ineligible; not a valid success-rate trial")
    return all(s == "PASS" for s in states)


def summary(task=None, persona=None, physical=None, *, valid=False):
    return dict(task_success=task, persona_success=persona, physical_quality=physical,
                valid_executions=int(valid),
                personalized_goal_state_success=joint(task, persona),
                metrics=dict(valid_executions=int(valid),
                    successful_task_executions=int(valid and task is True),
                    valid_persona_executions=int(valid and persona is not None),
                    successful_persona_executions=int(valid and task is True and persona is True),
                    task_success_rate_percent=(100.0 if task else 0.0) if valid else None,
                    persona_success_rate_percent=(100.0 if task and persona else 0.0)
                        if valid and persona is not None else None))


def freeze_criteria(path, handoff, scene, destination):
    """Reuse an explicitly supplied, pre-existing source criterion unchanged.

    A scene-bound audit and support-only calibration are mandatory. These are
    declared robot-transfer proxies, not evidence of semantic/style identity.
    """
    c = read(path)
    if c.get("schema") != "v2d_persona_criteria.v2" or c.get("status") != "FROZEN":
        raise ValueError("Expected a frozen v2 source-persona criterion")
    if c["binding"] != handoff["binding"]:
        raise ValueError("Persona criterion belongs to a different source record")
    if c.get("handoff_sha256"):
        raise ValueError("Handoff-hash-bound criteria require their original public handoff adapter")
    admissible = {s["support_id"]: s["semantic_action"] for s in handoff["support"]}
    summaries = []
    import statistics
    for rule in c["constraints"]:
        evidence = rule.get("evidence", [])
        if len(evidence) < 2 or len({e["sample_id"] for e in evidence}) != len(evidence) or any(
                e["sample_id"] not in admissible or e["action"] != admissible[e["sample_id"]]
                or e["action"] == handoff["semantic_action"] for e in evidence):
            raise ValueError("Criterion uses absent or held-out-action support")
        if rule.get("timing") != "whole episode" or rule.get("side") not in ("left", "right"):
            raise ValueError("Criterion is not compatible with the contact measurement route")
        if not (0 < rule["neutral_value"] and rule["minimum"] <= rule["maximum"]):
            raise ValueError("Invalid frozen criterion interval")
        summaries.append(dict(feature=rule["feature"],
            ratio_to_other_performers_median=statistics.median(e["ratio"] for e in evidence),
            independent_recordings=len(evidence)))
    audit = read(Path(path).parent / "final_evidence_audit.json")
    if audit["scene_sha256"] != sha(scene / "initial.usda"):
        raise ValueError("Source criterion was calibrated on a different scene")
    if audit.get("scene_json_sha256") != sha(scene / "scene.json"):
        raise ValueError("Source criterion scene configuration changed")
    shutil.copy2(path, destination)
    destination.chmod(0o600)
    return c, summaries


def _call(command, cwd, env, log, timeout, *, start_marker=None, queue_timeout=None, cleanup_grace_s=2.):
    """Bound a child, optionally separating queue wait from active execution.

    A fresh marker must be created only after native lock admission. Marker
    calls retain phase timing beside the log as ``<log stem>.timing.json``.
    Other callers keep the original single-deadline behavior.
    """
    from astra_process import terminate_group
    if start_marker is None:
        if queue_timeout is not None:
            raise ValueError("A queue timeout requires a native start marker")
        with Path(log).open("x") as stream:
            proc = subprocess.Popen(list(map(str, command)), cwd=cwd, env=env,
                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = proc.wait(timeout=timeout)
            finally:
                if proc.poll() is None:
                    terminate_group(proc)
        if code:
            raise RuntimeError(f"Command exited {code}; see {log}")
        return
    if queue_timeout is None:
        queue_timeout = env.get("PRB_GPU_QUEUE_TIMEOUT_S", 6 * 60 * 60)
    for label, value in (("active", timeout), ("queue", queue_timeout)):
        if isinstance(value, bool) or not math.isfinite(float(value)) or float(value) <= 0:
            raise ValueError(f"The {label} timeout must be finite and positive")
    timeout, queue_timeout = float(timeout), float(queue_timeout)
    marker = Path(start_marker)
    if not marker.is_absolute():
        marker = Path(cwd).resolve() / marker
    if os.path.lexists(marker):
        raise FileExistsError(f"Native start marker already exists: {marker}")
    timing_path = Path(log).with_suffix(".timing.json")
    if timing_path.exists():
        raise FileExistsError(f"Launch timing already exists: {timing_path}")
    command = list(map(str, command))
    start, active_start, proc = time.monotonic(), None, None
    timing = dict(status="WAITING_FOR_START", start_marker=str(marker), marker_observed=False,
        queue_timeout_s=queue_timeout, active_timeout_s=timeout, launched_at_unix_s=time.time())
    import signal
    def interrupted(signum, _frame):
        raise KeyboardInterrupt(f"Native launch supervisor received signal {signum}")
    handlers = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        with Path(log).open("x") as stream:
            write(timing_path, timing)
            proc = subprocess.Popen(command, cwd=cwd, env=env,
                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            timing["pid"] = proc.pid
            write(timing_path, timing)
            while True:
                now = time.monotonic()
                if active_start is None and os.path.lexists(marker):
                    if marker.is_symlink() or not marker.is_file():
                        raise ValueError(f"Native start marker is not a regular new file: {marker}")
                    active_start = now
                    timing.update(status="ACTIVE", marker_observed=True,
                        marker_observed_at_unix_s=time.time(), queue_elapsed_s=now - start)
                    write(timing_path, timing)
                code = proc.poll()
                if code is not None:
                    if code:
                        timing["status"] = "CHILD_FAILED"
                        raise RuntimeError(f"Command exited {code}; see {log}")
                    if active_start is None:
                        timing["status"] = "MISSING_START_MARKER"
                        raise RuntimeError(f"Command exited without native start marker; see {log}")
                    timing["status"] = "COMPLETED"
                    break
                bound = queue_timeout if active_start is None else timeout
                elapsed = now - (start if active_start is None else active_start)
                if elapsed >= bound:
                    phase = "queue" if active_start is None else "active"
                    timing["status"] = phase.upper() + "_TIMEOUT"
                    exc = subprocess.TimeoutExpired(command, bound)
                    if hasattr(exc, "add_note"):
                        exc.add_note(f"Native {phase} timeout; see {timing_path}")
                    else:  # Python 3.10 supervisors do not expose PEP 678.
                        exc.native_timeout_phase = phase
                    raise exc
                time.sleep(min(.05, bound - elapsed))
    except BaseException as exc:
        if timing["status"] in ("WAITING_FOR_START", "ACTIVE"):
            timing["status"] = "LAUNCH_ERROR"
        timing["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        ended = time.monotonic()
        try:
            if proc is not None:
                # Also stop a descendant that outlives a failed wrapper.
                timing["cleanup"] = terminate_group(proc, grace_s=cleanup_grace_s)
        finally:
            try:
                timing.update(returncode=proc.returncode if proc is not None else None,
                    queue_elapsed_s=(ended if active_start is None else active_start) - start,
                    active_elapsed_s=None if active_start is None else ended - active_start,
                    process_elapsed_s=ended - start, total_elapsed_s=time.monotonic() - start)
                write(timing_path, timing)
            finally:
                for sig, handler in handlers.items():
                    signal.signal(sig, handler)


def native_execution_not_started(native_out):
    """Only assert no execution when neither physics nor inference left evidence."""
    native_out = Path(native_out)
    if any(os.path.lexists(native_out / name) for name in ("physics.log", "broker.log", "episode")):
        return False
    if (list((native_out / "spool").glob("*/requests/*.json"))
            or list((native_out / "inference").glob("*/invocation.json"))):
        return False
    execution = native_out / "execution.json"
    if execution.exists():
        try:
            report = read(execution)
        except (OSError, ValueError):
            return False
        if (not isinstance(report, dict) or report.get("driver_exit") is not None
                or report.get("broker_exit") is not None):
            return False
    return True


class InferenceTransportFailure(RuntimeError):
    def __init__(self, evidence):
        super().__init__(evidence["reason"])
        self.evidence = evidence


def provider_transport_failure(job):
    """Read saved transport evidence; never retry a call or print provider bodies."""
    for path in sorted(Path(job).glob("inference/*/provider-http.json")):
        invocation_path = path.parent / "invocation.json"
        try:
            http = read(path)
            invocation = read(invocation_path) if invocation_path.is_file() else {}
        except (OSError, ValueError):
            # Corrupt evidence cannot establish a provider outage. Keep the
            # existing execution error instead of fabricating an HTTP cause.
            continue
        if http.get("status") != "failed" or not invocation_path.is_file():
            continue
        if invocation.get("backend") != "api" or invocation.get("status") != "failed":
            continue
        code = http.get("status_code")
        if type(code) is int and 400 <= code <= 599:
            reason = f"API HTTP {code}: provider transport failed before a completed model response"
        else:
            reason = "API transport failed before a completed model response"
        return dict(stage="inference", classification="API_TRANSPORT_FAILURE", reason=reason,
                    http_status=code if type(code) is int else None,
                    request_id=invocation.get("request_id"), model=invocation.get("model"),
                    provider_http=str(path), provider_http_sha256=sha(path),
                    invocation=str(invocation_path), invocation_sha256=sha(invocation_path),
                    valid_execution=False)
    return None


def score_contact_episode(runtime, job, out, recording, timeout):
    """Stop on a recorded API outage before missing action files hide its cause."""
    failure = provider_transport_failure(job)
    if failure is not None:
        raise InferenceTransportFailure(failure)
    for script in ("score_contact_astra.py", "score_autonomous_astra.py"):
        _call(runtime.command([job / "scripts" / script, "--recording", recording]), job,
              runtime.environment(job), out / (script + ".log"), timeout)


def execute(runtime, job, out, driver, broker, timeout):
    """Use the same frozen spool/broker protocol as the released B09 runner."""
    from astra_process import terminate_group
    state = dict(status="WAITING_GPU_LOCK", driver_exit=None, broker_exit=None)
    write(out / "execution.json", state)
    b = d = None
    with runtime.lock(), (out / "broker.log").open("x") as bl, (out / "physics.log").open("x") as dl:
        start = time.monotonic()
        try:
            env = runtime.environment(job)
            b = subprocess.Popen(broker, cwd=job, env=env, stdout=bl,
                stderr=subprocess.STDOUT, start_new_session=True)
            d = subprocess.Popen(driver, cwd=job, env=env, stdout=dl,
                stderr=subprocess.STDOUT, start_new_session=True)
            state.update(status="RUNNING", owned_pids=[b.pid, d.pid])
            write(out / "execution.json", state)
            while d.poll() is None:
                elapsed = time.monotonic() - start
                if elapsed > timeout:
                    raise TimeoutError("Bounded V2D episode timeout")
                if b.poll() not in (None, 0):
                    raise RuntimeError("Astra broker exited; see broker.log")
                if elapsed > 300 and not list(job.glob("spool/*/requests/*.json")):
                    raise TimeoutError("Isaac startup produced no model request in 300 seconds")
                time.sleep(1)
        finally:
            if d is not None and d.poll() is None:
                state["driver_cleanup"] = terminate_group(d)
            (job / "broker.drain").touch()
            if b is not None:
                try:
                    b.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    state["broker_cleanup"] = terminate_group(b)
            state.update(status="ENDED", owned_pids=[], elapsed_s=time.monotonic() - start,
                driver_exit=d.returncode if d else None, broker_exit=b.returncode if b else None)
            write(out / "execution.json", state)
    if state["driver_exit"] != 0 or state["broker_exit"] != 0:
        raise RuntimeError("Runtime/inference failed; see execution.json and logs")
    return state


def contact_driver_arguments(prepared, clip_id, persona):
    """Launch the prepared native driver with its explicit operating options."""
    arguments = ["scripts/" + prepared["driver"], "--tag", "episode", "--scene", prepared["scene"],
                 "--persona", persona, "--planner-spool", "spool", "--stress", "none",
                 *prepared.get("driver_options", [])]
    if clip_id != 119:
        arguments += ["--number", str(clip_id)]
    return arguments


def check_contact_driver_report(recording):
    """Surface the original driver error before a checker reads partial output."""
    path = recording / "verification.json"
    if path.is_file():
        error = read(path).get("error")
        if error:
            detail = str(error).strip().splitlines()[-1]
            raise RuntimeError(f"Contact driver failed before scoring: {detail}; see {path}")


def run(args):
    sys.path.insert(0, str(ROOT / "scripts"))
    out = Path(args.output).resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use a fresh output directory; previous runs are immutable")
    out.mkdir(parents=True, exist_ok=True)
    report = dict(subtask="v2d", clip_id=args.clip_id, status="BLOCKED",
        execution_status="NOT_RUN", evidence={}, **summary())
    try:
        route = None
        if args.clip_id not in CONTACT_IDS:
            from . import v2d_components_run
            entries = read(ROOT / 'motion_player/index.json')['samples']
            entry = next((row for row in entries if row['number'] == args.clip_id), None)
            if entry is None:
                raise ValueError('Clip is absent from the canonical V2D source index')
            if entry['dataset'] == 'arctic':
                from . import v2d_arctic_run
                route = v2d_arctic_run
            elif entry['dataset'] == 'gait3d' and 49 <= args.clip_id <= 98:
                from . import v2d_gait_run
                route = v2d_gait_run
            elif entry['dataset'] == 'gait3d' or (entry['dataset'] == 'ntu120' and
                    args.clip_id in (*range(637, 673), *range(697, 701))):
                from . import v2d_native_run
                route = v2d_native_run
            elif (args.clip_id in v2d_components_run.registered_ids()
                    or v2d_components_run.qualified_drawer_opt_in(args.clip_id, getattr(args,'controls_manifest',None))
                    or v2d_components_run.qualified_potato_template_opt_in(args.clip_id, getattr(args,'controls_manifest',None))
                    or v2d_components_run.qualified_cucumber_template_opt_in(args.clip_id, getattr(args,'controls_manifest',None))
                    or v2d_components_run.qualified_tap_opt_in(args.clip_id, getattr(args,'controls_manifest',None))
                    or v2d_components_run.qualified_cupboard_opt_in(args.clip_id, getattr(args,'controls_manifest',None))
                    or v2d_components_run.qualified_cupboard_close_opt_in(args.clip_id,getattr(args,'controls_manifest',None))
                    or v2d_components_run.qualified_fridge_close_opt_in(args.clip_id,getattr(args,'controls_manifest',None))):
                route = v2d_components_run
            elif entry['dataset'] in ('wlasl', 'autsl'):  # v2d_registry.SIGN_DATASETS
                if not getattr(args, 'contract', None):
                    from .v2d_registry import choose_sign_contract, sign_contracts
                    source = next(row for row in read(ROOT / f"manifests/{entry['dataset']}.json")['samples']
                                  if str(row['sample_id']) == str(entry['sample_id']))
                    args.contract = choose_sign_contract(entry, source, sign_contracts(ROOT))
                if args.contract is None:
                    raise ValueError('No source-specific WLASL humanoid contract; supply --contract for this signer/sign/variation'
                                     if entry['dataset'] == 'wlasl' else
                                     'No source-specific AUTSL humanoid contract; supply --contract for this signer/sign')
                from . import v2d_sign_run
                route = v2d_sign_run
            else:
                raise ValueError("No unified source-bound adapter registered for this clip yet. "
                    "For a supported WLASL G1 sign, supply its explicit --contract. "
                    "Other native runners/replays still need a profile/checker adapter.")
        from .v2d_backend import settings, broker_arguments
        backend_config = settings(args, require_credentials=not getattr(args, "prepare_only", False))
        if getattr(args, "seed", None) is not None:
            raise ValueError("Released contact reset is unseeded; seed support is not implemented")
        if route is None and getattr(args, "implementation", "current") != "current":
            raise ValueError("The contact route uses its released implementation, not B05 components")
        if (out / "protocol.json").exists() or (out / "job").exists():
            raise ValueError("Use a fresh output directory; previous runs are immutable")
        from components_runtime import resolve_runtime, source_state
        from prepare_autonomous_astra import prepare_autonomous
        from v2d_profile_handoff import load_public_handoff
        env = dict(os.environ)
        if args.runtime_root:
            env["PRB_RUNTIME_ROOT"] = str(args.runtime_root)
        runtime = resolve_runtime(ROOT, env)
        handoff_path = args.profile_handoff
        if handoff_path is None:
            from build_v2d_handoff import main as build
            staging = Path(args.staging_root or ROOT).resolve()
            # The CLI prepares profiles using released data on disk. No invented
            # metadata or inference on the query demonstration enters the context.
            build(["--pilot-root", str(ROOT), "--staging-root", str(staging),
                "--source-root", str(staging), "--clip-ids", str(args.clip_id),
                "--output-dir", str(out / "handoff")])
            handoff_path = out / f"handoff/clip_{args.clip_id}/policy_input.json"
        public, _ = load_public_handoff(handoff_path, args.clip_id, ROOT)
        if route is not None:
            write(out / "public_context.json", public)
            return route.run(args, out / "public_context.json", runtime, out)
        report["source_binding"] = public["binding"]
        rows = read(ROOT / "motion_player/interaction/release_index.json")["rows"]
        row = next(r for r in rows if r["number"] == args.clip_id)
        scene = ROOT / row["scene"]
        private = None
        if args.source_persona_criteria:
            private, support = freeze_criteria(Path(args.source_persona_criteria), public, scene,
                out / "source_criteria.private.json")
            public["personalized_instruction"] += (
                "\nMeasured from this user's independent recordings of other actions: "
                + json.dumps(support) + ". Apply these proportions only where the task allows.")
        write(out / "public_context.json", public)
        job = out / "job"
        prepared = prepare_autonomous(args.clip_id, job, link_resources=True,
            profile_handoff=out / "public_context.json")
        for name in ("astra_broker.py", "astra_process.py", "astra_prompt.py", "astra_capabilities.py", "astra_provider.py"):
            shutil.copy2(ROOT / "scripts" / name, job / "scripts" / name)
        prepared["source_files"] = {str(p.relative_to(job)): sha(p)
            for base in (job / "scripts", job / "score_helpers") for p in sorted(base.glob("*.py"))}
        write(job / "prepared.json", prepared)
        driver_args = contact_driver_arguments(prepared, args.clip_id, args.authored_persona)
        driver = runtime.command(driver_args)
        broker = [str(runtime.python), "scripts/astra_broker.py", "--host", "local",
            "--remote-spool", "spool", "--work", "inference", "--reasoning-effort", backend_config["reasoning_effort"],
            "--workers", "1", "--task-filter", f"v2d_clip{args.clip_id}_autonomous",
            "--prompt-policy", "v1", "--max-requests", str(prepared.get("max_model_requests", 20)),
            "--drain-file", "broker.drain", *broker_arguments(args)]
        assets = {str(p.relative_to(ROOT)): sha(p) for p in scene.rglob("*") if p.is_file()}
        protocol = dict(source=prepared, git=source_state(ROOT), model=backend_config["model"],
            reasoning_effort=backend_config["reasoning_effort"], backend=backend_config["backend"], provider_configuration=backend_config, seed=None,
            runtime=runtime.record(), driver_command=driver, broker_command=broker,
            scene_assets=assets, handoff_sha256=sha(out / "public_context.json"),
            source_criteria_sha256=sha(out / "source_criteria.private.json") if private else None,
            source_persona_scope="Independent support-motion proxy" if private else "NOT_EVALUATED",
            authored_persona=args.authored_persona, source_binding=public["binding"],
            embodiment="Released fixed-base Unitree G1 contact fixture; not free locomotion",
            observation="privileged measured physics state", policy="unordered reusable physical skills")
        write(out / "protocol.json", protocol)
        write(out / "scene_manifest.json", [dict(path=k, sha256=v) for k, v in assets.items()])
        report["evidence"].update(protocol=str(out / "protocol.json"), public_context=str(out / "public_context.json"))
        if args.prepare_only:
            report.update(status="PREPARED", execution_status="NOT_RUN")
            return report
        report["execution_status"] = "STARTED"
        recording = job / prepared.get("output_root", "outputs/contact_transfer") / "episode"
        try:
            execute(runtime, job, out, driver, broker, args.timeout)
        finally:
            # Some archived drivers exit zero after saving an exception. Keep
            # that actual failure visible rather than masking it with a missing
            # scene/measurement error in the generic checker.
            check_contact_driver_report(recording)
        if not all(sha(job / k) == v for k, v in prepared["source_files"].items()) or not all(
                sha(ROOT / k) == v for k, v in assets.items()):
            raise ValueError("Frozen source/scene changed during execution")
        for script in ("score_contact_astra.py", "score_autonomous_astra.py"):
            _call(runtime.command([job / "scripts" / script, "--recording", recording]), job,
                runtime.environment(job), out / (script + ".log"), args.timeout)
        for name, target in (("source", job), ("physics", recording), ("spool", job / "spool"),
                             ("inference", job / "inference")):
            (out / name).symlink_to(os.path.relpath(target, out), target_is_directory=True)
        calls = len(list((job / "inference").glob("*/invocation.json")))
        write(out / "manifest.json", dict(clip=args.clip_id, model_calls=calls, source=prepared))
        # Jar's legacy report does not emit the JSON hash; retain a prelaunch-bound
        # scene manifest for the existing independent audit.
        for request in job.glob("spool/*/requests/*.json"):
            if read(request)["task"].get("profile_memory_context") != public:
                raise ValueError("Actual model request did not receive the frozen source profile")
        checker = read(recording / "checker_results.json")
        autonomy = read(recording / "autonomy_persona_results.json")
        # Execute original pytest success rules as well as object-state scoring.
        original = recording / "original_checker_report.json"
        with (out / "original_checker.log").open("x") as log:
            check = subprocess.run(runtime.command(["-m", "pytest", "success_check/rules", "--config",
                recording / "checker_config.json", "--measurements", recording / "checker_measurements.json",
                "--mode", "strict", "--success-report", original, "-q", "-p", "no:cacheprovider"]),
                cwd=ROOT, env=runtime.environment(job), stdout=log, stderr=subprocess.STDOUT, timeout=180)
        if check.returncode not in (0, 1) or not read(original).get("session_complete"):
            raise ValueError("Original task checker did not complete")
        from audit_autonomous_astra import audit
        integrity = audit(out, ROOT, require_video=False)
        write(out / "execution_integrity.json", integrity)
        task = task_verdict(checker, read(original))
        physical = outcome(autonomy["physical_quality"]["outcome"])
        persona_score = dict(status="NOT_EVALUATED", reason="No frozen source-persona criterion supplied")
        if private:
            from v2d_persona_contract import score_contact
            persona_score = score_contact(private, recording, scene, task)
        write(out / "source_persona_score.json", persona_score)
        persona = outcome(persona_score["status"])
        # A complete measurable persona check with a failed task is a failed
        # joint persona execution, not an omitted denominator.
        checks = persona_score.get("checks", [])
        if private and checks and all(c["status"] in ("PASS", "FAIL") for c in checks):
            persona = bool(task and all(c["status"] == "PASS" for c in checks))
        report.update(summary(task, persona, physical, valid=True))
        report["metrics"].update(model_calls=calls, authored_persona=autonomy["persona"],
            source_persona=persona_score, task_checkers=checker, physical_checker=autonomy["physical_quality"],
            benchmark_claim="Single unseeded pipeline smoke; not a research success-rate estimate")
        report.update(status="COMPLETED", execution_status="EXECUTED")
        report["evidence"].update(recording=str(recording), source_persona_score=str(out / "source_persona_score.json"))
        if args.render:
            with runtime.lock():
                _call(runtime.command([job / "scripts/render_contact_astra.py", "--job-root", job,
                    "--tag", "episode", "--output-root", prepared.get("output_root", "outputs/contact_transfer"),
                    "--frames", "8", "--video-fps", "6", "--render-dir", out / "replay",
                    "--renderer", "PathTracing", "--width", "1280", "--height", "960",
                    "--samples-per-pixel", "64", "--rt-subframes", "4"]),
                    job, runtime.environment(job), out / "render.log", args.timeout)
            from b09_verify import media
            media(out / "replay", recording / "trace.json", recording / "verification.json")
            integrity = audit(out, ROOT, out / "replay/video_audit.json")
            write(out / "final_evidence_audit.json", integrity)
            report["evidence"]["replay"] = str(out / "replay/replay.mp4")
    except Exception as exc:
        import traceback
        (out / "failure.log").write_text(traceback.format_exc())
        provider_issue = (exc.evidence if isinstance(exc, InferenceTransportFailure)
                          else provider_transport_failure(out / "job")) if not report.get("valid_executions") else None
        if provider_issue is not None:
            write(out / "inference_failure.json", provider_issue)
            report.update(failure_stage="inference", execution_status="ERROR")
            report["evidence"]["inference_failure"] = str(out / "inference_failure.json")
            report["metrics"]["model_calls"] = len(list((out / "job/inference").glob("*/invocation.json")))
        report.update(status=("PARTIAL_REPLAY" if report.get("valid_executions") else
            "BLOCKED" if provider_issue is not None or report["execution_status"] == "NOT_RUN" else "ERROR"),
            failure_reason=provider_issue["reason"] if provider_issue else f"{type(exc).__name__}: {exc}")
        report["evidence"]["failure_log"] = str(out / "failure.log")
    return report
