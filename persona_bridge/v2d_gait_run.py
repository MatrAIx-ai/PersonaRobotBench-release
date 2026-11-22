"""Source-bound adapter for the existing B10 fixed-pelvis stepping harness.

The native driver, gait task checker and frozen history criterion are unchanged.
Only its existing identity/history actor projection is supplied to the actor;
the complete unified handoff is retained as provenance, not injected prose.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import traceback

from .v2d_run import read, sha, summary, write

ROOT = Path(__file__).resolve().parents[1]
RULE = "reports/gait3d_source_persona_rule.json"
CALIBRATION = "reports/gait3d_b10_source_persona_calibration.json"
ASSETS = "data/isaac/gait3d_b10_stepping/assets/G1"
SCOPE = "Existing G1 stepping_in_place task on a fixed-pelvis harness; no free walking, balance or source-scene fidelity claim"
PERSONA_SCOPE = "Frozen same-user-history gait consistency proxy; weak held-out discrimination, not identity proof; no source cadence"
ACTOR_SCOPE = "Native source_user identity and actor_profile history targets only; unified handoff prose is not injected"
SOURCES = (
    "scripts/components_gait.py", "scripts/components_gait_run.py", "scripts/components_gait_render.py",
    "scripts/gait3d_support.py", "scripts/gait3d_source_persona.py", "scripts/gait3d_g1_retarget.py",
    "scripts/interaction_scoring.py", "scripts/components_runtime.py", "scripts/v2d_autonomous_policy.py",
    "scripts/v2d_contact_astra_policy.py", "scripts/astra_broker.py", "scripts/astra_provider.py",
    "scripts/astra_process.py", "scripts/astra_prompt.py", "scripts/astra_capabilities.py",
    "scripts/audit_component_inference.py", "scripts/audit_autonomous_astra.py",
    "success_check/preprocessing/shared/gait.py", "success_check/preprocessing/gait_stepping.py",
    "success_check/preprocessing/prepare.py", "success_check/preprocessing/validation.py",
    "success_check/rules/test_gait_stepping.py", "success_check/configs/task_group_configs/gait3d/step_in_place.json",
    "motion_player/index.json", "manifests/gait3d.json", RULE, CALIBRATION,
)


def registered_ids(root=ROOT):
    return tuple(row["number"] for row in read(Path(root) / "motion_player/index.json")["samples"]
                 if row.get("dataset") == "gait3d" and row.get("action") == "walking"
                 and type(row.get("number")) is int and 49 <= row["number"] <= 98)


def prerequisites(number, *, root=ROOT):
    """Inspect source/history, frozen rules and the complete asset inventory on CPU."""
    root = Path(root).resolve()
    if number not in registered_ids(root):
        raise ValueError("No existing B10 stepping harness for this exact source")
    index = read(root / "motion_player/index.json")["samples"]
    manifest = {s["sample_id"]: s for s in read(root / "manifests/gait3d.json")["samples"]}
    source = next(row for row in index if row["number"] == number)
    record = manifest[source["sample_id"]]
    candidates = [row for row in index if row.get("dataset") == "gait3d"
                  and row["user_id"] == source["user_id"] and row["number"] != number]
    if len(candidates) != 1:
        raise ValueError("B10 requires exactly one independent same-user history")
    support = candidates[0]
    history = manifest[support["sample_id"]]
    for row, released in ((source, record), (support, history)):
        if str(row["user_id"]) != str(released["user_id"]) or released["action"] != "walking":
            raise ValueError("Source index and released Gait3D identity differ")
    for key in ("recording_groups", "trajectory_hashes"):
        query_values = set(record["metadata"]["source_context"][key])
        history_values = set(history["metadata"]["source_context"][key])
        if not query_values or not history_values or query_values & history_values:
            raise ValueError("History is missing or overlaps query " + key)
    rule, calibration = read(root / RULE), read(root / CALIBRATION)
    if calibration["rule_sha256"] != sha(root / RULE):
        raise ValueError("Calibration does not match the frozen source-persona rule")
    calibrated = next(row for row in calibration["rows"] if row["video_id"] == number)
    if (calibrated["sample_id"] != source["sample_id"] or calibrated["user_id"] != source["user_id"]
            or calibrated["history_video_id"] != support["number"]
            or calibrated["history_sample_id"] != support["sample_id"]):
        raise ValueError("Frozen persona calibration belongs to another source/history")
    if set(rule["development_video_ids"]) & set(registered_ids(root)):
        raise ValueError("Frozen source-persona development set overlaps B10")
    for row in (source, support):
        features = calibration["recording_features"][str(row["number"])]
        if features["user_id"] != source["user_id"]:
            raise ValueError("Frozen recording features belong to another user")
        if any(type(features[k]) not in (int, float) or not math.isfinite(features[k]) for k in rule["features"]):
            raise ValueError("Frozen history features are not finite measurements")
    assets = root / ASSETS
    provenance = assets / "provenance.json"
    inventory = read(provenance)
    files = {item["path"]: item["sha256"] for item in inventory["files"]}
    required = {"g1.usd", "configuration/g1_29dof_with_hand_rev_1_0_base.usd",
                "configuration/g1_29dof_with_hand_rev_1_0_physics.usd",
                "configuration/g1_29dof_with_hand_rev_1_0_sensor.usd"}
    if len(files) != len(inventory["files"]) or not required <= files.keys():
        raise ValueError("Incomplete full G1 asset provenance")
    hashes = {str(provenance): sha(provenance)}
    for relative, digest in files.items():
        member = Path(relative)
        path = assets / member
        if member.is_absolute() or ".." in member.parts or sha(path) != digest:
            raise ValueError("Native G1 asset differs from released provenance: " + relative)
        hashes[str(path)] = digest
    task_config = root / f"success_check/configs/task_configs/gait3d/{source['sample_id']}.json"
    task = read(task_config)
    if task["sample"] != dict(dataset="gait3d", sample_id=source["sample_id"]) or task["task_group_id"] != "step_in_place":
        raise ValueError("Task checker configuration differs from the exact source")
    for path in [task_config, *(root / relative for relative in SOURCES)]:
        hashes[str(path)] = sha(path)
    return dict(family="gait_stepping", source_sample=source, support_sample=support,
        assets=str(assets), task_config=str(task_config), rule=str(root / RULE), calibration=str(root / CALIBRATION),
        input_sha256=hashes, scope=SCOPE, source_persona_scope=PERSONA_SCOPE,
        source_persona_calibration={key: calibration[key] for key in ("true_acceptance", "wrong_user_acceptance", "auc")},
        preparation_scope="Existing source/history bindings, native task rules and released full G1 asset hashes; no simulator execution")


def verify_inputs(prepared):
    if any(not Path(path).is_file() or sha(path) != digest for path, digest in prepared["input_sha256"].items()):
        raise ValueError("Prepared stepping inputs changed; preserve this attempt and prepare a new one")


def verify_source_files(prepared, staging_root):
    """Verify archived query/history bytes and frame order, without loading motion arrays."""
    from validate_v2d_walking_release import validate_source_sequence
    manifest = {r["sample_id"]: r for r in read(ROOT / "manifests/gait3d.json")["samples"]}
    for row in (prepared["source_sample"], prepared["support_sample"]):
        record = manifest[row["sample_id"]]
        path = Path(staging_root) / record["source_file"]
        hashes, count = validate_source_sequence(path, row["user_id"])
        sequence = read(path)
        if (sequence.get("sample_id") != row["sample_id"] or count != record["num_frames"]
                or [f["sha256"] for f in sequence["frames"]] != record["metadata"]["source_context"]["trajectory_hashes"]
                or [f["frame_index"] for f in sequence["frames"]] != record["source_frame_indices"]):
            raise ValueError("Source frame inventory differs from the released original motion")
        prepared["input_sha256"].update(hashes)


def freeze_actor(prepared, public, persona):
    """Bind the existing native actor projection; never expose private query diagnostics."""
    from components_gait import actor_profile, profile
    from gait3d_support import source_sample
    source, history = prepared["source_sample"], prepared["support_sample"]
    if public["binding"]["query_id"] != source["sample_id"] or public["binding"]["user_id"] != source["user_id"]:
        raise ValueError("Public handoff differs from the native source identity")
    if {item["support_id"] for item in public["support"]} != {history["sample_id"]}:
        raise ValueError("Public handoff must contain exactly the independently bound same-user history")
    full = profile(persona, source["number"])
    visible = actor_profile(full)
    native_source = source_sample(source["number"])
    if any(native_source[key] != source[key] for key in ("number", "dataset", "sample_id", "user_id")):
        raise ValueError("Native actor source identity differs")
    if persona == "S" and (visible["user_id"] != source["user_id"] or visible["history_video_id"] != history["number"]
                            or visible["history_sample_id"] != history["sample_id"] or visible["query_motion_used"] is not False):
        raise ValueError("Actor history projection differs from independent source support")
    return dict(persona=visible, source_user=native_source, scope=ACTOR_SCOPE), full


def audit_actor(run, prepared, actor, backend):
    from audit_component_inference import audit
    episode = run / "episode"
    report = read(episode / "verification.json")
    if report["source_sample"] != actor["source_user"] or report["source_motion_played"] is not False:
        raise ValueError("Recorded native source identity or motion scope differs")
    integrity = audit(episode / "verification.json", episode / "autonomous_events.json", run / "spool", run / "inference")
    requests = list((run / "spool").glob("*/requests/*.json"))
    if not requests:
        raise ValueError("No actual model requests to verify")
    invocations = {read(path)["request_id"]: path.parent for path in (run / "inference").glob("*/invocation.json")}
    config = read(prepared["task_config"])
    for path in requests:
        request = read(path)
        task, observation = request["task"], request["observation"]
        if task.get("criteria") != config:
            raise ValueError("Actual model request changed the native stepping task")
        for payload in (task, observation):
            if payload.get("persona") != actor["persona"] or payload.get("source_user") != actor["source_user"]:
                raise ValueError("Actual actor identity/history profile differs from frozen projection")
        receipt = read((path.parent.parent / "responses" / path.name).with_suffix(".receipt.json"))
        if receipt.get("backend", "codex") != backend:
            raise ValueError("Actual provider backend differs from the selected backend")
        if receipt.get("broker_policy_version") != "v1":
            raise ValueError("Native stepping requires its frozen v1 prompt policy")
        prompt = (invocations[request["request_id"]] / "prompt.txt").read_text()
        marker = "\n\nSIMULATOR REQUEST:\n"
        if prompt.count(marker) != 1 or json.loads(prompt.split(marker, 1)[1]) != {
                key: value for key, value in request.items() if key != "response_schema"}:
            raise ValueError("Actual provider prompt differs from the audited native request")
    return dict(integrity, actor_projection_scope=ACTOR_SCOPE, actor_projection_verified=True,
                prompt_request_parity_verified=True)


def recheck(episode, prepared, persona, full_profile):
    """Reconstruct native checker inputs from the saved measured trace, without physics."""
    import numpy as np
    from components_gait import step_measurements, persona_score
    from interaction_scoring import score, signal
    trace, report, scene = (read(episode / name) for name in ("trace.json", "verification.json", "scene.json"))
    if len(trace) < 2 or any(b["t"] <= a["t"] for a, b in zip(trace, trace[1:])):
        raise ValueError("Insufficient or nonmonotonic measured stepping trace")
    first = [frame for frame in trace if frame["phase"] == "initial_settle"][-1]
    leg = float(np.mean([np.linalg.norm(np.subtract(first["links"][chain[0]], first["links"][chain[1]]))
                        + np.linalg.norm(np.subtract(first["links"][chain[1]], first["links"][chain[2]]))
                        for chain in scene["leg_chain"].values()]))
    if not math.isfinite(leg) or leg <= 0 or not math.isclose(leg, report["measured_leg_length_m"], abs_tol=1e-12):
        raise ValueError("Recorded measured leg length differs from the saved trace")
    frames = [{"t": frame["t"], "measurements": {"foot_positions": signal(frame["feet"], "m")}} for frame in trace]
    if frames != read(episode / "measurements.json"):
        raise ValueError("Task measurements differ from measured ankle trace")
    initial = {"t": first["t"], "measurements": {"foot_positions": signal(first["feet"], "m"), "leg_length": signal(leg, "m")}}
    task, bound, data = score({"number": prepared["source_sample"]["number"], "goals": {}, "checker": "gait_stepping"},
        read(prepared["task_config"]), initial, frames, {"start_s": first["t"] + 1e-6, "end_s": trace[-1]["t"]})
    if task != report["scoring"] or bound != read(episode / "bound_config.json") or data != read(episode / "scorer_input.json"):
        raise ValueError("Independent native task recomputation differs from recorded evidence")
    steps = step_measurements(trace, leg, first["t"])
    checked = persona_score(steps, persona, full_profile, task["outcome"] == "PASS", trace)
    # JSON round-trip normalizes integer comparison-history keys to the recorded representation.
    if json.loads(json.dumps(checked)) != report["persona"] or steps != report["measured_steps"]:
        raise ValueError("Independent native persona recomputation differs from recorded evidence")
    if task["outcome"] not in ("PASS", "FAIL") or checked["outcome"] not in ("PASS", "FAIL"):
        raise ValueError("Native task/persona measurement is not evaluable")
    return dict(status="PASS_INDEPENDENT_NATIVE_RECHECK", task=task, persona=checked,
        measured_steps=steps, physics_validation=report.get("physics_validation"), pelvis_drift_m=report.get("pelvis_drift_m"))


def _execute(command, runtime, log, timeout, *, start_marker=None, queue_timeout=None):
    import signal
    import subprocess
    from astra_process import terminate_group
    def interrupted(signum, _frame):
        raise KeyboardInterrupt(f"Native stepping supervisor received signal {signum}")

    if start_marker is not None:
        from .v2d_run import _call
        handlers = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGTERM, signal.SIGINT)}
        try:
            return _call(command, ROOT, runtime.environment(ROOT), log, timeout,
                         start_marker=start_marker, queue_timeout=queue_timeout, cleanup_grace_s=12.)
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
    with Path(log).open("x") as stream:
        process = subprocess.Popen(list(map(str, command)), cwd=ROOT, env=runtime.environment(ROOT),
                                   stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        handlers = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGTERM, signal.SIGINT)}
        try:
            code = process.wait(timeout=timeout)
        finally:
            try:
                if process.poll() is None:
                    # The supervised native launcher cleans its separately owned
                    # driver/broker groups within this grace period.
                    terminate_group(process, grace_s=12.)
            finally:
                for sig, handler in handlers.items():
                    signal.signal(sig, handler)
    if code:
        raise RuntimeError(f"Native command exited {code}; see {log}")


def supervised_native(arguments):
    """Run the unchanged launcher with cleanup of its separately owned sessions."""
    import runpy
    import signal
    import subprocess
    sys.path.insert(0, str(ROOT / "scripts"))
    from astra_process import terminate_group
    original = subprocess.Popen
    owned = []

    def start(*args, **kwargs):
        process = original(*args, **kwargs)
        if kwargs.get("start_new_session"):
            owned.append(process)
        return process

    def cleanup():
        for process in reversed(owned):
            terminate_group(process)

    def shutdown(signum, _frame):
        # Clean these sessions before unwinding the legacy launcher's finally;
        # its drain/wait then completes immediately rather than orphaning them.
        cleanup()
        raise SystemExit(128 + signum)

    handlers = {sig: signal.signal(sig, shutdown) for sig in (signal.SIGTERM, signal.SIGINT)}
    subprocess.Popen = start
    try:
        sys.argv = [str(ROOT / "scripts/components_gait_run.py"), *arguments]
        runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        cleanup()
        subprocess.Popen = original
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def failure_inventory(native_out):
    """Retain broker failures and attempted calls without granting a valid trial."""
    from astra_provider import inference_call_count
    native_out = Path(native_out)
    records, errors = [], []
    for path in sorted(native_out.glob('inference/*/invocation.json')):
        value = read(path)
        record = dict(path=str(path), sha256=sha(path), request_id=value.get('request_id'),
                      status=value.get('status', 'INCOMPLETE'), model_calls=inference_call_count(value))
        records.append(record)
    for path in sorted(native_out.glob('inference/*/broker-error.json')):
        value = read(path)
        errors.append(dict(path=str(path), sha256=sha(path), request_id=value.get('request_id'),
                           error=value.get('error')))
    verification = native_out / 'episode/verification.json'
    report = read(verification) if verification.is_file() else {}
    return dict(status='FAILED_EXECUTION_EVIDENCE_ONLY', valid_executions=0,
                model_calls=sum(r['model_calls'] for r in records), invocation_records=records,
                broker_errors=errors, native_error=report.get('error'),
                recorded_accepted_decisions=len(report.get('astra_decisions', [])),
                scope='Attempt accounting only; no task, physical or persona acceptance')


def run(args, handoff_path, runtime, out):
    sys.path.insert(0, str(ROOT / "scripts"))
    from .v2d_backend import environment, settings
    from v2d_profile_handoff import load_public_handoff
    out = Path(out).resolve()
    destination = out / "gait"
    if destination.exists():
        raise ValueError("Use a fresh output directory; previous stepping attempts are preserved")
    out.mkdir(parents=True, exist_ok=True)
    result = dict(subtask="v2d", clip_id=args.clip_id, status="BLOCKED", execution_status="NOT_RUN", evidence={}, **summary())
    try:
        config = settings(args, require_credentials=not args.prepare_only)
        if getattr(args, "seed", None) is not None:
            raise ValueError("Existing B10 stepping resets are unseeded")
        if getattr(args, "embodiment", "g1") != "g1" or getattr(args, "implementation", "current") != "current":
            raise ValueError("Existing B10 route requires its current full G1 embodiment")
        if getattr(args, "contract", None) is not None:
            raise ValueError("Existing B10 task criteria are fixed; an unrelated contract cannot be discarded")
        requested = getattr(args, "source_persona_criteria", None)
        if requested is not None and Path(requested).resolve() != (ROOT / RULE).resolve():
            raise ValueError("Only the existing frozen B10 source-persona rule is registered")
        persona = "S" if requested is not None else args.authored_persona
        if persona not in ("A", "B", "S") or (persona == "S" and requested is None):
            raise ValueError("Source persona S requires explicit selection of its frozen criterion")
        public, raw = load_public_handoff(handoff_path, args.clip_id, ROOT)
        prepared = prerequisites(args.clip_id, root=ROOT)
        staging = Path(getattr(args, "staging_root", None) or os.environ.get("PRB_DATA_ROOT") or ROOT).resolve()
        verify_source_files(prepared, staging)
        actor, full_profile = freeze_actor(prepared, public, persona)
        destination.mkdir()
        (destination / "public_handoff.json").write_bytes(raw)
        write(destination / "actor_projection.json", actor)
        write(destination / "persona.private.json", full_profile)
        (destination / "persona.private.json").chmod(0o600)
        prepared.update(persona=persona, source_binding=public["binding"], actor_projection_scope=ACTOR_SCOPE,
                        backend=config, source_motion_played=False, source_scene_fidelity_claim=False)
        for path in (Path(__file__), Path(handoff_path), destination / "public_handoff.json",
                     destination / "actor_projection.json", destination / "persona.private.json"):
            prepared["input_sha256"][str(path.resolve())] = sha(path)
        write(destination / "prepared.json", prepared)
        native_out = destination / "run"
        command = [sys.executable, "-m", "persona_bridge.v2d_gait_run", "--native-launcher", "--number", str(args.clip_id),
                   "--persona", persona, "--out", str(native_out), "--gait3d-root", str(staging)]
        write(destination / "protocol.json", dict(command=command, source_binding=public["binding"], provider_configuration=config,
            runtime=runtime.record(), scope=SCOPE, actor_projection_scope=ACTOR_SCOPE, persona=persona, seed="unseeded"))
        result.update(native_family="gait_stepping", source_binding=public["binding"], provider_configuration=config, metric_scope=SCOPE)
        result["metrics"].update(source_persona="FROZEN_NOT_EVALUATED" if persona == "S" else "NOT_EVALUATED",
            source_persona_scope=PERSONA_SCOPE if persona == "S" else "Designed A/B is not source persona",
            source_persona_calibration=prepared["source_persona_calibration"], source_motion_fidelity="NOT_VALIDATED",
            actor_projection_scope=ACTOR_SCOPE, authored_persona=None if persona == "S" else persona,
            physical_quality_scope="Native execution-completion flag and pelvis-drift diagnostic only; no complete physical-quality checker")
        result["evidence"].update(prepared=str(destination / "prepared.json"), protocol=str(destination / "protocol.json"),
            public_context=str(destination / "public_handoff.json"), actor_projection=str(destination / "actor_projection.json"))
        verify_inputs(prepared)
        if args.prepare_only:
            result.update(status="PREPARED", execution_status="NOT_RUN")
            return result
        result["execution_status"] = "STARTED"
        # The unchanged native runner resolves this runtime and owns the shared lock.
        with environment(args):
            _execute(command, runtime, destination / "native.log", args.timeout,
                     start_marker=native_out / "physics.log")
        verify_inputs(prepared)
        execution = read(native_out / "execution.json")
        if execution["driver_exit"] != 0 or execution["broker_exit"] != 0 or execution["source_unchanged"] is not True:
            raise ValueError("Native stepping execution or frozen-source validation failed")
        integrity = audit_actor(native_out, prepared, actor, config["backend"])
        checked = recheck(native_out / "episode", prepared, persona, full_profile)
        write(destination / "execution_integrity.json", integrity)
        write(destination / "checker_recheck.json", checked)
        task = checked["task"]["outcome"] == "PASS"
        source_persona = checked["persona"]["outcome"] == "PASS" if persona == "S" else None
        metrics = result["metrics"]
        result.update(summary(task, source_persona, None, valid=True))
        result["metrics"].update({key: value for key, value in metrics.items() if key not in result["metrics"]})
        result["metrics"].update(model_calls=integrity["model_calls"], task_checker=checked["task"],
            source_persona=checked["persona"] if persona == "S" else "NOT_EVALUATED",
            authored_persona=checked["persona"] if persona != "S" else None,
            physics_validation=checked["physics_validation"], pelvis_drift_m=checked["pelvis_drift_m"])
        result.update(status="COMPLETED", execution_status="EXECUTED")
        result["evidence"].update(recording=str(native_out / "episode"), execution=str(native_out / "execution.json"),
            execution_integrity=str(destination / "execution_integrity.json"), checker_recheck=str(destination / "checker_recheck.json"))
        if args.render:
            with runtime.lock():
                _execute(runtime.command([ROOT / "scripts/components_gait_render.py", "--run", native_out / "episode", "--out", destination / "replay"]),
                         runtime, destination / "render.log", args.timeout)
            video = destination / "replay/replay.mp4"
            if not video.is_file() or not video.stat().st_size:
                raise ValueError("Native renderer produced no replay video")
            result["evidence"]["replay"] = str(video)
    except Exception as exc:
        from .v2d_run import native_execution_not_started
        log = out / "gait_failure.log"
        log.write_text(traceback.format_exc())
        attempted = result["execution_status"] != "NOT_RUN"
        result.update(status="PARTIAL_REPLAY" if result["valid_executions"] else
            "ERROR" if attempted else "BLOCKED", failure_reason=f"{type(exc).__name__}: {exc}")
        if attempted and not result["valid_executions"] and native_execution_not_started(destination / "run"):
            result["execution_status"] = "NOT_RUN"
            result["metrics"]["model_calls"] = 0
        elif attempted and not result["valid_executions"]:
            try:
                inventory = failure_inventory(destination / 'run')
                write(destination / 'failure_inventory.json', inventory)
                result['evidence']['failure_inventory'] = str(destination / 'failure_inventory.json')
                result['metrics']['model_calls'] = inventory['model_calls']
                result['metrics']['recorded_accepted_decisions'] = inventory['recorded_accepted_decisions']
                reasons = [row['error'] for row in inventory['broker_errors'] if row.get('error')]
                if reasons:
                    result['failure_reason'] += '; broker: ' + '; '.join(dict.fromkeys(reasons))
            except (OSError, ValueError, TypeError, KeyError) as inventory_error:
                result['metrics']['failure_inventory_error'] = str(inventory_error)
        result["evidence"]["failure_log"] = str(log)
    timing = destination / "native.timing.json"
    if timing.is_file():
        result["evidence"]["launch_timing"] = str(timing)
    return result


if __name__ == "__main__":
    if sys.argv[1:2] != ["--native-launcher"]:
        raise SystemExit("Use the unified persona_bridge runner; native launcher is an internal supervised entrypoint")
    supervised_native(sys.argv[2:])
