"""Build a per-clip B06 readiness package without launching a model or simulator.

This inventory distinguishes the existing mounted-hand fixture from the G1
task interface required by the team handoff. It never promotes a historical
fixture result, an asset check, or a profile export into a new task PASS.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys

import arctic_grab_registry as registry
from v2d_profile_handoff import load_public_handoff

IDS = tuple(range(404, 454))
OWNER = "Haodi Hu"
CSV_FIELDS = ("clip_id", "dataset", "owner", "task_package", "interface_status",
              "environment_status", "task_success", "source_persona_success",
              "physical_quality", "astra_status", "criteria_path", "evidence_path",
              "replay_path", "remaining_issue")
SCHEMA = "prb.b06_task_delivery/1"
SOURCE_AUDIT = "outputs/v2d_tasks/b06_source_binding_audit_20261105.json"
HINGE_CONFLICT_IDS = frozenset((404, 409, 420, 428, 430, 433, 444, 450, 451))
SOURCE_BLOCKED_IDS = HINGE_CONFLICT_IDS | {410}
INITIAL_STATE_ONLY_IDS = frozenset((409, 420, 428, 430, 444, 451))
TRUSTED_G1_WORKERS = {"grab": "prepare_arctic_g1_candidate.py", "use": "prepare_arctic_g1_sources.py",
                      "initial_state": "prepare_arctic_g1_initial_state.py"}


def read(path):
    return parse_json(Path(path).read_text())


def parse_json(text):
    def unique(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                raise ValueError("Duplicate JSON key: " + key)
            out[key] = value
        return out
    def bad(value):
        raise ValueError("Nonfinite JSON value: " + value)
    return json.loads(text, object_pairs_hook=unique, parse_constant=bad)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def relative_path(root, value):
    path = Path(value)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError("Expected a repository-relative resource path")
    return root / path


def indexed(rows, key, *, ids=None):
    out = {}
    for row in rows:
        value = row[key]
        if ids is not None and value not in ids:
            continue
        if value in out:
            raise ValueError("Duplicate source or progress identity: " + str(value))
        out[value] = row
    return out


def resource_inventory(root, source, cache):
    """Only hashes/paths leave this function; no licensed source values are read."""
    expected = {}
    primary = source.get("source_file")
    if primary:
        expected[primary] = {}
    for item in source.get("provenance", {}).get("source_files", []):
        if item.get("local_path"):
            old = expected.get(item["local_path"], {})
            if old and any(old.get(k) != item.get(k) for k in ("bytes", "sha256")):
                raise ValueError("Conflicting source resource inventory")
            expected[item["local_path"]] = {k: item[k] for k in ("bytes", "sha256") if k in item}
    result = []
    for name, declared in sorted(expected.items()):
        path = relative_path(root, name)
        if name not in cache:
            cache[name] = ({"bytes": path.stat().st_size, "sha256": sha(path)}
                           if path.is_file() else None)
        actual = cache[name]
        status = ("MISSING" if actual is None else
                  "MISMATCH" if any(actual.get(k) != v for k, v in declared.items()) else
                  "MATCH" if declared else "PRESENT_UNPINNED")
        result.append({"path": name, "status": status,
                       "expected": declared, "actual": actual})
    return result


def legacy_result(number, summary):
    """Verify compact historical evidence independently of new acceptance."""
    result = []
    for row in summary.get("runs", []):
        if row.get("number") != number or not row.get("verified_task_success"):
            continue
        evidence = []
        for name, item in row.get("evidence", {}).items():
            path = Path(item["path"])
            valid = path.is_file() and path.stat().st_size == item["bytes"] and sha(path) == item["sha256"]
            evidence.append({"name": name, "path": str(path), "sha256": item["sha256"],
                             "integrity": "MATCH" if valid else "MISSING_OR_MISMATCH"})
        result.append({"run": row["run"], "reported_task_outcome": row.get("original_checker_outcome"),
                       "reported_physical_quality": row.get("physical_quality_outcome"),
                       "reported_model_calls": row.get("accepted_calls_from_completed_audit", 0),
                       "evidence": evidence,
                       "evidence_integrity": "MATCH" if evidence and all(e["integrity"] == "MATCH" for e in evidence) else "UNVERIFIED",
                       "scope": "AUTHORED_CARTESIAN_MOUNTED_RIGHT_HAND_TABLE_SUPPORTED_GRASP",
                       "full_g1_task_success": "NOT_EVALUATED",
                       "source_persona_success": "NOT_EVALUATED"})
    return result


def profile_hook(root):
    """Describe the implemented hook; an implementation is not a rollout."""
    markers = {
        "scripts/arctic_astra_run.py": ('"--profile-policy-input"', "load_public_handoff", 'contract["profile_handoff"]'),
        "scripts/arctic_grasp_physx.py": ("attach_public_handoff(task,ROOT)", "validate_frozen_source_profile"),
        "scripts/audit_arctic_inference.py": ("attach_public_handoff(expected, ROOT)", 'result["profile_handoff"]'),
        "scripts/v2d_profile_handoff.py": ("def load_public_handoff", "def attach_public_handoff"),
    }
    files, missing = {}, []
    for name, expected in markers.items():
        path = root / name
        text = path.read_text() if path.is_file() else ""
        if not text or any(token not in text for token in expected):
            missing.append(name)
        if path.is_file():
            files[name] = sha(path)
    return {"status": ("IMPLEMENTED_REQUIRES_FRESH_RECEIPT_AUDITED_EPISODE" if not missing else
                       "MISSING_OR_INCOMPLETE_PUBLIC_PROFILE_HOOK"),
            "source_sha256": files, "missing_implementation_files": missing,
            "actual_profile_conditioned_episode_executed": False,
            "source_persona_success": "NOT_EVALUATED"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def source_admission_audit(root):
    """Read the exact B06 source audit; source readiness remains engineering only."""
    path = root / SOURCE_AUDIT
    if not path.exists():
        return None
    data = read(path)
    require(data.get("schema_version") == "arctic.g1_source_audit/1" and data.get("new_simulations") == 0,
            "Unsupported B06 source admission audit")
    rows = indexed(data["samples"], "number")
    entries = indexed(read(root / "motion_player/index.json")["samples"], "number", ids=IDS)
    require(set(rows) == set(entries) == set(IDS), "Source admission audit must contain the exact 50 B06 IDs")
    blocked = {number for number, row in rows.items() if row.get("status") == "BLOCKED"}
    require(blocked == SOURCE_BLOCKED_IDS and data.get("blocked") == 10 and data.get("source_bound") == 40,
            "Source admission audit differs from nine native-limit conflicts and exact trajectory gap 410")
    for number, row in rows.items():
        if number in SOURCE_BLOCKED_IDS:
            code = "BLOCKED_MISSING_EXACT_FINAL_TRAJECTORY" if number == 410 else "BLOCKED_SOURCE_ASSET_LIMIT_CONFLICT"
            require(code in row.get("reason", ""), "Source admission blocker lacks its exact dependency")
        else:
            require(row.get("status") == "SOURCE_BOUND_ONLY" and row.get("action") == entries[number]["action"] and
                    isinstance(row.get("source_sha256"), str) and re.fullmatch(r"[0-9a-f]{64}", row["source_sha256"]),
                    "Source admission identity/hash differs for clip " + str(number))
            if entries[number]["action"].startswith("use "):
                require(row.get("task_checker") is None, "Source-use admission must not invent a semantic checker")
    return {"artifact": artifact(path), "rows": rows, "source_bound": 40,
            "hinge_conflict_ids": sorted(HINGE_CONFLICT_IDS), "missing_exact_trajectory_ids": [410]}


def artifact(path):
    path = Path(path).absolute()
    require(path.is_file() and path.resolve() == path, "Missing or aliased artifact: " + str(path))
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha(path)}


def bound_artifact(declared, expected):
    actual = artifact(expected)
    require(declared == actual, "Artifact path/bytes/hash differs: " + str(expected))
    return actual


def motor_guard_options(command, root, prepared, output, mode, *, family="grab"):
    require(isinstance(command, list) and all(isinstance(x, str) for x in command), "Guard command is not an argv")
    require(family in TRUSTED_G1_WORKERS, "Unknown trusted G1 worker family")
    script = str((root / "scripts" / TRUSTED_G1_WORKERS[family]).absolute())
    require(command.count(script) == 1, "Guard argv does not bind the candidate control script")
    tail = command[command.index(script)+1:]
    require(tail[:1] == ["control"] and len(tail[1:]) % 2 == 0, "Guard argv is not a control command")
    pairs = list(zip(tail[1::2], tail[2::2]))
    allowed = {"--prepared", "--out", "--mode", "--wall-seconds", "--joint", "--delta-rad", "--experience"}
    require(len({key for key, value in pairs}) == len(pairs) and all(key in allowed for key, value in pairs),
            "Guard argv contains duplicate or unknown control arguments")
    options = dict(pairs)
    require(options.get("--prepared") == str(prepared.absolute()) and
            options.get("--out") == str(output.absolute()) and options.get("--mode") == mode,
            "Guard argv belongs to another candidate, output or mode")
    require("--wall-seconds" in options and finite(float(options["--wall-seconds"])), "Guard argv lacks bounded worker wall time")
    return options


def recompute_motor_metrics(spec, report, rows, options, mode):
    """Recompute engineering metrics from measured rows, not the PASS label."""
    require(len(rows) == 6, "Motor trace must contain reset, settle and four nudge/readback rows")
    names = rows[0]["joint_names"]
    require(len(names) == len(set(names)) == 73 and set(names) == set(spec["joints"]), "Motor trace does not contain the selected 73-DOF G1")
    paths = spec["observed_body_paths"]
    require(spec["pelvis_body"] in paths and len(paths) == len(set(paths)), "Frozen observed-body inventory is invalid")
    dt = spec["physics_dt_s"]
    require(finite(dt) and dt > 0, "Frozen physics timestep is invalid")
    for row, expected_time in zip(rows, (0., 1., 1.25, 1.5, 1.75, 2.)):
        require(row.get("joint_names") == names and row.get("body_paths") == paths, "Motor trace joint/body identity changes")
        require(row.get("measurement_source") == "Actual Isaac articulation and rigid-body readback", "Motor trace lacks actual articulation readback")
        for field in ("joint_positions_rad", "joint_velocities_rad_s", "commanded_targets_rad"):
            require(isinstance(row.get(field), list) and len(row[field]) == 73 and all(finite(x) for x in row[field]),
                    "Motor trace has missing/nonfinite joint values: " + field)
        positions = row.get("body_positions_m")
        require(isinstance(positions, list) and len(positions) == len(paths) and
                all(isinstance(xyz, list) and len(xyz) == 3 and all(finite(x) for x in xyz) for xyz in positions),
                "Motor trace has missing/nonfinite body positions")
        require(finite(row.get("time_s")) and math.isclose(row["time_s"], expected_time, abs_tol=1e-5), "Motor trace timing differs from the bounded diagnostic")
        ticks = row.get("observed_physics_step_callbacks")
        require(type(ticks) is int and ticks == round(expected_time/dt) and
                math.isclose(ticks*dt, row["time_s"], abs_tol=1e-5), "Motor trace callback clock differs from measured time")
    joint = options.get("--joint", "right_shoulder_pitch_joint")
    require(report.get("joint") == joint and joint in names, "Motor report joint differs from executed command")
    j = names.index(joint)
    delta = float(options.get("--delta-rad", ".05"))
    require(finite(delta) and 0 < abs(delta) <= .1, "Motor command nudge is invalid")
    baseline = rows[1]["commanded_targets_rad"]
    reset = spec["initial_joint_positions_rad"]
    require(all(finite(reset.get(name)) and math.isclose(rows[0]["joint_positions_rad"][k], reset[name], abs_tol=1e-6) and
                math.isclose(rows[0]["commanded_targets_rad"][k], reset[name], abs_tol=1e-8) and
                math.isclose(baseline[k], reset[name], abs_tol=1e-8) for k, name in enumerate(names)),
            "Measured reset or settle motor targets differ from frozen candidate")
    target = baseline[j] + (delta if mode == "joint_nudge" else 0.)
    require(all(math.isclose(row["commanded_targets_rad"][k],
                target if k == j else baseline[k], abs_tol=1e-8)
                for row in rows[2:] for k in range(73)), "Motor trace contains an undeclared joint command")
    initial, final = rows[1]["joint_positions_rad"][j], rows[-1]["joint_positions_rad"][j]
    tracking = max(abs(q-target) for row in rows[1:] for q, target in zip(row["joint_positions_rad"], row["commanded_targets_rad"]))
    pelvis = paths.index(spec["pelvis_body"])
    origin = rows[0]["body_positions_m"][pelvis]
    drift = max(math.dist(row["body_positions_m"][pelvis], origin) for row in rows)
    metrics = {"measured_initial_rad": initial, "target_rad": target, "measured_final_rad": final,
        "measured_delta_rad": final-initial, "absolute_tracking_error_rad": abs(final-target),
        "whole_robot_tracking_error_max_rad": tracking, "fixed_pelvis_drift_max_m": drift,
        "simulation_time_s": rows[-1]["time_s"], "observed_physics_step_callbacks": rows[-1]["observed_physics_step_callbacks"]}
    for key, value in metrics.items():
        require(finite(report.get(key)) and math.isclose(report[key], value, rel_tol=1e-6, abs_tol=1e-6),
                "Motor report does not match recomputed trace: " + key)
    criteria = spec["motor_smoke_criteria"]
    require(report.get("diagnostic_criteria") == criteria, "Motor criteria differ from frozen candidate")
    require(all(finite(criteria.get(key)) and criteria[key] > 0 for key in
                ("max_joint_tracking_error_rad", "max_fixed_pelvis_drift_m", "minimum_directional_fraction_of_nudge", "max_nudge_tracking_error_rad")),
            "Frozen motor criteria are invalid")
    require(tracking <= criteria["max_joint_tracking_error_rad"] and drift <= criteria["max_fixed_pelvis_drift_m"],
            "Measured whole-robot tracking or pelvis drift violates frozen motor criteria")
    if mode == "joint_nudge":
        require((final-initial)*math.copysign(1., delta) >= criteria["minimum_directional_fraction_of_nudge"]*abs(delta) and
                abs(final-target) <= criteria["max_nudge_tracking_error_rad"], "Measured nudge violates frozen directional/tracking criteria")
    return metrics


def select_motor_guard(root, prepared, output, base, mode, family):
    """Allow nonlaunch lock/admission retries, never choose among physical runs."""
    directories = [base] if base.exists() else []
    pattern = re.compile(re.escape(base.name) + r"_attempt0*[1-9][0-9]*")
    directories += sorted(path for path in base.parent.glob(base.name + "_attempt*") if pattern.fullmatch(path.name))
    attempts, executed, pending = [], [], False
    for directory in directories:
        path = directory / "guard.json"
        if not path.is_file():
            attempts.append({"path": str(path), "classification": "PENDING_OR_INCOMPLETE"}); pending = True
            continue
        guard = read(path)
        motor_guard_options(guard.get("command"), root, prepared, output, mode, family=family)
        item = {"artifact": artifact(path), "status": guard.get("status"), "child_exit_code": guard.get("child_exit_code")}
        if guard.get("status") in ("blocked_shared_gpu_lock", "blocked_host_memory"):
            require(guard.get("child_pid") is None and guard.get("child_exit_code") is None and
                    guard.get("child_exit_before_cleanup") is None, "Blocked guard has child-execution evidence")
            item["classification"] = "RETAINED_NOT_LAUNCHED"
        elif guard.get("status") in ("not_started", "running"):
            item["classification"] = "PENDING_OR_INCOMPLETE"; pending = True
        else:
            item["classification"] = "EXECUTED_OR_FAILED_ATTEMPT"
            executed.append((path, guard))
        attempts.append(item)
    return {"attempts": attempts, "selected": executed[0] if len(executed) == 1 and not pending else None,
            "executed_count": len(executed), "pending": pending or bool(attempts) and not executed}


def motor_evidence(root, number, prepared, spec, mode, *, isaac_lock=None, family="grab"):
    """Inspect one exact sibling diagnostic; never search for a favorable run."""
    require(family in TRUSTED_G1_WORKERS, "Unknown trusted G1 worker family")
    prefix = {"grab":"g1_candidate_", "use":"g1_sources_", "initial_state":"g1_initial_state_"}[family]
    if not prepared.name.startswith(prefix):
        return {"status": "NOT_RUN", "reason": "Candidate name has no explicit motor-attempt suffix"}
    suffix = prepared.name[len(prefix):]
    stem = {"grab":"g1_", "use":"g1_sources_", "initial_state":"g1_initial_state_"}[family]
    output = prepared.parent / (stem+mode+"_"+suffix)
    guard_dir = prepared.parent / (stem+mode+"_guard_"+suffix)
    paths = {"report": output/"motor_smoke.json", "cleanup": output/"cleanup.json", "trace": output/"measured_trace.jsonl"}
    result = {"status": "NOT_RUN", "mode": mode, "output": str(output), "guard_directory": str(guard_dir),
              "scope": "G1 reset/step/native motor actuation and readback only", "task_success": "NOT_EVALUATED",
              "source_persona_success": "NOT_EVALUATED", "physical_quality": "NOT_EVALUATED"}
    stage = "guard_selection"
    try:
        selection = select_motor_guard(root, prepared, output, guard_dir, mode, family)
        result["retained_guard_attempts"] = selection["attempts"]
        require(selection["executed_count"] <= 1,
                "Multiple executed guard attempts target the same worker output; no favorable run is selected")
        missing = [str(path) for path in paths.values() if not path.is_file()]
        if missing or selection["selected"] is None:
            if not selection["attempts"]: missing.append(str(guard_dir/"guard.json"))
            result.update(status="PENDING_OR_INCOMPLETE" if output.exists() or selection["attempts"] else "NOT_RUN", missing_artifacts=missing)
            return result
        paths["guard"], guard = selection["selected"]
        result["selected_guard_directory"] = str(paths["guard"].parent)
        stage = "report"
        report, cleanup = (read(paths[key]) for key in ("report", "cleanup"))
        result["reported_motor_status"] = report.get("status")
        if report.get("status") == "RUNNING" or guard.get("status") in ("not_started", "running"):
            result.update(status="PENDING_OR_INCOMPLETE", reason="Worker/guard has not finalized")
            return result
        require(report.get("schema_version") == "arctic.g1_motor_smoke/1" and type(report.get("number")) is int and
                report["number"] == number and report.get("mode") == mode, "Motor receipt belongs to another clip or mode")
        require(report.get("status") == "PASS_MOTOR_READBACK" and report.get("control_execution_completed") is True and
                type(report.get("measured_robot_dofs")) is int and report["measured_robot_dofs"] == 73,
                "Motor receipt did not complete the full articulated control")
        require(type(report.get("model_calls")) is int and report["model_calls"] == 0 and
                report.get("native_task_checkers_executed") is False and report.get("task_outcome") == "NOT_EVALUABLE" and
                report.get("source_persona_outcome") == "NOT_VALIDATED", "Motor diagnostic must remain zero-model engineering evidence")
        require(spec.get("runtime_root_pose_commands") is False and spec.get("runtime_object_commands") is False and
                type(report.get("root_pose_commands_after_reset")) is int and report["root_pose_commands_after_reset"] == 0 and
                type(report.get("object_pose_commands_after_reset")) is int and report["object_pose_commands_after_reset"] == 0,
                "Runtime root/object pose commands are not permitted")
        initial = report.get("object_initialization", {})
        require(initial.get("status") == "PASS" and initial.get("post_reset_object_actuation") == "none_passive_zero_drive" and
                all(type(initial.get(key)) is int and initial[key] == 0 for key in
                    ("object_root_pose_writes", "object_force_writes", "object_motor_targets")), "Object reset/passive-dynamics evidence is invalid")
        require(finite(initial.get("actual_reset_angle_rad")) and
                math.isclose(initial["actual_reset_angle_rad"], spec["source"]["object_joint_rad"], abs_tol=1e-6),
                "Object reset differs from the selected source state")
        bound_artifact(report.get("candidate_spec"), prepared/"g1_candidate.json")
        require(report.get("runtime_experience") == spec.get("runtime_experience"), "Motor runtime experience differs from frozen candidate")
        stage = "guard"
        require(guard.get("status") == "exited" and type(guard.get("child_exit_code")) is int and guard["child_exit_code"] == 0 and
                guard.get("stop_reason") is None and guard.get("cleanup_errors", []) == [], "Guard did not record a healthy child exit")
        require((type(guard.get("model_calls_allowed")) is int and guard["model_calls_allowed"] == 0) or
                (guard.get("model_calls_allowed") is None and
                 guard.get("model_usage") == "NOT_INSPECTED_BY_RESOURCE_GUARD"),
                "Unknown guard model-usage declaration")
        # Zero-model evidence comes from the frozen motor worker, its validated
        # control argv and measured receipt, rather than this generic supervisor.
        require("launcher_exit" not in guard or guard["launcher_exit"] == 0, "Guard launcher failed")
        require("child_exit_before_cleanup" not in guard or guard["child_exit_before_cleanup"] == 0, "Worker did not exit before cleanup")
        require(guard.get("cleanup") is None or guard["cleanup"].get("remaining") == [], "Owned process cleanup is incomplete")
        require(isaac_lock is None or guard.get("lock") == str(Path(isaac_lock).absolute()), "Guard used a different host shared lock")
        options = motor_guard_options(guard.get("command"), root, prepared, output, mode, family=family)
        require(finite(report.get("wall_limit_s")) and math.isclose(report["wall_limit_s"], float(options["--wall-seconds"])),
                "Worker wall budget differs from executed command")
        if "--experience" in options:
            require(options["--experience"] == spec["runtime_experience"]["path"], "Executed Kit experience differs from candidate")
        stage = "cleanup"
        require(cleanup.get("status") == "official_sdk_fast_worker_exit_requested" and cleanup.get("timeline_stopped") is True and
                cleanup.get("skip_cleanup") is False and type(cleanup.get("worker_exit_code_requested")) is int and
                cleanup["worker_exit_code_requested"] == 0 and not (output/"candidate_callback_cleanup_error.json").exists(),
                "SDK/callback cleanup did not complete cleanly")
        stage = "trace"
        bound_artifact(report.get("trace"), paths["trace"])
        rows = [parse_json(line) for line in paths["trace"].read_text().splitlines() if line.strip()]
        require(rows and len(rows[0].get("passive_object_joint_positions_rad", [])) == 1 and
                finite(rows[0]["passive_object_joint_positions_rad"][0]) and
                math.isclose(rows[0]["passive_object_joint_positions_rad"][0], initial["actual_reset_angle_rad"], abs_tol=1e-6),
                "Measured object reset is not bound to source initialization")
        metrics = recompute_motor_metrics(spec, report, rows, options, mode)
        result.update(status="PASS_RESET_STEP_ACTUATION_ONLY", evidence={name: artifact(path) for name, path in paths.items()},
            measured_metrics=metrics, frozen_motor_criteria=spec["motor_smoke_criteria"], executed_command=guard["command"],
            guard_cleanup_record="PRESENT" if "cleanup" in guard else "LEGACY_GUARD_DESCENDANT_CLEANUP_NOT_RECORDED",
            model_calls=0, measured_robot_dofs=73)
    except (ValueError, OSError, KeyError, TypeError, AttributeError, ArithmeticError) as exc:
        result.update(status="INVALID_EVIDENCE", failure_stage=stage, reason=str(exc))
    return result


def initial_state_candidate(root, number, prepared):
    """Admit a legal initial state while preserving the original motion failure."""
    require(number in INITIAL_STATE_ONLY_IDS, "Only six reviewed future-only conflicts have an initial-state protocol")
    from prepare_arctic_g1_initial_state import preflight
    spec = preflight(prepared)
    require(spec.get("schema_version") == "arctic.g1_initial_state_candidate/1" and spec.get("number") == number and
            all(spec.get(key) is None for key in ("original_checker", "task_checker", "source_checker")) and
            spec.get("task_outcome") == "NOT_EVALUABLE", "Initial-state candidate must retain its separate unscored task/checker scope")
    binding = spec["source_binding"]
    for value in (spec, binding):
        require(value.get("source_validation_scope") == "INITIAL_STATE_AUTONOMOUS" and
                value.get("initial_source_hinge_within_native_limits") is True and
                value.get("full_source_motion_within_native_limits") is False,
                "Initial-state admission must preserve the failed full source-motion constraint")
    summary = spec["full_source_motion_validation"]
    require(summary == binding.get("full_source_motion_validation") and summary.get("status") == "FAIL_NATIVE_LIMITS" and
            type(summary.get("conflicting_frames")) is int and summary["conflicting_frames"] > 0 and
            type(summary.get("first_conflicting_frame0")) is int and summary["first_conflicting_frame0"] >= 1,
            "Full source-motion native-limit failure must remain explicit")
    source_hash = spec["source"]["source_sha256"]
    require(summary.get("source_file_sha256") == source_hash == binding["source"]["sha256"], "Initial-state source bytes differ from full-motion audit")
    lower, upper = summary["limits_rad"]
    initial = summary["initial_hinge_rad"]
    require(all(finite(x) for x in (lower, upper, initial, summary["min_hinge_rad"], summary["max_hinge_rad"])) and
            lower <= initial <= upper and math.isclose(initial, spec["source"]["object_joint_rad"], abs_tol=1e-6),
            "Initial hinge is outside the unchanged native limits")
    expected = next(row for row in read(root / "motion_player/index.json")["samples"] if row["number"] == number)
    require(all(value.get(key) == expected[key] for value in (spec["source"]["source_sample"], binding["identity"])
                for key in ("number", "dataset", "sample_id", "user_id", "action")), "Initial-state candidate changed the exact source identity")
    return spec


def g1_binding(root, number, attempt, python, *, candidate_root=None, candidate_name="g1_candidate_20261105", isaac_lock=None, resource_guard=None,
               source_audit=None):
    source_audit = source_admission_audit(root) if source_audit is None else source_audit
    admission = source_audit["rows"][number] if source_audit is not None else None
    initial_spec = None
    if admission is not None and admission["status"] == "BLOCKED":
        blocked = {"status": "BLOCKED_SOURCE_ADMISSION_BEFORE_PHYSICS", "implemented": False, "commands": {},
                   "source_admission": {"audit": source_audit["artifact"], **admission}}
        initial_dir = Path(candidate_root)/f"clip_{number}/g1_initial_state_20261105" if candidate_root is not None else None
        if number not in INITIAL_STATE_ONLY_IDS or initial_dir is None or not initial_dir.exists(): return blocked
        try: initial_spec = initial_state_candidate(root, number, initial_dir)
        except (OSError, ValueError, KeyError, ImportError, TypeError) as exc:
            blocked["initial_state_candidate"] = {"status":"STALE_OR_INVALID", "path":str(initial_dir), "reason":str(exc)}
            return blocked
    family = "initial_state" if initial_spec is not None else "grab" if number in registry.CANDIDATES else "use" if admission is not None and admission.get("action", "").startswith("use ") else None
    if family is None:
        return {"status": "UNSUPPORTED_OR_BLOCKED_SOURCE", "implemented": False, "commands": {}}
    script = root / "scripts" / TRUSTED_G1_WORKERS[family]
    if not script.is_file():
        return {"status": "MISSING_FULL_G1_CANDIDATE_INTERFACE", "implemented": False, "commands": {}}
    prepared = attempt / "g1_scene"
    result = {"status": "IMPLEMENTED_REQUIRES_PHYSICAL_CONTROLS_AND_TASK_ADAPTER", "implemented": True,
              "worker_script": "scripts/"+TRUSTED_G1_WORKERS[family], "source_action_family": family,
              "source_sha256": sha(script), "scope": "Fixed-base full G1 and attached native Sharpa hands",
              "bindings": {"reset": "prepare_arctic_g1_candidate.py:G1JointController.reset_robot",
                           "observation": "prepare_arctic_g1_candidate.py:G1JointController.observe",
                           "action": "prepare_arctic_g1_candidate.py:G1JointController.execute",
                           "action_type": "Native named joint motor targets",
                           "termination": "Bounded diagnostic control duration and external wall/RAM guard",
                           "astra_task_adapter": "MISSING_FULL_G1_ASTRA_TASK_ADAPTER",
                           "task_positive_no_action_wrong_action_controls": "NOT_RUN"},
              "cpu_prepared_candidate": None, "task_success": "NOT_EVALUATED",
              "physical_quality": "NOT_EVALUATED", "source_persona_success": "NOT_EVALUATED"}
    if admission is not None:
        result["source_admission"] = {"audit": source_audit["artifact"], **admission}
    if family == "initial_state":
        result["full_source_motion_admission"] = result["source_admission"]
        result["source_admission"] = {"status":"INITIAL_STATE_AUTONOMOUS_ONLY", "audit":source_audit["artifact"],
            "initial_source_hinge_within_native_limits":True, "full_source_motion_within_native_limits":False}
        result.update(source_validation_scope="INITIAL_STATE_AUTONOMOUS",
                      full_source_motion_validation=initial_spec["full_source_motion_validation"])
    if family in ("use", "initial_state"):
        candidate_name = "g1_initial_state_20261105" if family == "initial_state" else "g1_sources_20261105"
        result.update(semantic_task_checker=None, original_checker=None,
                      missing_semantic_dependency="Source-specific use-action goal/controller/checker is not implemented")
    if candidate_root is not None:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", candidate_name):
            raise ValueError("Use a single plain candidate directory name")
        existing = Path(candidate_root) / ("clip_" + str(number)) / candidate_name
        if existing.exists():
            try:
                if family == "initial_state":
                    spec = initial_spec
                elif family == "use":
                    from prepare_arctic_g1_sources import preflight
                    spec = preflight(existing)
                else:
                    from prepare_arctic_g1_candidate import preflight
                    spec = preflight(existing)
                if (type(spec.get("number")) is not int or spec["number"] != number or
                        len(spec.get("joints", {})) != 73 or spec.get("base_mode") != "fixed"):
                    raise ValueError("Candidate clip or full articulated embodiment differs")
                if family == "use":
                    require(spec.get("schema_version") == "arctic.g1_source_candidate/1" and
                            spec.get("original_checker") is None and spec.get("task_checker") is None and
                            spec.get("task_outcome") == "NOT_EVALUABLE" and spec.get("source_action") == admission["action"],
                            "Source-use candidate invents or changes semantic task/checker scope")
                    identity = spec["source"]["source_sample"]
                    expected = next(row for row in read(root / "motion_player/index.json")["samples"] if row["number"] == number)
                    require(all(identity.get(key) == expected[key] for key in ("number", "dataset", "sample_id", "user_id", "action")) and
                            spec["source"].get("source_sha256") == admission["source_sha256"],
                            "Source-use candidate identity/source hash differs from selected audit")
                prepared = existing
                result["cpu_prepared_candidate"] = {"status": "PASS_FROZEN_CPU_INPUTS_ONLY",
                    "path": str(existing), "spec_sha256": sha(existing / "g1_candidate.json"),
                    "scene_sha256": spec["scene_sha256"], "robot_dofs": len(spec["joints"]),
                    "base_mode": spec["base_mode"], "runtime_root_pose_commands": False,
                    "runtime_object_commands": False, "motor_smoke_controls": "NOT_INGESTED"}
                result["status"] = "CPU_PREPARED_REQUIRES_PHYSICAL_CONTROLS_AND_TASK_ADAPTER"
                controls = {mode: motor_evidence(root, number, existing, spec, mode, isaac_lock=isaac_lock, family=family)
                            for mode in ("no_action", "joint_nudge")}
                healthy = [mode for mode, record in controls.items() if record["status"] == "PASS_RESET_STEP_ACTUATION_ONLY"]
                result["motor_interface_evidence"] = {"controls": controls, "healthy_modes": healthy,
                    "healthy_controls": len(healthy), "required_controls": 2,
                    "status": "PASS_RESET_STEP_ACTUATION_ONLY" if len(healthy) == 2 else "PARTIAL_OR_PENDING_MOTOR_EVIDENCE"}
                result["cpu_prepared_candidate"]["motor_smoke_controls"] = result["motor_interface_evidence"]["status"]
                if len(healthy) == 2:
                    result["status"] = "HEALTHY_G1_MOTOR_INTERFACE_REQUIRES_TASK_ADAPTER_AND_TASK_CONTROLS"
            except (ValueError, OSError, KeyError, ImportError) as exc:
                result["cpu_prepared_candidate"] = {"status": "STALE_OR_INVALID", "path": str(existing), "reason": str(exc)}
    commands = {"prepare": {"argv": [str(python), str(script), "prepare", "--root" if family in ("use", "initial_state") else "--resource-root", str(root),
                    "--number", str(number), "--out", str(attempt / "g1_scene")],
                    "status": "RESOLVED_NOT_EXECUTED", "starts_simulation": False},
                "preflight": {"argv": [str(python), str(script), "preflight", "--prepared", str(prepared)],
                    "status": "RESOLVED_NOT_EXECUTED", "starts_simulation": False}}
    for mode in ("no_action", "joint_nudge"):
        worker = [str(python), str(script), "control", "--prepared", str(prepared), "--mode", mode,
                  "--out", str(attempt / ("g1_motor_" + mode)), "--wall-seconds", "75"]
        guard = Path(resource_guard).absolute() if resource_guard else root / "scripts/run_v2d_guarded.py"
        if not resource_guard and not guard.is_file():
            guard = None
        if guard is not None and not guard.is_file():
            raise ValueError("The configured external resource guard is missing")
        if guard is not None and isaac_lock is None:
            raise ValueError("Record the resource guard's authoritative host shared lock")
        guarded = ([sys.executable, str(guard), "--out", str(attempt / ("g1_motor_" + mode + "_guard")),
                    "--timeout", "120", "--lock", str(isaac_lock), "--cwd", str(root), "--", *worker] if guard else None)
        commands["control_" + mode] = {
            "argv": guarded or (["flock", "--exclusive", str(isaac_lock), *worker] if isaac_lock else None),
            "worker_argv": worker, "host_shared_gpu_lock": str(isaac_lock) if isaac_lock else None,
            "status": "RESOLVED_NOT_EXECUTED" if isaac_lock else "BLOCKED_MISSING_HOST_SHARED_LOCK_BINDING",
            "external_resource_guard": ({"path": str(guard), "sha256": sha(guard),
                "owns_shared_gpu_lock": True, "second_flock_wrapper": False,
                "portable_dependency": guard == root / "scripts/run_v2d_guarded.py"}
                if guard else None),
            "mandatory_execution_preconditions": ["Host shared GPU lock held", "External RAM and wall-time process-group guard active",
                "Fresh output directory", "Candidate preflight unchanged"],
            "scope": "Motor/readback diagnostic; does not replace task engineering controls",
            "starts_simulation": True, "starts_model": False}
    result["commands"] = commands
    return result


def mounted_binding(root, number):
    if number not in registry.SUPPORTED:
        return {"status": "NO_REGISTERED_AUTONOMOUS_INTERFACE", "candidate": False,
                "missing": "No measured semantic/controller binding for this full source use recording"}
    identity = registry.entry(number)
    result = {"status": "REGISTERED_TEMPLATE", "candidate": identity["candidate"],
              "runtime_task_id": "v2d_clip" + str(number) + "_authored_grasp",
              "scope": "AUTHORED_MOUNTED_RIGHT_HAND_FIXTURE",
              "full_g1": False, "registry_blocker": identity["blocker"],
              "checker_config": "success_check/configs/task_configs/arctic/" + identity["sample_id"] + ".json",
              "checker_config_sha256": identity["config_sha256"]}
    if identity["candidate"]:
        try:
            _, _, _, binding = registry.source_binding(root, number)
            result["source_admission"] = {"status": "PASS_PINNED_SOURCE_ASSETS_ONLY",
                "native_receipt_file": binding.get("native_receipt_file"),
                "native_receipt_sha256": binding.get("native_receipt_sha256"),
                "source_sha256": binding.get("source_sha256"),
                "config_sha256": binding.get("config_sha256")}
        except (ValueError, OSError, KeyError, StopIteration, ImportError) as exc:
            result["source_admission"] = {"status": "BLOCKED", "reason": str(exc)}
    else:
        result["source_admission"] = {"status": "BLOCKED", "reason": identity["blocker"]}
    result["bindings"] = {
        "setup_reset": "scripts/arctic_grasp_physx.py:build_scene + initialize_passive_object_joint (one source reset)",
        "observation": "scripts/arctic_policy_env.py:ArcticPolicyEnvironment.observe",
        "action": "scripts/arctic_policy_env.py:ArcticPolicyEnvironment.execute",
        "termination": "scripts/arctic_grasp_physx.py:run_bounded_astra_loop; done or frozen budget exhaustion",
        "task_checker": "scripts/arctic_grasp_measurements.py:evaluate (original stable_grasp)",
        "physical_checker": "scripts/arctic_grasp_quality.py:check_trace_tail",
        "inference_audit": "scripts/audit_arctic_inference.py:audit",
        "source_profile_to_model": "MISSING_ARCTIC_RUNNER_BINDING",
        "g1_control": "MISSING_FULL_G1_ARM_HAND_CONTROL_BINDING",
    }
    hook = profile_hook(root)
    result["bindings"]["source_profile_to_model"] = hook["status"]
    result["public_profile_hook"] = hook
    return result


def make_interface(root, number, entry, source, progress, summary, attempt, cache, python, handoff_root=None,
                   g1_candidate_root=None, isaac_lock=None, resource_guard=None, g1_candidate_name="g1_candidate_20261105", source_audit=None):
    for key in ("dataset", "sample_id", "user_id", "action"):
        if (entry.get(key) != progress.get(key) or
                (key != "dataset" and entry.get(key) != source.get(key))):
            raise ValueError(f"Clip {number}: source identity mismatch in {key}")
    if entry["dataset"] != "arctic":
        raise ValueError("B06 must retain its exact ARCTIC ownership")
    resources = resource_inventory(root, source, cache)
    mounted = mounted_binding(root, number)
    g1 = g1_binding(root, number, attempt, python, candidate_root=g1_candidate_root, candidate_name=g1_candidate_name,
                    isaac_lock=isaac_lock, resource_guard=resource_guard, source_audit=source_audit)
    support = progress.get("source_persona_support", {})
    missing = ["Receipt-audited Astra task controller for the full G1 joint interface",
               "Source-specific task-positive, no-action and wrong-action physical controls",
               "Verify the source profile/context in the saved actual ARCTIC model request",
               "Independently calibrated source-user persona criteria and violating controls"]
    if not g1["implemented"]:
        missing.insert(0, "Full articulated G1 with attached-hand reset, measured actuation, and measured observation")
    if not support.get("candidate_count"):
        missing.append("No matched independent same-user/action support is available in the audited inventory")
    if number not in registry.SUPPORTED:
        missing.append("Complete semantic goal, action interface and numeric/contact checker for the source use sequence")
    if mounted.get("registry_blocker"):
        missing.append(mounted["registry_blocker"])
    if g1.get("source_admission", {}).get("status") == "BLOCKED":
        missing.append(g1["source_admission"]["reason"])
    if g1.get("full_source_motion_admission"):
        missing.append("Original full source-motion fidelity remains FAIL_NATIVE_LIMITS: " + g1["full_source_motion_admission"]["reason"])
    missing.extend("Resource " + item["status"] + ": " + item["path"]
                   for item in resources if item["status"] in ("MISSING", "MISMATCH"))
    enrichment = root / "data/enrichment100/arctic.json"
    if not enrichment.is_file():
        missing.append("Missing released user enrichment at data/enrichment100/arctic.json")
    profile_builder = root / ".runtime/v2d-profile/scripts/build_v2d_handoff.py"
    if not profile_builder.is_file():
        missing.append("Missing profile workflow at .runtime/v2d-profile/scripts/build_v2d_handoff.py")
    handoff = attempt / "handoff"
    commands = {"source_handoff": {"argv": [str(python), str(profile_builder), "--pilot-root", str(root),
                   "--staging-root", str(root), "--clip-ids", str(number), "--output-dir", str(handoff)],
                   "purpose": "Prepare public profile and separate private criteria; no simulation or model call",
                   "status": "RESOLVED_NOT_EXECUTED" if profile_builder.is_file() else "BLOCKED_MISSING_SCRIPT"},
                "full_g1_setup": None, "full_g1_reset": None, "full_g1_execute": None,
                "full_g1_score": None, "full_g1_replay": None}
    if g1["implemented"]:
        commands["full_g1_setup"] = g1["commands"]["prepare"]
        commands["full_g1_preflight"] = g1["commands"]["preflight"]
        commands["full_g1_diagnostic_initialize_and_readback"] = g1["commands"]["control_no_action"]
        commands["full_g1_diagnostic_joint_nudge"] = g1["commands"]["control_joint_nudge"]
    if number in registry.CANDIDATES:
        commands["mounted_fixture_build"] = {
            "argv": [str(python), str(root / "scripts/arctic_grasp_physx.py"), "--number", str(number),
                     "--build-only", "--out", str(attempt / "mounted_scene")],
            "purpose": "CPU preparation of the existing mounted-hand fixture; needs its USD/numeric runtime",
            "status": "RESOLVED_NOT_EXECUTED", "full_g1": False}
    task_package = (g1["worker_script"] if g1["implemented"] else
                    "scripts/arctic_astra_run.py" if number in registry.SUPPORTED else "")
    exported_profile = None
    if handoff_root is not None:
        profile_path = Path(handoff_root) / ("clip_" + str(number)) / "policy_input.json"
        data, raw = load_public_handoff(profile_path, number, root)
        private_path = profile_path.with_name("criteria.private.json")
        contract = read(private_path)
        if contract.get("status") != "NOT_EVALUATED":
            raise ValueError("A handoff export cannot assert a calibrated source-persona result")
        exported_profile = {"status": "VALIDATED_PUBLIC_HANDOFF_NOT_YET_BOUND_TO_ARCTIC_REQUEST",
            "public_policy_input": str(profile_path), "sha256": hashlib.sha256(raw).hexdigest(),
            "private_criteria": str(private_path), "private_criteria_sha256": sha(private_path),
            "binding": data["binding"], "released_attribute_count": len(data["profile"].get("attributes", {})),
            "admissible_support_inventory_count": len(data["support"]),
            "matched_object_action_calibrated_support": False,
            "source_persona_status": "NOT_EVALUATED"}
    if g1["status"] == "BLOCKED_SOURCE_ADMISSION_BEFORE_PHYSICS":
        interface_status = "BLOCKED_SOURCE_ADMISSION_BEFORE_PHYSICS"
    elif number not in registry.SUPPORTED and g1["implemented"]:
        interface_status = "PARTIAL_G1_JOINT_INTERFACE_REQUIRES_SOURCE_USE_CONTROLLER_AND_SEMANTIC_CHECKER"
    elif number not in registry.SUPPORTED:
        interface_status = "MISSING_SOURCE_TASK_CONTROLLER_AND_SEMANTIC_CHECKER"
    elif number not in registry.CANDIDATES:
        interface_status = "BLOCKED_SOURCE_ADMISSION_BEFORE_PHYSICS"
    elif g1["implemented"]:
        interface_status = "PARTIAL_G1_JOINT_INTERFACE_REQUIRES_TASK_ADAPTER_AND_CONTROLS"
    else:
        interface_status = "MISSING_FULL_G1_CONTROL_BINDING"
    return {"schema_version": SCHEMA, "clip_id": number, "owner": OWNER,
            "source": {key: entry[key] for key in ("dataset", "sample_id", "user_id", "action")},
            "source_clip_id_is_runtime_task_id": False,
            "task_package": task_package, "required_embodiment": "FULL_ARTICULATED_UNITREE_G1_WITH_ATTACHED_HANDS",
            "task_package_status": ("CANDIDATE_SCENE_JOINT_INTERFACE_NOT_YET_ASTRA_TASK" if g1["implemented"] else
                                    "LEGACY_MOUNTED_HAND_ONLY" if task_package else "MISSING"),
            "interface_status": interface_status,
            "environment_status": ("PASS_RESET_STEP_ACTUATION_ONLY"
                                   if (g1.get("motor_interface_evidence") or {}).get("status") == "PASS_RESET_STEP_ACTUATION_ONLY"
                                   else "CPU_PREPARED_REQUIRES_PHYSICAL_CONTROLS"
                                   if (g1.get("cpu_prepared_candidate") or {}).get("status") == "PASS_FROZEN_CPU_INPUTS_ONLY"
                                   else "NOT_EVALUATED"), "task_success": "NOT_EVALUATED",
            "source_persona_success": "NOT_EVALUATED", "physical_quality": "NOT_EVALUATED",
            "astra_status": "NOT_RUN_CURRENT_HANDOFF", "model": "gpt-6-astra", "reasoning_effort": "medium",
            "seed": "UNSEEDED_NOT_RUN", "mounted_fixture": mounted,
            "full_g1_candidate": g1,
            "historical_mounted_fixture_results": legacy_result(number, summary),
            "source_resources": resources,
            "prepared_profile_handoff": exported_profile,
            "source_profile": {"anonymous_user_id": entry["user_id"],
                "released_metadata_field_names": source.get("available_user_metadata", []),
                "support_candidate_count": support.get("candidate_count", 0),
                "support_status": support.get("status", "NOT_VALIDATED"),
                "chronology": support.get("chronology", "UNKNOWN"),
                "support_candidates_are_validated_persona_targets": False,
                "enrichment_path": "data/enrichment100/arctic.json"},
            "frozen_source_conditions_unchanged": True,
            "criteria": {"task": mounted.get("checker_config"),
                "task_scope": mounted.get("scope", "MISSING_SEMANTIC_TASK_CONTRACT"),
                "source_persona": {"status": "NOT_EVALUATED", "measurement_path": None,
                    "target": None, "tolerance": None,
                    "missing": "Independent source-user measurement and calibrated transfer to G1"},
                "physical": "scripts/arctic_grasp_quality.py" if number in registry.SUPPORTED else None},
            "commands": commands, "remaining_issue": missing,
            "prior_per_clip_remaining_work": progress.get("remaining_work", []),
            "actual_model_requests": [], "executed_actions": [], "measured_trace": None,
            "checker_outputs": [], "replay_path": None,
            "published_credentials_or_raw_source_profiles": False}


def build(root, output_dir, reports_dir, *, attempt_name="readiness_20261105", python=sys.executable,
          handoff_root=None, handoff_command=None, g1_candidate_root=None, isaac_lock=None, resource_guard=None,
          g1_candidate_name="g1_candidate_20261105"):
    root = Path(root).absolute()
    output_dir, reports_dir = Path(output_dir).absolute(), Path(reports_dir).absolute()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", attempt_name) or attempt_name in (".", ".."):
        raise ValueError("Use a single plain attempt name")
    output_dir.resolve().relative_to((root / "outputs/v2d_tasks").resolve())
    reports_dir.resolve().relative_to(root.resolve())
    index = read(root / "motion_player/index.json")
    progress = read(root / "reports/claims/B06/progress.json")
    summary = read(root / "reports/claims/B06/completed_results_summary.json")
    manifest = read(root / "manifests/arctic.json")
    if manifest.get("dataset") != "arctic":
        raise ValueError("Expected the released ARCTIC source manifest")
    entries = indexed(index["samples"], "number", ids=IDS)
    rows = indexed(progress["samples"], "number", ids=IDS)
    sources = indexed(manifest["samples"], "sample_id")
    if set(entries) != set(IDS) or set(rows) != set(IDS) or set(progress["claimed_ids"]) != set(IDS):
        raise ValueError("Expected exactly the 50 existing B06 clip IDs 404–453")
    source_audit = source_admission_audit(root)
    batch = output_dir / ("B06_" + attempt_name)
    attempts = {n: output_dir / ("clip_" + str(n)) / attempt_name for n in IDS}
    if batch.exists() and (not batch.is_dir() or batch.is_symlink()):
        raise ValueError("Expected a normal batch directory for the preserved handoff export")
    # A source handoff may already exist in this batch. Protect every file this
    # command owns while leaving that export, logs and launch receipts intact.
    destinations = [batch / "summary.json", batch / "results.csv",
                    *(reports_dir / ("clip_" + str(n) + ".md") for n in IDS), *attempts.values()]
    if any(path.exists() or path.is_symlink() for path in destinations):
        raise ValueError("All attempt, batch and per-ID report paths must be fresh; no evidence is overwritten")
    cache, interfaces = {}, []
    for n in IDS:
        entry = entries[n]
        if entry["sample_id"] not in sources:
            raise ValueError("Missing exact source manifest row for clip " + str(n))
        interfaces.append(make_interface(root, n, entry, sources[entry["sample_id"]], rows[n], summary,
                                         attempts[n], cache, python, handoff_root, g1_candidate_root, isaac_lock,
                                         resource_guard, g1_candidate_name, source_audit))
    batch.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    csv_rows = []
    for interface in interfaces:
        number = interface["clip_id"]
        attempt = attempts[number]
        path = attempt / "task_interface.json"
        write(path, interface)
        criteria_path = attempt / "source_persona_criteria.json"
        write(criteria_path, {"schema_version": SCHEMA, "clip_id": number,
              "source": interface["source"], **interface["criteria"]["source_persona"],
              "support_candidate_count": interface["source_profile"]["support_candidate_count"]})
        report_path = reports_dir / ("clip_" + str(number) + ".md")
        report = (f"# B06 clip {number}: {interface['source']['action']}\n\n"
                  f"Owner: {OWNER}. Source: `{interface['source']['sample_id']}`; exact anonymous user: "
                  f"`{interface['source']['user_id']}`.\n\n"
                  "Current G1 handoff: task **NOT_EVALUATED**, source persona **NOT_EVALUATED**, "
                  "physical quality **NOT_EVALUATED**, Astra **NOT_RUN_CURRENT_HANDOFF**.\n\n"
                  f"Engineering environment: **{interface['environment_status']}**; "
                  f"accepted motor diagnostics: {interface['full_g1_candidate'].get('motor_interface_evidence', {}).get('healthy_controls', 0)}/2.\n\n"
                  f"[Task interface and resolved commands]({path}) · [Persona criterion gap]({criteria_path})\n\n"
                  f"Historical mounted-hand results retained: {len(interface['historical_mounted_fixture_results'])}. "
                  "Their configuration and evidence hashes are recorded separately in the interface.\n\n"
                  "Remaining work:\n\n" + "\n".join("- " + item for item in interface["remaining_issue"]) + "\n")
        with report_path.open("x") as stream:
            stream.write(report)
        csv_rows.append(dict(zip(CSV_FIELDS, [number, "arctic", OWNER, interface["task_package"],
                    interface["interface_status"], interface["environment_status"], interface["task_success"],
                    interface["source_persona_success"], interface["physical_quality"], interface["astra_status"],
                    str(criteria_path), str(path), "", " | ".join(interface["remaining_issue"])])))
    with (batch / "results.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader(); writer.writerows(csv_rows)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True,
                                         stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    result = {"schema_version": SCHEMA, "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "batch": "B06", "owner": OWNER, "clip_ids": list(IDS), "clips": len(interfaces),
              "source_commit": commit, "current_protocol_completed": 0,
              "task_success": "NOT_EVALUATED", "source_persona_success": "NOT_EVALUATED",
              "actual_astra_calls_started": 0, "new_simulations_started": 0,
              "historical_reported_mounted_fixture_pass_ids": [i["clip_id"] for i in interfaces if i["historical_mounted_fixture_results"]],
              "registered_mounted_fixture_ids": list(registry.SUPPORTED),
              "eligible_mounted_fixture_ids": list(registry.CANDIDATES),
              "implemented_full_g1_candidate_interface_ids": [i["clip_id"] for i in interfaces if i["full_g1_candidate"]["implemented"]],
              "cpu_prepared_full_g1_candidate_ids": [i["clip_id"] for i in interfaces
                    if (i["full_g1_candidate"].get("cpu_prepared_candidate") or {}).get("status") == "PASS_FROZEN_CPU_INPUTS_ONLY"],
              "healthy_motor_interface_ids": [i["clip_id"] for i in interfaces
                    if i["environment_status"] == "PASS_RESET_STEP_ACTUATION_ONLY"],
              "accepted_motor_diagnostics": sum(i["full_g1_candidate"].get("motor_interface_evidence", {}).get("healthy_controls", 0)
                                                for i in interfaces),
              "source_binding_audit": ({key: value for key, value in source_audit.items() if key != "rows"}
                                       if source_audit is not None else None),
              "source_admission_blocked_ids": [i["clip_id"] for i in interfaces
                    if i["full_g1_candidate"]["status"] == "BLOCKED_SOURCE_ADMISSION_BEFORE_PHYSICS"],
              "full_source_motion_admission_blocked_ids": sorted(SOURCE_BLOCKED_IDS) if source_audit is not None else [],
              "implemented_source_use_joint_interface_ids": [i["clip_id"] for i in interfaces
                    if i["full_g1_candidate"].get("source_action_family") in ("use", "initial_state") and i["full_g1_candidate"]["implemented"]],
              "initial_state_autonomous_interface_ids": [i["clip_id"] for i in interfaces
                    if i["full_g1_candidate"].get("source_action_family") == "initial_state" and i["full_g1_candidate"]["implemented"]],
              "public_profile_hook": profile_hook(root),
              "results_csv": str(batch / "results.csv"), "reports_dir": str(reports_dir),
              "source_handoff_root": str(Path(handoff_root).absolute()) if handoff_root else None,
              "source_handoff_preparation_command": handoff_command,
              "generator_sha256": sha(__file__),
              "inputs": {name: sha(root / name) for name in ["motion_player/index.json", "manifests/arctic.json",
                        "reports/claims/B06/progress.json", "reports/claims/B06/completed_results_summary.json"]},
              "acceptance": "IN_PROGRESS; each clip requires measured G1 controls and an actual Medium episode; missing source-persona evidence stays NOT_EVALUATED"}
    write(batch / "summary.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reports-dir", type=Path, required=True)
    parser.add_argument("--attempt-name", default="readiness_20261105")
    parser.add_argument("--python", default=sys.executable, help="Configured CPU interpreter for preparation, not proof of Isaac readiness")
    parser.add_argument("--handoff-root", type=Path, help="Existing batch handoff containing clip_ID directories")
    parser.add_argument("--handoff-command-json", type=Path, help="Optional recorded preparation argv; no command is executed")
    parser.add_argument("--g1-candidate-root", type=Path, help="Existing per-clip candidate root; validates exact clip/spec/asset hashes")
    parser.add_argument("--g1-candidate-name", default="g1_candidate_20261105", help="Exact candidate folder, e.g. g1_candidate_20261105_v3")
    parser.add_argument("--isaac-lock", type=Path, help="Authoritative host shared GPU lock, never a new worktree-specific lock")
    parser.add_argument("--resource-guard", type=Path, help="Existing external process-group RAM/wall guard that itself owns the recorded shared GPU lock")
    args = parser.parse_args(argv)
    command = read(args.handoff_command_json) if args.handoff_command_json else None
    if command is not None and (not isinstance(command, list) or not command or
                                any(not isinstance(value, str) for value in command)):
        parser.error("Preparation command must be a nonempty JSON argv list")
    result = build(args.root, args.output_dir, args.reports_dir, attempt_name=args.attempt_name,
                   python=args.python, handoff_root=args.handoff_root, handoff_command=command,
                   g1_candidate_root=args.g1_candidate_root, isaac_lock=args.isaac_lock,
                   resource_guard=args.resource_guard, g1_candidate_name=args.g1_candidate_name)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
