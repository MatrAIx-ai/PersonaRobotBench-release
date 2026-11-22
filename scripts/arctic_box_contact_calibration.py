"""Measured force-sign calibration by total articulated-box momentum balance.

The masses and world COM velocities of both native parts are summed, so hinge
constraint forces are internal and cancel. All external contact point forces
and native gravity are measured/frozen. This creates a sensor calibration
receipt, never a task success or policy result.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np

import analyze_arctic_box_use_contacts as diagnostic
import arctic_g1_box_use_sensors as sensors
import prepare_arctic_g1_candidate as base
from arctic_trace_io import iter_trace

VERSION = "arctic.box_total_momentum_sign_calibration/1"
THRESHOLDS = {"minimum_component_impulse_Ns": .001,
    "maximum_relative_component_balance_residual": .05,
    "minimum_wrong_sign_relative_residual": .5,
    "maximum_relative_mirrored_force_residual": .05}


def require(value, message):
    if not value: raise ValueError(message)


def measurement_abi_sha256(source_path=None):
    # The calibration loader may gain new supported evidence methods while the
    # exact physical readback, frame transforms and point-force math stay fixed.
    objects = (sensors.array, sensors.compact_buffer, sensors.point_contacts,
               sensors.sensor_spec, sensors.BoxUseReader)
    if source_path is None:
        text = [inspect.getsource(obj).strip() for obj in objects]
    else:
        source = Path(source_path).read_text(); tree = ast.parse(source)
        nodes = {node.name: node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
        text = [ast.get_source_segment(source, nodes[obj.__name__]).strip() for obj in objects]
    return hashlib.sha256("\n".join(text).encode()).hexdigest()


def measure(frames, spec, gravity):
    gravity = np.asarray(gravity, dtype=float)
    require(gravity.shape == (3,) and np.isfinite(gravity).all(), "Finite native world gravity required")
    rows = {(n, f): {"normal_sign": n, "friction_sign": f, "residual_sum_Ns": 0., "residual_max_Ns": 0.}
            for n in (-1, 1) for f in (-1, 1)}
    integrals = {"normal": 0., "friction": 0.}; previous = None
    count = robot_points = 0; mirror_max = maximum_force = 0.; masses = None; first_t = last_t = None
    for frame in frames:
        require(frame.get("valid") is True, "Calibration needs valid actual body/contact readbacks at every callback")
        row = diagnostic.frame_quantities(frame, spec)
        actual_masses = {path: frame["object_bodies"][path]["mass_kg"] for path in spec["object_bodies"]}
        require(all(np.isfinite(v) and v > 0 for v in actual_masses.values()), "Actual native positive part masses required")
        if previous is None:
            require(row["callback"] == 1, "Calibration stream must begin with first post-reset physics callback")
            masses = actual_masses; first_t = row["t"]
        else:
            require(actual_masses == masses, "Actual part masses changed")
            dt = row["t"] - previous["t"]
            require(row["callback"] == previous["callback"] + 1 and abs(dt - spec["physics_dt_s"]) <= 1e-7,
                    "Calibration stream must retain every actual callback")
            expected = row["momentum"] - previous["momentum"] - sum(masses.values()) * gravity * dt
            for component in integrals: integrals[component] += float(np.linalg.norm(row[component])) * dt
            for (n, f), item in rows.items():
                error = float(np.linalg.norm(expected - dt * (n * row["normal"] + f * row["friction"])))
                item["residual_sum_Ns"] += error; item["residual_max_Ns"] = max(item["residual_max_Ns"], error)
        previous = row; last_t = row["t"]; count += 1; robot_points += row["robot_patch_count"]
        mirror_max = max(mirror_max, float(np.linalg.norm(row["mirrored_residual"])))
        maximum_force = max(maximum_force, float(np.linalg.norm(row["normal"])) + float(np.linalg.norm(row["friction"])))
    require(count >= 2, "At least two actual physics callbacks required")
    return {"frames": count, "duration_s": last_t - first_t, "native_part_masses_kg": masses,
        "gravity_world_m_s2": gravity.tolist(), "impulse_norm_integrals_Ns": integrals,
        "sign_hypotheses": sorted(rows.values(), key=lambda r: r["residual_sum_Ns"]),
        "mirrored_action_reaction_residual_max_N": mirror_max,
        "maximum_contact_force_norm_N": maximum_force,
        "robot_contact_points": robot_points}


def assess(metrics, thresholds=THRESHOLDS):
    hypotheses = metrics["sign_hypotheses"]; best = hypotheses[0]
    checks = {"no_unmeasured_robot_actuation_contact": metrics["robot_contact_points"] == 0,
        "mirrored_support_action_reaction": metrics["mirrored_action_reaction_residual_max_N"] <=
            thresholds["maximum_relative_mirrored_force_residual"] * max(metrics["maximum_contact_force_norm_N"], 1e-9)}
    components = {}
    for component, other in (("normal", "friction"), ("friction", "normal")):
        impulse = metrics["impulse_norm_integrals_Ns"][component]
        sign = best[component + "_sign"]
        alternative = next(r for r in hypotheses if r[component + "_sign"] == -sign and r[other + "_sign"] == best[other + "_sign"])
        relative = best["residual_sum_Ns"] / max(impulse, 1e-30)
        wrong_relative = alternative["residual_sum_Ns"] / max(impulse, 1e-30)
        checks[component + "_observable"] = impulse >= thresholds["minimum_component_impulse_Ns"]
        checks[component + "_momentum_balance"] = relative <= thresholds["maximum_relative_component_balance_residual"]
        checks[component + "_sign_identified"] = wrong_relative >= thresholds["minimum_wrong_sign_relative_residual"]
        components[component] = {"force_on_object_sign": sign, "measured_impulse_norm_integral_Ns": impulse,
            "relative_momentum_balance_residual": relative, "opposite_sign_relative_residual": wrong_relative}
    return {"status": "PASS_MEASURED_ARTICULATED_TOTAL_MOMENTUM_BALANCE" if all(checks.values()) else "NOT_VALIDATED",
            "checks": checks, "components": components, "thresholds": dict(thresholds)}


def healthy_guard(path):
    guard = json.loads(Path(path).read_text())
    require(guard.get("schema_version") == "v2d.control_resource_guard/1" and guard.get("status") == "exited"
        and guard.get("child_exit_code") == 0 and guard.get("stop_reason") is None
        and not guard.get("cleanup_errors") and not guard.get("cleanup", {}).get("remaining"),
        "Independent resource guard did not record a healthy worker exit")
    return guard


def frozen_job(folder):
    """Historical actual jobs remain auditable after a new loader is committed."""
    folder = Path(folder).resolve(strict=True); job = json.loads((folder / "job.json").read_text())
    require(job.get("schema_version") == "arctic.g1_box_use_job/1" and job.get("mode") == "no_action"
        and job.get("model_calls_allowed") == 0 and job.get("motor_plan") is None and job.get("sign_calibration") is None,
        "Require the original independently uncalibrated no-action job")
    snapshots = job["worker_source_snapshots"]
    for record in snapshots:
        require(base.artifact(record["path"]) == record, "Immutable historical producer snapshot changed")
    for record in job["worker_sources"]:
        require(any(r["sha256"] == record["sha256"] and r["bytes"] == record["bytes"] for r in snapshots),
                "Historical producer bytes are not recoverable from the frozen job")
    for key in ("candidate_spec", "contract", "worker_snapshot"):
        record = job[key]; require(base.artifact(record["path"]) == record, "Historical calibration input changed")
    return job


def create_receipt(job_directory, episode_directory, guard_path, output):
    from pxr import Usd, UsdPhysics
    folder = Path(job_directory).resolve(strict=True); episode = Path(episode_directory).resolve(strict=True)
    job = frozen_job(folder); guard = healthy_guard(guard_path)
    report_file = episode / "verification.json"; report = json.loads(report_file.read_text())
    require(report.get("status") == "PHYSICAL_CONTROL_COMPLETED" and report.get("model_calls") == 0
        and report.get("job") == base.artifact(folder / "job.json") and report.get("force_sign_calibrated") is False,
        "Require the actual independent uncalibrated physical sensor run")
    for key in ("object_pose_commands_after_reset", "object_velocity_commands_after_reset", "object_force_commands_after_reset", "object_drive_targets_after_reset"):
        require(report.get(key) == 0, "Source episode contains unmeasured object assistance")
    require(report["object_initialization"]["status"] == "PASS_DECLARED_RESET", "Source reset fidelity failed")
    require(str(episode) in guard["command"] and str(folder) in guard["command"], "Healthy guard belongs to another job/episode")
    spec = json.loads(Path(job["candidate_spec"]["path"]).read_text())
    scene = Path(job["candidate_directory"]) / spec["scene"]
    require(base.digest(scene) == spec["scene_sha256"], "Frozen source scene changed")
    stage = Usd.Stage.Open(str(scene)); physics = [UsdPhysics.Scene(p) for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
    require(len(physics) == 1, "One exact native gravity source required")
    direction = np.asarray(physics[0].GetGravityDirectionAttr().Get(), dtype=float)
    gravity = direction * physics[0].GetGravityMagnitudeAttr().Get()
    require(abs(float(np.linalg.norm(direction)) - 1.) <= 1e-7, "Native gravity direction is not unit length")
    external = [str(p.GetPath()) for p in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies())
        if p.HasAPI(UsdPhysics.CollisionAPI) and not str(p.GetPath()).startswith(("/World/Object/", "/World/Robot/"))
        and str(p.GetPath()) != "/World/Table"]
    require(not external, "Other unmeasured external collision bodies invalidate total momentum calibration")
    trace = episode / report["trace_file"]
    require(base.digest(trace) == report["trace_sha256"], "Actual raw calibration stream changed")
    metrics = measure(iter_trace(trace), job["sensors"], gravity)
    require(metrics["frames"] == report["trace_frames"] == report["physical_step_callback_count"], "Raw callback coverage differs from actual runtime")
    for path, actual in metrics["native_part_masses_kg"].items():
        mass = UsdPhysics.MassAPI(stage.GetPrimAtPath(path)).GetMassAttr().Get()
        require(mass is not None and abs(actual - mass) <= 1e-6, "Actual component mass differs from frozen native CAD")
    verdict = assess(metrics)
    old_sensor = next(r for r in job["worker_sources"] if Path(r["path"]).name == "arctic_g1_box_use_sensors.py")
    old_sensor_snapshot = next(r for r in job["worker_source_snapshots"] if r["sha256"] == old_sensor["sha256"])
    require(measurement_abi_sha256(old_sensor_snapshot["path"]) == measurement_abi_sha256(),
            "Historical raw reader and current contact measurement math differ")
    evidence = [base.artifact(path) for path in (folder / "job.json", report_file, trace, guard_path, scene,
        job["candidate_spec"]["path"], job["contract"]["path"], __file__, diagnostic.__file__)]
    evidence += job["worker_source_snapshots"] + [job["worker_snapshot"]]
    sdk = Path("/home/haodi-hu/Desktop/isaacsim-6.0.0/exts/isaacsim.core.experimental.prims/isaacsim/core/experimental/prims/impl/rigid_prim.py")
    evidence.append(base.artifact(sdk))
    receipt = {"schema_version": VERSION, **verdict,
        "method": "native_two_part_articulated_box_total_world_momentum_balance_with_mirrored_support",
        "physical_basis": "Native bottom and top masses times measured world COM velocities are summed; internal hinge constraint forces cancel. The only external forces are native gravity and completely measured contact point forces. Contact impulses belong to the completed callback and are integrated without decimation.",
        "sensor_measurement_abi_sha256": measurement_abi_sha256(),
        "raw_sensor_source": old_sensor, "raw_sensor_snapshot": old_sensor_snapshot,
        "measured_job_directory": str(folder), "measured_episode_directory": str(episode),
        "sdk_force_api_source": base.artifact(sdk), "physics_dt_s": spec["physics_dt_s"],
        "metrics": metrics, "evidence_files": evidence, "healthy_guard": str(Path(guard_path).resolve()),
        "producer": base.artifact(__file__), "task_success_implied": False, "source_persona_outcome": "NOT_VALIDATED",
        "threshold_scope": "Sensor-sign identifiability and conservation diagnostics, independent of Astra predictions or task success. The5% balance tolerance and1mNs observability floor were already declared by the raw sensor loader before this run; opposite-sign separation is additionally explicit here."}
    output = Path(output).absolute(); require(not output.exists(), "Use a fresh measured calibration receipt")
    base.save(output, receipt)
    return receipt


def verify_original_record(record, historical_sources=None):
    """Allow exact saved Python code only; all data/SDK paths remain strict."""
    try:
        if base.artifact(record["path"]) == record: return record["path"]
    except FileNotFoundError: pass
    logical = Path(record["path"])
    root = Path(__file__).resolve().parents[1]
    require(historical_sources is not None and str(logical) in historical_sources
        and logical.suffix == ".py" and logical.is_relative_to(root), "Original calibration evidence changed")
    saved = historical_sources[str(logical)]
    require(base.artifact(saved["path"]) == saved and all(saved[k] == record[k] for k in ("sha256", "bytes")),
            "Historical calibration producer bytes differ from the original evidence")
    return saved["path"]


def validate_receipt(path, *, historical_sources=None):
    value = json.loads(Path(path).read_text())
    require(value.get("schema_version") == VERSION and value.get("method") == "native_two_part_articulated_box_total_world_momentum_balance_with_mirrored_support",
            "Wrong articulated-box calibration method")
    require(value.get("status") == "PASS_MEASURED_ARTICULATED_TOTAL_MOMENTUM_BALANCE" and assess(value["metrics"]) ==
            {k: value[k] for k in ("status", "checks", "components", "thresholds")}, "Measured calibration does not pass the unchanged sign criteria")
    require(value.get("sensor_measurement_abi_sha256") == measurement_abi_sha256(), "Actual sensor readback/math implementation changed")
    require(value.get("sensor_measurement_abi_sha256") == measurement_abi_sha256(value["raw_sensor_snapshot"]["path"]),
            "Historical physical reader differs from the current measurement implementation")
    require(value.get("producer", {}).get("path") == str(Path(__file__).resolve()), "Calibration producer logical identity changed")
    verify_original_record(value["producer"], historical_sources)
    for record in value["evidence_files"]:
        verify_original_record(record, historical_sources)
    healthy_guard(value["healthy_guard"])
    job = frozen_job(value["measured_job_directory"])
    episode = Path(value["measured_episode_directory"]); report = json.loads((episode / "verification.json").read_text())
    actual_metrics = measure(iter_trace(episode / report["trace_file"]), job["sensors"], value["metrics"]["gravity_world_m_s2"])
    require(actual_metrics == value["metrics"], "Stored calibration measurements differ from the actual raw trace")
    return value


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("create"); a.add_argument("--job", type=Path, required=True); a.add_argument("--episode", type=Path, required=True)
    a.add_argument("--guard", type=Path, required=True); a.add_argument("--out", type=Path, required=True)
    a = sub.add_parser("validate"); a.add_argument("--receipt", type=Path, required=True)
    a = p.parse_args(argv)
    r = create_receipt(a.job, a.episode, a.guard, a.out) if a.command == "create" else validate_receipt(a.receipt)
    print(json.dumps({"status": r["status"], "components": r["components"], "task_success_implied": False}))


if __name__ == "__main__": main()
