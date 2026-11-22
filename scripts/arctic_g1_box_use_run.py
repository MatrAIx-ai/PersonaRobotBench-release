"""Frozen zero-model full-G1 box-use controls and raw sensor calibration jobs.

This worker measures a separately authored435 open/hold/reclose subtask. It
never reports an absent original source-use checker as PASS. No model calls are
implemented. The parent must own the shared GPU lock and resource guard.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

import arctic_box_use_contract as contract
import arctic_g1_box_use_sensors as sensors
import arctic_g1_reset as reset
import arctic_grasp_physx as native
import prepare_arctic_g1_candidate as base
import prepare_arctic_g1_sources as sources
import audit_arctic_g1_initial_collisions as complete_geometry
from arctic_trace_io import iter_trace, open_trace

VERSION = "arctic.g1_box_use_job/1"
MODES = ("no_action", "wrong_action", "positive", "sensor_calibration")


def read(path):
    value = json.loads(Path(path).read_text()); json.dumps(value, allow_nan=False); return value


def validate_plan(value, candidate):
    if not isinstance(value, dict) or set(value) != {"schema_version", "steps"} or value["schema_version"] != "arctic.g1_joint_motor_plan/1":
        raise ValueError("Use an explicit native robot joint motor plan")
    if not isinstance(value["steps"], list) or not 1 <= len(value["steps"]) <= 80:
        raise ValueError("Use1..80 bounded robot motor waypoints")
    command = dict(candidate["initial_joint_positions_rad"]); seconds = 0.
    for action in value["steps"]:
        command, steps = base.validate_action(action, candidate["joints"], command, dt=candidate["physics_dt_s"])
        seconds += steps * candidate["physics_dt_s"]
    if seconds > 177.: raise ValueError("Plan plus fixed initial/final holds exceeds180simseconds")
    return {"schema_version": value["schema_version"], "steps": value["steps"], "declared_action_time_s": seconds}


def geometry_screen(stage, candidate):
    """Include instance proxies; broad input AABBs are an authoring check only."""
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy", "guide"], False, True)
    def enabled(p):
        return p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is not False
    def bounds(p):
        box = cache.ComputeWorldBound(p).ComputeAlignedBox()
        if box.IsEmpty(): raise ValueError("Enabled collider has empty bounds: " + str(p.GetPath()))
        low, high = np.asarray(box.GetMin()), np.asarray(box.GetMax())
        if not np.isfinite(low).all() or not np.isfinite(high).all():
            raise ValueError("Enabled collider has nonfinite bounds: " + str(p.GetPath()))
        return low, high
    others = []
    for root in ("/World/Object", "/World/Table"):
        for p in Usd.PrimRange(stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies()):
            if enabled(p):
                low, high = bounds(p)
                others.append((str(p.GetPath()), low, high))
    overlaps = []; count = 0
    for p in Usd.PrimRange(stage.GetPrimAtPath(candidate["robot_path"]), Usd.TraverseInstanceProxies()):
        if not enabled(p): continue
        low, high = bounds(p); count += 1
        for name, other_low, other_high in others:
            extent = np.minimum(high, other_high) - np.maximum(low, other_low)
            if np.all(extent > 1e-9): overlaps.append({"robot_collider": str(p.GetPath()), "other_collider": name, "extent_m": extent.tolist()})
    return {"robot_colliders_checked_including_instance_proxies": count, "object_and_table_colliders": len(others),
            "ignored_enabled_geometry": 0,
            "potential_overlaps": overlaps, "scope": "All-purpose enabled input AABBs including guide and instance proxies; measured reset/contact validation still required"}


def qualify_complete_audit(report, prepared, candidate, auditor_source):
    """Require complete input-geometry separation, not AABB overlap labels."""
    prepared = Path(prepared).resolve(strict=True)
    expected_spec = base.digest(prepared / "g1_candidate.json")
    if (report.get("schema_version") != "arctic.g1_complete_initial_input_collision_audit/1"
        or report.get("number") != candidate["number"] or report.get("candidate") != str(prepared)
        or report.get("candidate_spec_sha256") != expected_spec or report.get("scene_sha256") != candidate["scene_sha256"]
        or report.get("audit_source_sha256") != auditor_source["sha256"]):
        raise ValueError("Complete collision audit source/candidate/scene binding differs")
    if any(not isinstance(report.get(key), list) for key in ("unsupported_enabled_colliders", "ambiguous_pairs",
            "narrow_phase_positive_overlap_pairs", "boundary_touch_pairs", "narrow_phase_diagnostics")):
        raise ValueError("Complete collision audit must retain every explicit result list")
    if (report.get("status") != "NO_POSITIVE_VOLUME_ROBOT_SCENE_INPUT_OVERLAP"
        or report.get("enabled_colliders") != 91 or report.get("robot_colliders") != 88 or report.get("scene_colliders") != 3
        or report.get("tested_robot_scene_pairs") != 264 or report.get("ignored_enabled_geometry_count") != 0
        or report.get("unsupported_enabled_colliders") or report.get("ambiguous_pairs")
        or report.get("narrow_phase_positive_overlap_pairs") or report.get("boundary_touch_pairs")
        or report.get("purpose_filter_used") is not False or report.get("instance_proxies_included") is not True):
        raise ValueError("Complete collision audit is intersecting, incomplete or unresolved")
    pairs = report.get("narrow_phase_diagnostics")
    if not isinstance(pairs, list) or len(pairs) != report.get("broad_phase_overlap_pairs"):
        raise ValueError("Every AABB candidate needs a retained complete narrow-phase proof")
    for pair in pairs:
        inner, outer = pair.get("inner_intersection_radius_m"), pair.get("outer_intersection_radius_m")
        if (pair.get("result") != "SEPARATED_AFTER_NARROW_PHASE" or
            type(inner) not in (int, float) or type(outer) not in (int, float) or
            not math.isfinite(inner) or not math.isfinite(outer) or outer >= -1e-7 or inner > outer + 1e-7):
            raise ValueError("AABB overlap lacks a certified separating outer-hull proof")
    return {"status": "PASS_COMPLETE_INITIAL_INPUT_GEOMETRY", "enabled_colliders": 91,
        "certified_separated_broad_phase_pairs": len(pairs),
        "scope": "Initial native input geometry only; physical/reset/runtime task controls remain required"}


def prepare(prepared, goal_file, output, *, mode, motor_plan=None, sign_calibration=None):
    from pxr import Usd
    if mode not in MODES: raise ValueError("Unknown box-use engineering mode")
    if (mode == "no_action") != (motor_plan is None):
        raise ValueError("No-action has no plan; all other engineering modes require an explicit native motor plan")
    candidate = sources.preflight(prepared)
    goal = read(goal_file); contract.preflight(goal)
    if goal["number"] != 435 or candidate["number"] != 435: raise ValueError("First source-specific use worker is435only")
    calibration = sensors.load_calibration(sign_calibration)
    plan = None if motor_plan is None else validate_plan(read(motor_plan), candidate)
    stage = Usd.Stage.Open(str(Path(prepared).resolve() / candidate["scene"]))
    binding = sensors.sensor_spec(stage, candidate, goal)
    screen = geometry_screen(stage, candidate)
    audit_source = base.artifact(complete_geometry.__file__)
    complete_audit = complete_geometry.audit(prepared)
    qualification = qualify_complete_audit(complete_audit, prepared, candidate, audit_source)
    screen["qualification_role"] = "Broad phase only; exact complete narrow-phase audit determines preparation acceptance"
    boundary = reset.capture_object_reset(stage, candidate)
    output = Path(output).absolute(); output.mkdir(parents=True, exist_ok=False)
    base.save(output / "complete_initial_geometry_audit.json", complete_audit)
    for name, source in (("contract.json", goal_file), ("motor_plan.json", motor_plan), ("sign_calibration.json", sign_calibration)):
        if source is not None: shutil.copyfile(source, output / name)
    closure = [Path(__file__), Path(sensors.__file__), Path(contract.__file__), Path(reset.__file__),
        Path(base.__file__), Path(sources.__file__), Path(native.__file__), Path(complete_geometry.__file__), ROOT / "scripts/arctic_trace_io.py",
        *[ROOT / relative for relative in native.EXECUTION_DEPENDENCIES]]
    if calibration is not None and calibration.get("schema_version") == "arctic.box_total_momentum_sign_calibration/1":
        import arctic_box_contact_calibration as calibrated
        closure.extend([Path(calibrated.__file__), Path(calibrated.diagnostic.__file__)])
    records = {str(path.resolve()): base.artifact(path) for path in closure}
    snapshots = []
    for record in records.values():
        path = Path(record["path"]); destination = output / "source_snapshot" / path.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(path, destination)
        frozen = base.artifact(destination)
        if frozen["sha256"] != record["sha256"]: raise ValueError("Worker dependency changed while copying closure")
        snapshots.append(frozen)
    worker = output / "worker_snapshot.py"; shutil.copyfile(__file__, worker)
    job = {"schema_version": VERSION, "number": 435, "mode": mode,
        "candidate_directory": str(Path(prepared).resolve()), "candidate_spec": base.artifact(Path(prepared) / "g1_candidate.json"),
        "contract": base.artifact(output / "contract.json"), "contract_canonical_sha256": contract.canonical_sha256(goal),
        "sensors": binding, "reset_state": boundary, "motor_plan": plan,
        "initial_geometry_screen": screen,
        "complete_initial_geometry_audit": base.artifact(output / "complete_initial_geometry_audit.json"),
        "complete_initial_geometry_auditor": audit_source, "complete_initial_geometry_qualification": qualification,
        "motor_plan_file": None if motor_plan is None else base.artifact(output / "motor_plan.json"),
        "sign_calibration": calibration,
        "sign_calibration_file": None if sign_calibration is None else base.artifact(output / "sign_calibration.json"),
        "worker_sources": list(records.values()), "worker_source_snapshots": snapshots,
        "worker_snapshot": base.artifact(worker), "initial_settle_s": 1., "final_hold_s": 2.,
        "initial_robot_object_penetration_limit_m": .002,
        "penetration_scope": "Prospective physical setup diagnostic, all robot bodies against both object parts during initial settling",
        "clock": "Every verified actual240Hz physics callback; no decimation of work or force data",
        "scope": "SCRIPTED_FULL_G1_AUTHORED_BOX_OPEN_RECLOSE_SUBTASK_NOT_ORIGINAL_USE_SUCCESS",
        "model_calls_allowed": 0, "original_source_use_outcome": "NOT_VALIDATED", "source_persona_outcome": "NOT_VALIDATED"}
    base.save(output / "job.json", job); load_job(output); return job


def validate_saved_sources(job, folder):
    """One exact saved file for every original logical producer identity."""
    folder = Path(folder).resolve(strict=True)
    original, saved = job.get("worker_sources"), job.get("worker_source_snapshots")
    if not isinstance(original, list) or not original or not isinstance(saved, list) or len(original) != len(saved):
        raise ValueError("Complete one-to-one original source snapshots are required")
    originals = {row["path"]: row for row in original}; snapshots = {row["path"]: row for row in saved}
    if len(originals) != len(original) or len(snapshots) != len(saved):
        raise ValueError("Duplicate original or saved source identities are forbidden")
    resolved = {}; expected_paths = set()
    for logical, row in originals.items():
        if not Path(logical).is_absolute() or str(Path(logical).resolve()) != logical:
            raise ValueError("Original producer identities must be canonical absolute paths")
        try: relative = Path(logical).relative_to(ROOT)
        except ValueError as exc: raise ValueError("Original producer is outside the declared repository root") from exc
        expected = folder / "source_snapshot" / relative; expected_paths.add(str(expected))
        if expected.is_symlink() or str(expected) not in snapshots:
            raise ValueError("Missing exact logical source snapshot")
        snapshot = snapshots[str(expected)]
        if base.artifact(expected) != snapshot or any(snapshot[key] != row[key] for key in ("sha256", "bytes")):
            raise ValueError("Original saved producer bytes changed")
        resolved[logical] = snapshot
    if set(snapshots) != expected_paths: raise ValueError("Unexpected source snapshot identity")
    worker = job.get("worker_snapshot", {})
    logical_worker = str(Path(__file__).resolve())
    if logical_worker not in originals or worker.get("path") != str(folder / "worker_snapshot.py"):
        raise ValueError("Standalone worker snapshot has no original source identity")
    if base.artifact(worker["path"]) != worker or any(worker[key] != originals[logical_worker][key] for key in ("sha256", "bytes")):
        raise ValueError("Standalone worker snapshot differs from the original worker source")
    return resolved


def load_job(folder, *, verify_live_sources=True):
    """Default execution is strict; historical mode is CPU review only.

    Both modes validate every saved original source byte, source/candidate CAD,
    goals, plan and calibration evidence. Only read-only historical review may
    resolve an old logical Python producer to its exact original saved copy.
    No runtime entrypoint exposes the historical option.
    """
    if type(verify_live_sources) is not bool: raise ValueError("Explicit Boolean live-source verification required")
    folder = Path(folder).resolve(strict=True); job = read(folder / "job.json")
    if job.get("schema_version") != VERSION or job.get("mode") not in MODES or job.get("model_calls_allowed") != 0:
        raise ValueError("Unsupported zero-model box-use job")
    saved_sources = validate_saved_sources(job, folder)
    files = [job["candidate_spec"], job["contract"], job["worker_snapshot"], *job["worker_source_snapshots"]]
    if verify_live_sources: files.extend(job["worker_sources"])
    files.extend(job[key] for key in ("motor_plan_file", "sign_calibration_file") if job.get(key) is not None)
    audit_artifact, audit_source = job.get("complete_initial_geometry_audit"), job.get("complete_initial_geometry_auditor")
    if bool(audit_artifact) != bool(audit_source): raise ValueError("Complete audit report/source must both be preserved")
    if audit_artifact: files.append(audit_artifact)
    elif verify_live_sources: raise ValueError("Current execution requires a frozen complete initial-geometry audit")
    for record in files:
        if base.artifact(record["path"]) != record: raise ValueError("Frozen box-use input/code changed")
    candidate = sources.preflight(job["candidate_directory"]); goal = read(job["contract"]["path"]); contract.preflight(goal)
    if audit_artifact:
        if audit_artifact["path"] != str(folder / "complete_initial_geometry_audit.json") or audit_source not in job["worker_sources"]:
            raise ValueError("Complete audit is not bound to its exact saved producer closure")
        qualification = qualify_complete_audit(read(audit_artifact["path"]), job["candidate_directory"], candidate, audit_source)
        if qualification != job.get("complete_initial_geometry_qualification"):
            raise ValueError("Frozen complete collision qualification changed")
    if candidate["number"] != job["number"] or contract.canonical_sha256(goal) != job["contract_canonical_sha256"]:
        raise ValueError("Source-specific box-use task binding changed")
    if job["reset_state"]["body"] != candidate["object_bodies"][0] or job["reset_state"]["hinge_angle_rad"] != candidate["source"]["object_joint_rad"]:
        raise ValueError("Exact source initialization changed")
    if job["mode"] == "no_action":
        if job["motor_plan"] is not None or job["motor_plan_file"] is not None: raise ValueError("No-action cannot contain a plan")
    elif validate_plan(read(job["motor_plan_file"]["path"]), candidate) != job["motor_plan"]:
        raise ValueError("Motor plan differs from its frozen native commands")
    calibration_file = None if job["sign_calibration_file"] is None else job["sign_calibration_file"]["path"]
    if not verify_live_sources and calibration_file is not None and read(calibration_file).get("schema_version") == "arctic.box_total_momentum_sign_calibration/1":
        from arctic_box_contact_calibration import validate_receipt
        measured = validate_receipt(calibration_file, historical_sources=saved_sources)
        calibration = {**measured, "normal": measured["components"]["normal"], "friction": measured["components"]["friction"]}
    else: calibration = sensors.load_calibration(calibration_file)
    if calibration != job["sign_calibration"]: raise ValueError("Independent force-sign calibration changed")
    return job, candidate, goal


class ActualRobot:
    def __init__(self, robot): self.robot, self.dof_names = robot, list(robot.dof_names)
    def set_joint_positions(self, q): self.robot.set_dof_positions(q)
    def set_joint_velocities(self, q): self.robot.set_dof_velocities(q)
    def set_joint_position_targets(self, q): self.robot.set_dof_position_targets(q)
    def get_joint_positions(self): return sensors.array(self.robot.get_dof_positions())
    def get_joint_velocities(self): return sensors.array(self.robot.get_dof_velocities())


class RampedController(base.G1JointController):
    def execute(self, action):
        import numpy as np
        target, count = base.validate_action(action, self.spec["joints"], self.command, dt=self.spec["physics_dt_s"])
        initial = dict(self.command)
        for i in range(count):
            w = (i + 1) / count; w = w * w * (3. - 2. * w)
            self.command = {name: initial[name] * (1. - w) + target[name] * w for name in self.names}
            self.robot.set_joint_position_targets(np.asarray([[self.command[n] for n in self.names]], dtype=np.float32))
            self.advance(); self.t += self.spec["physics_dt_s"]
        return self.observe()


def score(job, goal, initialization, trace_path):
    measured_reset = {"status": initialization["status"],
        "source_sha256": goal["required_reset"]["source_sha256"],
        "initial_hinge_angle_rad": initialization["actual_reset_angle_rad"][0][0],
        "initial_hinge_speed_rad_s": initialization["actual_reset_hinge_velocity_rad_s"][0][0],
        "object_root_pose_verified_before_first_recorded_callback": initialization["status"] == "PASS_DECLARED_RESET"}
    telemetry = {"schema_version": contract.VERSION, "number": 435, "moving_body": job["sensors"]["moving_body"],
        "control_audit": dict(goal["required_control_audit"]), "reset": measured_reset,
        "contact_wrench_sign_validated": job["sign_calibration"] is not None,
        "all_robot_patches_complete": True, "point_force_components_acquired": ["normal", "friction"],
        "robot_bodies": job["sensors"]["robot_bodies"], "frames": iter_trace(trace_path)}
    return contract.check(goal, telemetry)


def run(folder, output, *, wall_s=120.):
    if type(wall_s) not in (int, float) or not math.isfinite(wall_s) or not 10 <= wall_s <= 600:
        raise ValueError("Use finite10..600second wall limit and the parent resource guard")
    job, candidate, goal = load_job(folder)
    output = Path(output).absolute(); output.mkdir(parents=True, exist_ok=False)
    report = {"schema_version": "arctic.g1_box_use_execution/1", "number": 435, "mode": job["mode"],
        "status": "STARTING", "job": base.artifact(Path(folder) / "job.json"), "scope": job["scope"],
        "model_calls": 0, "task_outcome": "NOT_EVALUABLE", "accepted_task_success": False,
        "original_source_use_outcome": "NOT_VALIDATED", "source_persona_outcome": "NOT_VALIDATED",
        "object_pose_commands_after_reset": 0, "object_velocity_commands_after_reset": 0,
        "object_force_commands_after_reset": 0, "object_drive_targets_after_reset": 0,
        "source_or_reference_trajectory_replayed": False, "seed": None, "seed_status": "unseeded"}
    base.save(output / "execution_started.json", report)
    started = time.monotonic(); app = None; subscriptions = []; exit_code = 1
    trace_path = output / "trace.jsonl.gz"
    try:
        from isaacsim import SimulationApp
        gpu = int(os.environ.get("PRB_GPU_INDEX", "0"))
        if gpu < 0: raise ValueError("PRB_GPU_INDEX must be nonnegative")
        app = native.create_sdk_app(SimulationApp, {"headless": True, "multi_gpu": False, "active_gpu": gpu,
            "physics_gpu": gpu, "limit_cpu_threads": 4, "create_new_stage": False, "fast_shutdown": True,
            "extra_args": ["--/renderer/multiGpu/enabled=false", "--/app/renderer/enabled=false", "--/app/fastShutdown=true"]},
            experience=base.selected_experience(candidate)["path"])
        import carb.settings
        if not carb.settings.get_settings().get_as_bool("/app/fastShutdown"): raise RuntimeError("SDK fast worker configuration differs")
        import omni.usd, omni.timeline, omni.physx, omni.kit.app
        omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.core.experimental.prims", True)
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager
        SimulationManager.enable_usd_notice_handler(True)
        context = omni.usd.get_context(); context.open_stage(str(Path(job["candidate_directory"]) / candidate["scene"]))
        for _ in range(5): app.update()
        robot = Articulation(candidate["articulation_path"], reset_xform_op_properties=False)
        passive = Articulation(candidate["object_bodies"][0], reset_xform_op_properties=False)
        probe = RigidPrim(candidate["observed_body_paths"], reset_xform_op_properties=False)
        reader = sensors.BoxUseReader(job["sensors"], passive, calibration=job["sign_calibration"])
        if not reset.same_reset(reset.capture_object_reset(context.get_stage(), candidate), job["reset_state"]):
            raise ValueError("Actual authored object root pose differs before SDK setup")
        native.register_existing_physics_scene(SimulationManager, context.get_stage())
        SimulationManager.setup_simulation(dt=candidate["physics_dt_s"], device="cpu")
        if SimulationManager.get_active_physics_engine() != "physx": raise RuntimeError("Actual PhysX backend is required")
        omni.timeline.get_timeline_interface().play(); app.update()
        lower, upper = [sensors.array(v) for v in passive.get_dof_limits()]
        if lower.shape != (1, 1) or upper.shape != (1, 1) or not all(abs(float(v) - target) <= 1e-6 for v, target in zip((lower[0, 0], upper[0, 0]), goal["native_limits_rad"])):
            raise ValueError("Runtime passive hinge limits differ from unchanged native bounds")
        clock = native.PhysicsStepClock(expected_dt=candidate["physics_dt_s"])
        phase = "initial_settle"; streams = []; controller = None; raw_count = 0
        diagnostics = {"minimum_angle_rad": math.inf, "maximum_angle_rad": -math.inf,
            "normal_point_count": 0, "friction_point_count": 0, "initial_robot_object_penetration_max_m": 0.,
            "invalid_frames": 0, "maximum_raw_normal_force_N": 0., "maximum_raw_friction_force_N": 0.}

        def advance():
            nonlocal raw_count
            if time.monotonic() - started > wall_s: raise TimeoutError("Box-use worker wall bound reached")
            before = clock.before_command(); SimulationManager.step(); clock.verify_command(before)
            boundary.require_fresh_contacts(clock.events)
            row = reader.frame(t=clock.time, callback_index=clock.events, phase=phase)
            row.update(joint_names=controller.names,
                joint_positions_rad=sensors.array(robot.get_dof_positions())[0].tolist(),
                joint_targets_rad=[controller.command[n] for n in controller.names],
                clock_source="sum_of_verified_actual_PhysX_callbacks")
            streams[0].write(json.dumps(row, allow_nan=False) + "\n")
            if clock.events % 240 == 0: streams[0].flush()
            raw_count += 1
            diagnostics["minimum_angle_rad"] = min(diagnostics["minimum_angle_rad"], row["q_rad"])
            diagnostics["maximum_angle_rad"] = max(diagnostics["maximum_angle_rad"], row["q_rad"])
            diagnostics["invalid_frames"] += int(not row["valid"])
            for component in ("normal", "friction"):
                raw = row["raw_" + component]; diagnostics[component + "_point_count"] += len(raw["occupied_indices"])
                if raw["force_N"]:
                    magnitude = max(float(abs(v[0])) if component == "normal" else math.sqrt(sum(x*x for x in v)) for v in raw["force_N"])
                    key = "maximum_raw_" + component + "_force_N"; diagnostics[key] = max(diagnostics[key], magnitude)
            if phase == "initial_settle":
                raw = row["raw_normal"]; lookup = dict(zip(raw["occupied_indices"], raw["separations_m"]))
                for counts, starts in zip(raw["pair_counts"], raw["pair_start_indices"]):
                    for count, offset in zip(counts[:len(job["sensors"]["robot_bodies"])], starts):
                        for i in range(int(offset), int(offset) + int(count)):
                            diagnostics["initial_robot_object_penetration_max_m"] = max(diagnostics["initial_robot_object_penetration_max_m"], -float(lookup[i][0]))

        controller = RampedController(ActualRobot(robot), advance, candidate, probe)
        boundary = reset.ResetBoundary(job["reset_state"]); initialization = boundary.apply(controller, passive, output)
        subscriptions.append(omni.physx.get_physx_interface().subscribe_physics_step_events(clock.on_step))
        events = []
        with open_trace(trace_path, "xt") as stream:
            streams.append(stream)
            hold = lambda seconds: controller.execute({"joint_targets_rad": {controller.names[0]: controller.command[controller.names[0]]}, "duration_s": seconds})
            hold(job["initial_settle_s"])
            for i, action in enumerate((job["motor_plan"] or {}).get("steps", [])):
                phase = "scripted_motor_control"; before = clock.time; observed = controller.execute(action)
                events.append({"index": i, "action": action, "start_s": before, "end_s": clock.time,
                    "measured_joint_positions_rad": observed["joint_positions_rad"]})
            phase = "final_hold"; hold(job["final_hold_s"])
        result = score(job, goal, initialization, trace_path)
        setup_ok = diagnostics["initial_robot_object_penetration_max_m"] <= job["initial_robot_object_penetration_limit_m"]
        if not setup_ok: result.update(accepted_task_success=False, physical_setup="FAIL_INITIAL_ROBOT_OBJECT_PENETRATION")
        else: result["physical_setup"] = "PASS_PROSPECTIVE_INITIAL_PENETRATION_GUARD"
        base.save(output / "subtask_score.json", result)
        base.save(output / "motor_execution_events.json", {"kind": "scripted_engineering_control", "model_calls": 0, "events": events})
        report.update(status="PHYSICAL_CONTROL_COMPLETED", physical_execution_completed=True,
            task_outcome=result["task_outcome"], accepted_task_success=result["accepted_task_success"],
            physical_validity=result["physical_validity"], diagnostics=diagnostics, simulation_time_s=clock.time,
            physical_step_callback_count=clock.events, trace_frames=raw_count, trace_file=trace_path.name,
            trace_sha256=base.digest(trace_path), trace_encoding="gzip-jsonl", object_initialization=initialization,
            force_sign_calibrated=job["sign_calibration"] is not None,
            joint_names=controller.names, full_extension_cleanup_fixed=False,
            sdk_shutdown="official_fast_standalone_worker", worker_exit_code_requested=0)
        load_job(folder); exit_code = 0
    except Exception as exc:
        report.update(status="ERROR", error_type=type(exc).__name__, error=str(exc), worker_exit_code_requested=1)
        raise
    finally:
        report["wall_s_before_shutdown"] = time.monotonic() - started
        def release():
            while subscriptions: subscriptions.pop().unsubscribe()
        try: base.save(output / "verification.json", report)
        except BaseException:
            if app is not None: base.finish_candidate_worker(app, output, exit_code=1, release_callback=release)
            raise
        print("G1_BOX_USE_RESULT", json.dumps({k: report.get(k) for k in ("status", "task_outcome", "accepted_task_success", "model_calls")}), flush=True)
        if app is not None: base.finish_candidate_worker(app, output, exit_code=exit_code, release_callback=release)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__); sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare"); p.add_argument("--prepared", type=Path, required=True); p.add_argument("--contract", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True); p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--motor-plan", type=Path); p.add_argument("--sign-calibration", type=Path)
    p = sub.add_parser("preflight"); p.add_argument("--job", type=Path, required=True)
    p = sub.add_parser("run"); p.add_argument("--job", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--wall-seconds", type=float, default=120.)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        job = prepare(args.prepared, args.contract, args.out, mode=args.mode, motor_plan=args.motor_plan, sign_calibration=args.sign_calibration)
        print(json.dumps({"number": job["number"], "mode": job["mode"], "all_G1_body_filters": len(job["sensors"]["robot_bodies"]), "model_calls": 0}))
    elif args.command == "preflight":
        job, _, _ = load_job(args.job); print(json.dumps({"status": "PASS_FROZEN_INPUTS_ONLY", "mode": job["mode"]}))
    else: run(args.job, args.out, wall_s=args.wall_seconds)


if __name__ == "__main__": main()
