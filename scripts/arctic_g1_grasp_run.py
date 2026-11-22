"""Frozen zero-model full-G1 stable-grasp controls with actual contact scoring.

First ``prepare`` a source-specific positive/no-action/wrong-action job on CPU.
Then ``run`` it with Isaac under the host shared lock and resource guard. A
scripted positive plan is engineering evidence and never a model prediction.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import time

import arctic_g1_grasp_sensors as sensors
import arctic_g1_reset as reset
import arctic_grasp_physx as native
import prepare_arctic_g1_candidate as base

VERSION = "arctic.g1_grasp_job/1"
ROOT = Path(__file__).resolve().parents[1]


def read(path):
    value = json.loads(Path(path).read_text())
    json.dumps(value, allow_nan=False)
    return value


def validate_plan(value, candidate):
    if not isinstance(value, dict) or set(value) != {"schema_version", "steps"} or value["schema_version"] != "arctic.g1_joint_motor_plan/1":
        raise ValueError("Expected an explicit whole-G1 joint motor plan")
    steps = value["steps"]
    if not isinstance(steps, list) or not 1 <= len(steps) <= 80:
        raise ValueError("Use 1..80 bounded robot joint actions")
    command = dict(candidate["initial_joint_positions_rad"])
    seconds = 0.
    for step in steps:
        command, count = base.validate_action(step, candidate["joints"], command, dt=candidate["physics_dt_s"])
        seconds += count * candidate["physics_dt_s"]
    if seconds > 177.:
        raise ValueError("Plan plus fixed initial/final settling exceeds 180 policy seconds")
    return {"schema_version": value["schema_version"], "steps": steps, "declared_action_time_s": seconds}


def prepare(prepared, output, *, mode, motor_plan=None, selected="right_index_PP",
            opposing="right_thumb_elastomer", part="base"):
    from pxr import Usd
    if mode not in ("positive", "no_action", "wrong_action"):
        raise ValueError("Only explicit zero-model physical controls are supported")
    candidate = base.preflight(prepared)
    if (mode == "no_action") != (motor_plan is None):
        raise ValueError("No-action has no supplied plan; positive/wrong-action require an explicit motor plan")
    plan = None if motor_plan is None else validate_plan(read(motor_plan), candidate)
    output = Path(output).absolute()
    if output.exists():
        raise FileExistsError("Use a fresh frozen control job")
    stage = Usd.Stage.Open(str(Path(prepared).resolve() / candidate["scene"]))
    binding = sensors.sensor_spec(stage, candidate, selected=selected, opposing=opposing, part=part)
    output.mkdir(parents=True)
    if motor_plan is not None:
        shutil.copyfile(motor_plan, output / "motor_plan.json")
    sources = [base.artifact(__file__), base.artifact(sensors.__file__), base.artifact(reset.__file__), base.artifact(base.__file__),
               base.artifact(native.__file__), *[base.artifact(ROOT / p) for p in native.EXECUTION_DEPENDENCIES]]
    source_snapshots = []
    for source in sources:
        path = Path(source["path"])
        destination = output / "source_snapshot" / path.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        snapshot_record = base.artifact(destination)
        if snapshot_record["sha256"] != source["sha256"]:
            raise ValueError("Worker source changed while copying the immutable closure")
        source_snapshots.append(snapshot_record)
    snapshot = output / "worker_snapshot.py"; shutil.copyfile(__file__, snapshot)
    job = {"schema_version": VERSION, "number": candidate["number"], "mode": mode,
        "candidate_directory": str(Path(prepared).resolve()),
        "candidate_spec": base.artifact(Path(prepared) / "g1_candidate.json"),
        "sensors": binding, "motor_plan": plan,
        "reset_state": reset.capture_object_reset(stage, candidate),
        "motor_plan_file": None if motor_plan is None else base.artifact(output / "motor_plan.json"),
        "worker_sources": sources, "worker_source_snapshots": source_snapshots, "worker_snapshot": base.artifact(snapshot),
        "initial_settle_s": 1., "final_hold_s": 2.,
        "motor_interpolation": "Per-step smoothstep between persistent robot joint targets over each declared waypoint duration",
        "clock": "Measured PhysX step callbacks at 240Hz; raw contact trace sampled every fourth callback",
        "model_calls_allowed": 0, "source_persona_outcome": "NOT_VALIDATED", "designed_persona_outcome": "N/A",
        "control_scope": "SCRIPTED_FULL_G1_PHYSICAL_CONTROL_NOT_ASTRA",
        "original_numeric_task_thresholds_changed": False}
    base.save(output / "job.json", job)
    load_job(output)
    return job


def load_job(folder):
    folder = Path(folder).resolve(strict=True)
    job = read(folder / "job.json")
    if job.get("schema_version") != VERSION or job.get("model_calls_allowed") != 0:
        raise ValueError("Unsupported physical-control job")
    files = [job["candidate_spec"], job["worker_snapshot"], *job["worker_sources"], *job["worker_source_snapshots"]]
    if job["motor_plan_file"] is not None:
        files.append(job["motor_plan_file"])
    for row in files:
        if base.artifact(row["path"]) != row:
            raise ValueError("Frozen control input/code changed")
    candidate = base.preflight(job["candidate_directory"])
    if candidate["number"] != job["number"] or job["sensors"]["config_sha256"] != candidate["original_checker"]["sha256"]:
        raise ValueError("Control source/checker binding changed")
    if (job.get("reset_state", {}).get("schema_version") != reset.VERSION
            or job["reset_state"].get("body") != candidate["object_bodies"][0]
            or job["reset_state"].get("hinge_angle_rad") != candidate["source"]["object_joint_rad"]):
        raise ValueError("Missing or changed declared source reset boundary")
    if job["mode"] == "no_action":
        if job["motor_plan"] is not None or job["motor_plan_file"] is not None:
            raise ValueError("No-action control may not contain a motor plan")
    else:
        if validate_plan(read(job["motor_plan_file"]["path"]), candidate) != job["motor_plan"]:
            raise ValueError("Frozen motor plan changed")
    return job, candidate


class ActualRobot:
    """Small adapter to the already tested whole-G1 motor interface."""
    def __init__(self, robot): self.robot, self.dof_names = robot, list(robot.dof_names)
    def set_joint_positions(self, q): self.robot.set_dof_positions(q)
    def set_joint_velocities(self, q): self.robot.set_dof_velocities(q)
    def set_joint_position_targets(self, q): self.robot.set_dof_position_targets(q)
    def get_joint_positions(self): return self.robot.get_dof_positions().numpy()
    def get_joint_velocities(self): return self.robot.get_dof_velocities().numpy()


class RampedG1Controller(base.G1JointController):
    """Same real native motor interface, with a frozen smooth target ramp."""
    def execute(self, action):
        import numpy as np
        target, steps = base.validate_action(action, self.spec["joints"], self.command,
                                             dt=self.spec["physics_dt_s"])
        start = dict(self.command)
        for index in range(steps):
            weight = (index + 1) / steps
            weight = weight * weight * (3. - 2. * weight)
            self.command = {name: start[name] * (1. - weight) + target[name] * weight for name in self.names}
            self.robot.set_joint_position_targets(np.asarray([[self.command[n] for n in self.names]], dtype=np.float32))
            self.advance()
            self.t += self.spec["physics_dt_s"]
        return self.observe()


def run(job_directory, output, *, wall_s=120.):
    """Execute only frozen robot motor targets; score actual raw contact frames."""
    if type(wall_s) not in (int, float) or not math.isfinite(wall_s) or not 10 <= wall_s <= 600:
        raise ValueError("Use a finite 10..600 second wall bound plus the external host guard")
    job, candidate = load_job(job_directory)
    output = Path(output).absolute(); output.mkdir(parents=True, exist_ok=False)
    report = {"schema_version": "arctic.g1_grasp_execution/1", "number": job["number"], "mode": job["mode"],
        "status": "STARTING", "job": base.artifact(Path(job_directory) / "job.json"),
        "scope": job["control_scope"], "model_calls": 0, "strict_task_outcome": "NOT_EVALUABLE",
        "source_persona_outcome": "NOT_VALIDATED", "designed_persona_outcome": "N/A",
        "object_pose_commands_after_reset": 0, "root_pose_commands_after_reset": 0,
        "source_or_reference_trajectory_replayed": False, "seed": None, "seed_status": "unseeded"}
    base.save(output / "execution_started.json", report)
    start = time.monotonic(); app = None; subscriptions = []; worker_exit = 1
    trace_path = output / "trace.jsonl.gz"
    try:
        import numpy as np
        from isaacsim import SimulationApp
        gpu = int(os.environ.get("PRB_GPU_INDEX", "0"))
        if gpu < 0: raise ValueError("PRB_GPU_INDEX must be nonnegative")
        app = native.create_sdk_app(SimulationApp, {"headless": True, "multi_gpu": False, "active_gpu": gpu,
            "physics_gpu": gpu, "limit_cpu_threads": 4, "create_new_stage": False, "fast_shutdown": True,
            "extra_args": ["--/renderer/multiGpu/enabled=false", "--/app/renderer/enabled=false", "--/app/fastShutdown=true"]},
            experience=base.selected_experience(candidate)["path"])
        import carb.settings
        if not carb.settings.get_settings().get_as_bool("/app/fastShutdown"):
            raise RuntimeError("Effective standalone-worker fast shutdown differs")
        import omni.usd, omni.timeline, omni.physx, omni.kit.app
        omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.core.experimental.prims", True)
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager
        from arctic_trace_io import TraceTail, open_trace
        SimulationManager.enable_usd_notice_handler(True)
        context = omni.usd.get_context()
        context.open_stage(str(Path(job["candidate_directory"]) / candidate["scene"]))
        for _ in range(5): app.update()
        robot = Articulation(candidate["articulation_path"], reset_xform_op_properties=False)
        passive = Articulation(candidate["object_bodies"][0], reset_xform_op_properties=False)
        probe = RigidPrim(candidate["observed_body_paths"], reset_xform_op_properties=False)
        reader = sensors.ContactReader(job["sensors"])
        authored_reset = reset.capture_object_reset(context.get_stage(), candidate)
        if not reset.same_reset(authored_reset, job["reset_state"]):
            raise ValueError("Runtime authored object root differs from frozen pre-setup pose")
        native.register_existing_physics_scene(SimulationManager, context.get_stage())
        SimulationManager.setup_simulation(dt=native.DT, device="cpu")
        if SimulationManager.get_active_physics_engine() != "physx":
            raise RuntimeError("Full-G1 grasp controls require actual PhysX")
        omni.timeline.get_timeline_interface().play(); app.update()
        lower, upper = [v.numpy() for v in passive.get_dof_limits()]
        angle = float(candidate["source"]["object_joint_rad"])
        if lower.shape != (1, 1) or upper.shape != (1, 1) or not lower[0, 0] <= angle <= upper[0, 0]:
            raise ValueError("Initial object hinge exceeds unchanged native limits")
        clock = native.PhysicsStepClock()
        trace = TraceTail(capacity=512)
        phase = "initial_settle"
        stream_holder = []
        controller = None

        def record_contact():
            boundary.require_fresh_contacts(clock.events)
            frame = reader.frame(clock.time, phase)
            frame.update(clock_source="sum_of_verified_PhysX_step_callback_dt", observed_physics_step_callbacks=clock.events,
                joint_names=list(controller.names), joint_positions=robot.get_dof_positions().numpy()[0].tolist(),
                joint_targets_rad=[controller.command[n] for n in controller.names],
                passive_object_joint_positions_rad=passive.get_dof_positions().numpy()[0].tolist())
            trace.append(frame)
            stream_holder[0].write(json.dumps(frame, allow_nan=False) + "\n"); stream_holder[0].flush()
            return frame

        def advance():
            if time.monotonic() - start > wall_s:
                raise TimeoutError("Full-G1 grasp control wall bound reached")
            before = clock.before_command(); SimulationManager.step(); clock.verify_command(before)
            if clock.events % 4 == 0: record_contact()

        controller = RampedG1Controller(ActualRobot(robot), advance, candidate, probe)
        boundary = reset.ResetBoundary(job["reset_state"])
        initialization = boundary.apply(controller, passive, output)
        subscriptions.append(omni.physx.get_physx_interface().subscribe_physics_step_events(clock.on_step))
        events = []
        with open_trace(trace_path, "xt") as stream:
            stream_holder.append(stream)
            controller.execute({"joint_targets_rad": {controller.names[0]: controller.command[controller.names[0]]}, "duration_s": job["initial_settle_s"]})
            initial = trace.tail[-1]
            for index, action in enumerate((job["motor_plan"] or {}).get("steps", [])):
                phase = "scripted_motor_control"
                before = clock.time
                measured = controller.execute(action)
                events.append({"index": index, "action": action, "start_s": before, "end_s": clock.time,
                               "measured_joint_positions_rad": measured["joint_positions_rad"]})
            phase = "final_hold"
            controller.execute({"joint_targets_rad": {controller.names[0]: controller.command[controller.names[0]]}, "duration_s": job["final_hold_s"]})
        result = sensors.score_trace(job["sensors"], initial, trace, run_id=output.name)
        report.update({k: v for k, v in result.items() if k not in ("telemetry", "binding")})
        base.save(output / "telemetry.json", result["telemetry"])
        base.save(output / "binding.json", result["binding"])
        base.save(output / "motor_execution_events.json", {"kind": "scripted_physical_control", "events": events, "model_calls": 0})
        report.update(status="PHYSICAL_CONTROL_COMPLETED", physical_execution_completed=True,
            simulation_time_s=clock.time, physical_step_callback_count=clock.events,
            trace_file=trace_path.name, trace_sha256=base.digest(trace_path), trace_encoding="gzip-jsonl",
            trace_frames=trace.count, invalid_contact_observations=trace.invalid_count,
            sleeping_object_observations=trace.sleeping_count, object_initialization=initialization,
            joint_names=controller.names, full_extension_cleanup_fixed=False,
            sdk_shutdown="official_fast_standalone_worker", worker_exit_code_requested=0)
        load_job(job_directory)
        worker_exit = 0
    except Exception as exc:
        report.update(status="ERROR", error_type=type(exc).__name__, error=str(exc), worker_exit_code_requested=1)
        raise
    finally:
        report["wall_s_before_shutdown"] = time.monotonic() - start
        def release():
            while subscriptions:
                subscription = subscriptions.pop(); subscription.unsubscribe()
        try:
            base.save(output / "verification.json", report)
        except BaseException:
            if app is not None: base.finish_candidate_worker(app, output, exit_code=1, release_callback=release)
            raise
        print("G1_GRASP_RESULT", json.dumps({k: report.get(k) for k in ("status", "strict_task_outcome", "model_calls")}), flush=True)
        if app is not None:
            base.finish_candidate_worker(app, output, exit_code=worker_exit, release_callback=release)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare"); p.add_argument("--prepared", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=("positive", "no_action", "wrong_action"), required=True)
    p.add_argument("--motor-plan", type=Path); p.add_argument("--contact-link", default="right_index_PP")
    p.add_argument("--thumb-contact-link", default="right_thumb_elastomer"); p.add_argument("--object-part", choices=("base", "top"), default="base")
    p = sub.add_parser("run"); p.add_argument("--job", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--wall-seconds", type=float, default=120.)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        job = prepare(args.prepared, args.out, mode=args.mode, motor_plan=args.motor_plan,
                      selected=args.contact_link, opposing=args.thumb_contact_link, part=args.object_part)
        print(json.dumps({"status": "FROZEN_PHYSICAL_CONTROL_NOT_EXECUTED", "number": job["number"], "mode": job["mode"]}))
    else:
        report = run(args.job, args.out, wall_s=args.wall_seconds)
        return 0 if report["status"] == "PHYSICAL_CONTROL_COMPLETED" else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
