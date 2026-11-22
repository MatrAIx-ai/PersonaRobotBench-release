# Prospective explicit model adapter derived from immutable native d3c0.
# Changes are limited to measured cross-part sensor/gate/public/audit dependencies.
# Native Session mechanics and motor commands are the original code below.
"""Full-G1 Astra job preparation and real simulation, gated by physical controls.

Use the existing broker separately with effort Medium, prompt policy v1, hints
disabled, one worker and this job's spool/inference paths. Preparation launches
neither Isaac nor a model. An incomplete physical gate prevents job creation.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import time

import arctic_persona20_laptop_model_policy as policy
import arctic_g1_grasp_run as physical
import arctic_persona20_laptop_model_sensors as sensors
import arctic_g1_reset as reset
import arctic_grasp_physx as native
import prepare_arctic_g1_candidate as base
from v2d_profile_handoff import load_public_handoff

ROOT = Path(__file__).resolve().parents[1]
VERSION = "arctic.laptop_cross_part_astra_job/2"


def prepare(prepared, controls_file, profile_file, output):
    candidate = base.preflight(prepared)
    policy.require(candidate["number"] == 413, "This explicit cross-part model adapter is source413 only")
    controls = physical.read(controls_file)
    gate = policy.gate_controls(controls)
    policy.require(gate["condition"]["candidate_spec"] == base.artifact(Path(prepared) / "g1_candidate.json"),
                   "Physical controls belong to another full-G1 candidate")
    profile, raw = load_public_handoff(profile_file, candidate["number"], ROOT)
    output = Path(output).absolute()
    if output.exists(): raise FileExistsError("Use a fresh model job directory")
    output.mkdir(parents=True)
    (output / "profile_policy_input.json").write_bytes(raw)
    identity = candidate["source"]["source_sample"]
    index = physical.read(ROOT / "motion_player/index.json")
    source_row = next(r for r in physical.read(ROOT / "manifests/arctic.json")["samples"] if r["sample_id"] == identity["sample_id"])
    binding = output / "profile_binding"
    (binding / "motion_player").mkdir(parents=True)
    (binding / "manifests").mkdir()
    base.save(binding / "motion_player/index.json", {"samples": [r for r in index["samples"] if r["number"] == candidate["number"]]})
    base.save(binding / "manifests/arctic.json", {"samples": [source_row]})
    snapshots = [base.artifact(p) for p in sorted(binding.rglob("*.json"))]
    source_paths = [Path(__file__), Path(policy.__file__), Path(physical.__file__), Path(sensors.__file__), Path(reset.__file__), Path(base.__file__), Path(native.__file__),
        ROOT / "scripts/v2d_profile_handoff.py", ROOT / "scripts/astra_broker.py", ROOT / "scripts/astra_provider.py",
        ROOT / "scripts/v2d_autonomous_policy.py", ROOT / "scripts/v2d_contact_astra_policy.py",
        ROOT / "scripts/arctic_persona20_laptop_model_audit.py",
        ROOT / "scripts/arctic_g1_astra_policy.py", ROOT / "scripts/arctic_g1_grasp_sensors.py",
        ROOT / "scripts/arctic_persona20_laptop_cross_part.py", ROOT / "scripts/arctic_persona20_laptop_gate.py",
        ROOT / "scripts/arctic_control_relocation.py",
        ROOT / "scripts/audit_arctic_inference.py", ROOT / "scripts/audit_autonomous_astra.py",
        *[ROOT / p for p in native.EXECUTION_DEPENDENCIES]]
    source_paths = sorted(set(p.resolve() for p in source_paths))
    source_records, source_snapshots = [base.artifact(p) for p in source_paths], []
    for path, source_record in zip(source_paths, source_records):
        destination = output / "source_snapshot" / path.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        copied = base.artifact(destination)
        policy.require(copied["sha256"] == source_record["sha256"], "Model worker source changed during closure capture")
        source_snapshots.append(copied)
    contract = {"schema_version": VERSION, "number": candidate["number"],
        "candidate_directory": str(Path(prepared).resolve()), "candidate_spec": base.artifact(Path(prepared) / "g1_candidate.json"),
        "controls": controls, "physical_gate": gate, "sensor_binding": gate["condition"]["sensors"],
        "reset_state": gate["condition"]["reset_state"],
        "profile": base.artifact(output / "profile_policy_input.json"), "profile_binding_files": snapshots,
        "worker_sources": source_records,
        "worker_source_snapshots": source_snapshots,
        "model": policy.MODEL, "reasoning_effort": policy.EFFORT, "prompt_policy": "v1", "hints": "disabled",
        "budget": {"max_decisions": policy.MAX_DECISIONS, "max_actions": policy.MAX_ACTIONS, "max_sim_seconds": policy.MAX_SIM_SECONDS},
        "model_private_engineering_plans": "excluded_from_task_observations_spool_and_inference_directory",
        "source_persona_outcome": "NOT_VALIDATED", "designed_persona_outcome": "N/A", "cross_part_laptop_v2": True,
        "model_adapter_scope": "source413 fixed index TOP and thumb BASE; own fresh controls; no original-source persona claim"}
    base.save(output / "contract.json", contract)
    task = policy.build_task(candidate, contract["sensor_binding"], profile, base.digest(output / "contract.json"))
    base.save(output / "public_task.json", task)
    base.save(output / "response_schema.json", policy.response_schema(candidate))
    for name in ("spool", "inference"): (output / name).mkdir()
    load_job(output)
    return contract


def load_job(folder):
    folder = Path(folder).resolve(strict=True)
    contract = physical.read(folder / "contract.json")
    policy.require(contract.get("schema_version") == VERSION and contract.get("model") == policy.MODEL
                   and contract.get("reasoning_effort") == policy.EFFORT, "Unknown model job/model/effort")
    for row in [contract["candidate_spec"], contract["profile"], *contract["profile_binding_files"],
                *contract["worker_sources"], *contract["worker_source_snapshots"], *contract["physical_gate"]["evidence"]]:
        policy.require(base.artifact(row["path"]) == row, "Frozen model job input/control/code changed")
    candidate = base.preflight(contract["candidate_directory"])
    policy.require(contract.get("cross_part_laptop_v2") is True and contract["number"] == candidate["number"] == 413,
                   "Foreign or legacy model contract cannot enter source413 cross-part adapter")
    sensors.binding_from_spec(contract["sensor_binding"])
    policy.require(policy.same(contract["sensor_binding"], contract["physical_gate"]["condition"]["sensors"])
                   and policy.same(contract["reset_state"], contract["physical_gate"]["condition"]["reset_state"]),
                   "Model measurement/reset differ from own qualified controls")
    profile, _ = load_public_handoff(folder / "profile_policy_input.json", contract["number"], folder / "profile_binding")
    task = policy.build_task(candidate, contract["sensor_binding"], profile, base.digest(folder / "contract.json"))
    policy.require(policy.same(physical.read(folder / "public_task.json"), task), "Public task differs from the frozen profile/physical contract")
    policy.require(policy.same(physical.read(folder / "response_schema.json"), policy.response_schema(candidate)), "Native action schema changed")
    return contract, candidate, task


class Session:
    """Actual full-G1 physical kernel, using the validated controller/sampler ABI."""
    def __init__(self, contract, candidate, output, wall_start, wall_s):
        self.output, self.phase, self.candidate = Path(output), "initial_settle", candidate
        self.contract = contract
        self.subscriptions, self.last_frame = [], None
        self.wall_start, self.wall_s = wall_start, wall_s
        self.trace_context, self.stream = None, None

    def start(self, app):
        import omni.usd, omni.timeline, omni.physx, omni.kit.app
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager
        from arctic_trace_io import TraceTail, open_trace
        contract, candidate = self.contract, self.candidate
        self.manager = SimulationManager
        SimulationManager.enable_usd_notice_handler(True)
        context = omni.usd.get_context()
        context.open_stage(str(Path(contract["candidate_directory"]) / candidate["scene"]))
        for _ in range(5): app.update()
        self.robot = Articulation(candidate["articulation_path"], reset_xform_op_properties=False)
        self.passive = Articulation(candidate["object_bodies"][0], reset_xform_op_properties=False)
        probe = RigidPrim(candidate["observed_body_paths"], reset_xform_op_properties=False)
        self.reader = sensors.ContactReader(contract["sensor_binding"])
        if not reset.same_reset(reset.capture_object_reset(context.get_stage(), candidate), contract["reset_state"]):
            raise ValueError("Runtime object root differs from the frozen authored reset")
        native.register_existing_physics_scene(SimulationManager, context.get_stage())
        SimulationManager.setup_simulation(dt=native.DT, device="cpu")
        if SimulationManager.get_active_physics_engine() != "physx": raise RuntimeError("Expected the actual PhysX backend")
        omni.timeline.get_timeline_interface().play(); app.update()
        lower, upper = [v.numpy() for v in self.passive.get_dof_limits()]
        angle = float(candidate["source"]["object_joint_rad"])
        policy.require(lower.shape == (1, 1) and upper.shape == (1, 1) and lower[0, 0] <= angle <= upper[0, 0], "Native source object hinge exceeds unchanged bounds")
        self.clock = native.PhysicsStepClock()
        self.trace = TraceTail(capacity=512)
        self.trace_context = open_trace(self.output / "trace.jsonl.gz", "xt")
        self.stream = self.trace_context.__enter__()
        self.controller = physical.RampedG1Controller(physical.ActualRobot(self.robot), self.advance, candidate, probe)
        self.boundary = reset.ResetBoundary(contract["reset_state"])
        self.initialization = self.boundary.apply(self.controller, self.passive, self.output)
        self.subscriptions.append(omni.physx.get_physx_interface().subscribe_physics_step_events(self.clock.on_step))
        name = self.controller.names[0]
        self.controller.execute({"joint_targets_rad": {name: self.controller.command[name]}, "duration_s": 1.})
        self.initial = self.sample()

    def advance(self):
        if time.monotonic() - self.wall_start > self.wall_s: raise TimeoutError("Full-G1 model worker wall bound reached")
        before = self.clock.before_command(); self.manager.step(); self.clock.verify_command(before)
        if self.clock.events % 4 == 0: self.sample()

    def sample(self):
        self.boundary.require_fresh_contacts(self.clock.events)
        if self.last_frame is not None and self.last_frame["t"] == self.clock.time: return self.last_frame
        frame = self.reader.frame(self.clock.time, self.phase)
        frame.update(clock_source="sum_of_verified_PhysX_step_callback_dt", observed_physics_step_callbacks=self.clock.events,
            joint_names=list(self.controller.names), joint_positions=self.robot.get_dof_positions().numpy()[0].tolist(),
            joint_targets_rad=[self.controller.command[n] for n in self.controller.names],
            passive_object_joint_positions_rad=self.passive.get_dof_positions().numpy()[0].tolist())
        self.trace.append(frame)
        self.stream.write(json.dumps(frame, allow_nan=False) + "\n"); self.stream.flush()
        self.last_frame = frame
        return frame

    def set_phase(self, value): self.phase = value
    def close_trace(self):
        if self.trace_context is not None:
            context, self.trace_context = self.trace_context, None
            context.__exit__(None, None, None)
    def release_callbacks(self):
        while self.subscriptions: self.subscriptions.pop().unsubscribe()


def run(job, output, *, wall_s=1800., request_timeout_s=240.):
    policy.require(type(wall_s) in (int, float) and 60 <= wall_s <= 7200 and
                   type(request_timeout_s) in (int, float) and 10 <= request_timeout_s <= 600,
                   "Set bounded worker/request timeouts")
    contract, candidate, task = load_job(job)
    policy.require(not list((Path(job) / "spool").glob("*/requests/*.json"))
                   and not list((Path(job) / "inference").glob("*/invocation.json")),
                   "Model job already contains a trial; prepare a fresh job and preserve the previous attempt")
    # Re-score source-specific controls before launching a simulator or model.
    policy.require(policy.same(policy.gate_controls(contract["controls"]), contract["physical_gate"]), "Physical readiness changed")
    output = Path(output).absolute(); output.mkdir(parents=True, exist_ok=False)
    report = {"schema_version": "arctic.full_g1_astra_execution/1", "status": "STARTING", "number": contract["number"],
        "contract": base.artifact(Path(job) / "contract.json"), "model": policy.MODEL, "reasoning_effort": policy.EFFORT,
        "model_calls": 0, "strict_task_outcome": "NOT_EVALUABLE", "source_persona_outcome": "NOT_VALIDATED",
        "designed_persona_outcome": "N/A", "object_pose_commands_after_reset": 0, "root_pose_commands_after_reset": 0,
        "underlying_API_attempts": "unverified: the existing CLI may retry internally"}
    base.save(output / "execution_started.json", report)
    app, session, planner, exit_code = None, None, None, 1
    start = time.monotonic()
    try:
        from isaacsim import SimulationApp
        gpu = int(os.environ.get("PRB_GPU_INDEX", "0")); policy.require(gpu >= 0, "Invalid GPU index")
        app = native.create_sdk_app(SimulationApp, {"headless": True, "multi_gpu": False, "active_gpu": gpu, "physics_gpu": gpu,
            "limit_cpu_threads": 4, "create_new_stage": False, "fast_shutdown": True,
            "extra_args": ["--/renderer/multiGpu/enabled=false", "--/app/renderer/enabled=false", "--/app/fastShutdown=true"]},
            experience=base.selected_experience(candidate)["path"])
        import carb.settings, omni.kit.app
        policy.require(carb.settings.get_settings().get_as_bool("/app/fastShutdown"), "SDK worker exit mode differs")
        omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.core.experimental.prims", True)
        session = Session(contract, candidate, output, start, wall_s)
        session.start(app)
        env = policy.AstraEnvironment(session.controller, candidate, session.sample, output / "autonomous_events.json", phase_setter=session.set_phase)
        env.record([])
        planner = policy.AutonomousPlanner(Path(job) / "spool", task, policy.response_schema(candidate),
                                           timeout=request_timeout_s, max_decisions=policy.MAX_DECISIONS)
        result = native.run_bounded_astra_loop(env, planner, policy.run_loop,
                                               max_actions=policy.MAX_ACTIONS, max_sim_seconds=policy.MAX_SIM_SECONDS)
        planner.close(result["status"])
        session.close_trace()
        score = sensors.score_trace(contract["sensor_binding"], session.initial, session.trace, run_id=output.name)
        for key in ("telemetry", "binding"): base.save(output / (key + ".json"), score[key])
        from arctic_persona20_laptop_model_audit import audit
        inference_audit = audit(job, output)
        base.save(output / "inference_action_audit.json", inference_audit)
        report.update({k: v for k, v in score.items() if k not in ("telemetry", "binding")})
        report.update(status="MODEL_EPISODE_COMPLETED", termination=result["status"], model_calls=len(planner.decisions),
            executed_actions=len(physical.read(output / "autonomous_events.json")), planner_attempt_id=planner.attempt_id,
            planner_attempt_folder=str(planner.folder), simulation_time_s=session.clock.time,
            policy_simulation_time_s=session.clock.time - env.start_physics,
            physical_step_callback_count=session.clock.events, trace_file="trace.jsonl.gz",
            trace_sha256=base.digest(output / "trace.jsonl.gz"), physical_execution_completed=True,
            profile_handoff_sha256=contract["profile"]["sha256"], worker_exit_code_requested=0)
        report["inference_action_audit"] = inference_audit["status"]
        load_job(job)
        exit_code = 0
    except Exception as exc:
        if planner is not None: planner.close("error")
        report.update(status="ERROR", error_type=type(exc).__name__, error=str(exc), worker_exit_code_requested=1)
        raise
    finally:
        if session is not None:
            try: session.close_trace()
            except Exception as exc:
                exit_code = 1
                report.update(status="ERROR", trace_close_error=str(exc), worker_exit_code_requested=1)
        report["wall_s_before_shutdown"] = time.monotonic() - start
        report["model_calls"] = len(planner.decisions) if planner is not None else 0
        callback = session.release_callbacks if session is not None else lambda: None
        try: base.save(output / "verification.json", report)
        except BaseException:
            if app is not None: base.finish_candidate_worker(app, output, exit_code=1, release_callback=callback)
            raise
        if app is not None: base.finish_candidate_worker(app, output, exit_code=exit_code, release_callback=callback)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__); sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare"); p.add_argument("--prepared", type=Path, required=True); p.add_argument("--controls", type=Path, required=True)
    p.add_argument("--profile", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("preflight"); p.add_argument("--job", type=Path, required=True)
    p = sub.add_parser("run"); p.add_argument("--job", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--wall-seconds", type=float, default=1800.); p.add_argument("--request-timeout", type=float, default=240.)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        contract = prepare(args.prepared, args.controls, args.profile, args.out)
        print(json.dumps({"status": "FROZEN_ASTRA_JOB_NOT_EXECUTED", "number": contract["number"]}))
    elif args.command == "preflight":
        contract, _, _ = load_job(args.job); print(json.dumps({"status": "PASS_FROZEN_ASTRA_INPUTS", "number": contract["number"]}))
    else: run(args.job, args.out, wall_s=args.wall_seconds, request_timeout_s=args.request_timeout)
    return 0


if __name__ == "__main__": raise SystemExit(main())
