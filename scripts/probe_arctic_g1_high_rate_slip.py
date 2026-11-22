"""Frozen zero-model 240Hz diagnostic for an existing G1 physical-control job.

The original reset, motor plan, scene, 1s settling and 2s final hold are reused.
Every verified physics step is sampled after SimulationManager.step returns.
Wrapper and direct tensor data are read with no intervening physics step. This
worker and its CPU analysis emit no task or physical-quality acceptance result.
"""
from __future__ import annotations

import argparse
from collections import deque
import json
import math
import os
from pathlib import Path
import shutil
import time

import numpy as np
from scipy.spatial.transform import Rotation

import arctic_g1_astra_run as kernel
import arctic_g1_grasp_run as physical
import arctic_grasp_physx as native
import prepare_arctic_g1_candidate as base
from arctic_trace_io import iter_trace

ROOT = Path(__file__).resolve().parents[1]
VERSION = "arctic.g1_high_rate_slip_probe/1"
EXECUTION = "arctic.g1_high_rate_slip_execution/1"


def array(value):
    result = np.array(value.numpy() if hasattr(value, "numpy") else value, dtype=float, copy=True)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite diagnostic tensor readback")
    return result


def settings_snapshot(stage):
    result = []
    for prim in stage.TraverseAll():
        rows = {}
        for attr in prim.GetAttributes():
            name = attr.GetName()
            if any(token in name.lower() for token in ("solverpositioniterationcount", "solvervelocityiterationcount",
                                                        "solvertype", "stabilizationthreshold", "enablestabilization")):
                value = attr.Get()
                rows[name] = {"value": value if isinstance(value, (str, int, float, bool)) else str(value),
                              "authored": attr.HasAuthoredValueOpinion()}
        if rows:
            result.append({"prim": str(prim.GetPath()), "applied_schemas": list(prim.GetAppliedSchemas()), "attributes": rows})
    return result


def collision_context(stage, candidate, support_body):
    from pxr import UsdGeom, UsdPhysics
    rows = []
    for prim in stage.TraverseAll():
        if not prim.HasAPI(UsdPhysics.CollisionAPI): continue
        parent = prim
        while parent and not parent.HasAPI(UsdPhysics.RigidBodyAPI): parent = parent.GetParent()
        path = str(prim.GetPath())
        rows.append({"path": path, "purpose": str(UsdGeom.Imageable(prim).ComputePurpose()),
            "collision_enabled": bool(UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()),
            "rigid_body_owner": str(parent.GetPath()) if parent else None,
            "under_robot": path == candidate["robot_path"] or path.startswith(candidate["robot_path"] + "/"),
            "under_table": path == support_body or path.startswith(support_body + "/")})
    return {"all_purposes_included": True, "colliders": rows, "fixed_base": candidate["base_mode"],
            "pelvis_body": candidate["pelvis_body"], "articulation_root": candidate["articulation_path"],
            "table_support_body": support_body,
            "other_G1_table_contact_force_reports": "NOT_AVAILABLE_IN_ORIGINAL_SENSOR_VIEW_NO_EXTRA_SENSOR_ADDED",
            "scope": "Collider inventory and native link readback context; no overlap/contact-free claim"}


def prepare(job_file, output, sdk_root):
    job_file = Path(job_file).resolve(strict=True)
    if job_file.is_dir(): job_file /= "job.json"
    if job_file.name != "job.json": raise ValueError("Provide the original frozen physical job.json")
    job, candidate = physical.load_job(job_file.parent)
    if job["initial_settle_s"] != 1. or job["final_hold_s"] != 2. or job["mode"] != "positive":
        raise ValueError("Probe requires the unchanged positive control with 1s settle and 2s final hold")
    sdk_root = Path(sdk_root).resolve(strict=True)
    sdk_sources = [sdk_root / "exts/isaacsim.core.experimental.prims/isaacsim/core/experimental/prims/impl/rigid_prim.py",
        sdk_root / "exts/isaacsim.core.experimental.prims/isaacsim/core/experimental/prims/impl/articulation.py",
        sdk_root / "exts/isaacsim.core.experimental.utils/isaacsim/core/experimental/utils/impl/backend.py"]
    for pattern in ("omni.physics.tensors-*/omni/physics/tensors/api.py", "omni.usd.schema.physx-*/plugins/PhysxSchema/resources/generatedSchema.usda"):
        choices = list((sdk_root / "extscache").glob(pattern))
        if len(choices) != 1: raise ValueError("Require one installed SDK tensor API/schema source")
        sdk_sources.extend(choices)
    sources = [Path(row["path"]) for row in job["worker_sources"]]
    sources += [Path(__file__), Path(kernel.__file__), Path(kernel.policy.__file__), *sdk_sources]
    sources = list(dict.fromkeys(path.resolve(strict=True) for path in sources))
    output = Path(output).absolute(); output.mkdir(parents=True, exist_ok=False)
    snapshot = output / "source_snapshot"; snapshot.mkdir()
    records = []
    for index, path in enumerate(sources):
        destination = snapshot / (f"{index:03d}_" + path.name)
        shutil.copyfile(path, destination)
        records.append({"original": base.artifact(path), "snapshot": base.artifact(destination)})
    shutil.copyfile(job_file, output / "physical_job.json")
    from pxr import Usd
    stage = Usd.Stage.Open(str(Path(job["candidate_directory"]) / candidate["scene"]))
    schema = Usd.Stage.Open(str(sdk_sources[-1]))
    contract = {"schema_version": VERSION, "number": job["number"], "physical_job": base.artifact(job_file),
        "physical_job_snapshot": base.artifact(output / "physical_job.json"), "candidate_spec": job["candidate_spec"],
        "runtime_experience": base.artifact(base.selected_experience(candidate)["path"]), "sources": records,
        "sample_every_verified_callback": 1, "physics_dt_s": native.DT,
        "initial_settle_s": job["initial_settle_s"], "final_hold_s": job["final_hold_s"],
        "motor_plan": job["motor_plan"], "authored_scene_settings": settings_snapshot(stage),
        "SDK_schema_fallbacks": settings_snapshot(schema), "model_calls_allowed": 0,
        "task_outcome": "NOT_EVALUATED", "physical_quality": "NOT_EVALUATED",
        "scope": "Diagnostic-only; sampling is not a change to the original acceptance checker"}
    base.save(output / "contract.json", contract)
    load_probe(output)
    return contract


def load_probe(folder):
    folder = Path(folder).resolve(strict=True); contract = physical.read(folder / "contract.json")
    if contract.get("schema_version") != VERSION or contract.get("model_calls_allowed") != 0:
        raise ValueError("Unknown high-rate zero-model probe contract")
    files = [contract["physical_job"], contract["physical_job_snapshot"], contract["candidate_spec"], contract["runtime_experience"]]
    files.extend(record[key] for record in contract["sources"] for key in ("original", "snapshot"))
    if any(base.artifact(row["path"]) != row for row in files): raise ValueError("Frozen probe input/code changed")
    job, candidate = physical.load_job(Path(contract["physical_job"]["path"]).parent)
    if job["motor_plan"] != contract["motor_plan"] or job["number"] != contract["number"]:
        raise ValueError("Probe differs from the original exact physical-control plan")
    return contract, job, candidate


def direct_rigid_readback(view):
    transforms, coms, velocities = [array(getter()) for getter in (view.get_transforms, view.get_coms, view.get_velocities)]
    if (transforms.ndim != 2 or transforms.shape[1] != 7 or coms.shape != transforms.shape
            or velocities.shape != (len(transforms), 6)):
        raise ValueError("Unexpected native rigid tensor shapes")
    paths = list(map(str, view.prim_paths))
    if len(paths) != len(transforms) or len(paths) != len(set(paths)):
        raise ValueError("Native rigid tensor path inventory mismatch")
    return {path: {"position_m": transforms[i, :3].tolist(),
                   "quaternion_wxyz": transforms[i, [6, 3, 4, 5]].tolist(),
                   "local_COM_position_m": coms[i, :3].tolist(),
                   "local_COM_principal_axes_wxyz": coms[i, [6, 3, 4, 5]].tolist(),
                   "COM_velocity_world_v_omega": velocities[i].tolist()} for i, path in enumerate(paths)}


def articulation_readback(robot, selected_paths, *, want_jacobians=True):
    view = robot._physics_articulation_view
    q, qd = array(view.get_dof_positions()), array(view.get_dof_velocities())
    meta = view.get_metatype(0); names = list(meta.dof_names)
    if q.shape != (1, len(names)) or qd.shape != q.shape or names != list(robot.dof_names):
        raise ValueError("Native articulation q/qdot inventory mismatch")
    paths = list(map(str, view.link_paths[0])); transforms = array(view.get_link_transforms())[0]
    velocities = array(view.get_link_velocities())[0]
    result = {"dof_names": names, "q_rad": q[0].tolist(), "qdot_rad_s": qd[0].tolist(),
              "fixed_base": bool(meta.fixed_base), "links": {}, "jacobians_status": "UNAVAILABLE",
              "all_link_paths": paths, "all_link_transforms_xyzw": transforms.tolist(),
              "all_link_COM_twists_world": velocities.tolist()}
    if hasattr(view, "get_coms"):
        result["all_link_local_COM_transforms_xyzw"] = array(view.get_coms())[0].tolist()
    jacobian = None
    if want_jacobians:
        try:
            jacobian = array(view.get_jacobians())[0]
            if not meta.fixed_base or jacobian.shape != (len(paths) - 1, 6, len(names)):
                raise ValueError("Native fixed-base Jacobian layout differs from documented ABI")
            result["jacobians_status"] = "RECORDED_NATIVE_FIXED_BASE"
        except Exception as exc:
            jacobian = None
            result["jacobians_error"] = {"type": type(exc).__name__, "message": str(exc)}
    for path in selected_paths:
        if path not in paths: raise ValueError("Selected hand body absent from articulation link paths")
        i = paths.index(path)
        row = {"native_link_index": i, "transform_xyzw": transforms[i].tolist(),
               "native_COM_twist_world": velocities[i].tolist()}
        if jacobian is not None:
            if i == 0: raise ValueError("Selected hand body cannot be the fixed root link")
            row.update(jacobian=jacobian[i - 1].tolist(), native_J_qdot_world=(jacobian[i - 1] @ qd[0]).tolist())
        result["links"][path] = row
    return result


class HighRateSession(kernel.Session):
    """Same physical startup/reset/controller; sampling after every verified step."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.recorded = 0; self.jacobians_available = True; self.motor_step_index = None

    def advance(self):
        if time.monotonic() - self.wall_start > self.wall_s: raise TimeoutError("Diagnostic wall bound reached")
        before = self.clock.before_command(); self.manager.step(); self.clock.verify_command(before)
        self.sample()

    def sample(self):
        import isaacsim.core.experimental.utils.backend as backend
        self.boundary.require_fresh_contacts(self.clock.events)
        if self.last_frame is not None and self.last_frame["t"] == self.clock.time: return self.last_frame
        before = self.clock.before_command(); started = time.monotonic_ns()
        frame = self.reader.frame(self.clock.time, self.phase)
        frame.update(clock_source="sum_of_verified_PhysX_step_callback_dt", observed_physics_step_callbacks=self.clock.events,
            joint_names=list(self.controller.names), joint_positions=array(self.robot.get_dof_positions())[0].tolist(),
            joint_velocities_rad_s=array(self.robot.get_dof_velocities())[0].tolist(),
            joint_targets_rad=[self.controller.command[name] for name in self.controller.names],
            passive_object_joint_positions_rad=array(self.passive.get_dof_positions())[0].tolist(),
            diagnostic_sampling_phase="post_manager_step_after_exactly_one_verified_callback",
            motor_step_index=self.motor_step_index)
        requested = backend.get_current_backend(["tensor", "usd", "usdrt", "fabric"])
        direct = direct_rigid_readback(self.reader.bodies._physics_rigid_body_view)
        if set(direct) != set(frame["bodies"]): raise ValueError("Wrapper/direct rigid body path sets differ")
        with backend.use_backend("tensor", raise_on_unsupported=True, raise_on_fallback=True):
            positions, quaternions = [array(x) for x in self.reader.bodies.get_world_poses()]
            coms = [array(x) for x in self.reader.bodies.get_coms()]
            velocities = native.velocity_matrix(self.reader.bodies.get_velocities())
        frame["direct_rigid_tensors"] = direct
        wrapper_paths = list(map(str, self.reader.bodies.paths))
        frame["forced_tensor_wrapper"] = {path: {"position_m": positions[i].tolist(), "quaternion_wxyz": quaternions[i].tolist(),
            "local_COM_position_m": coms[0][i].tolist(), "local_COM_principal_axes_wxyz": coms[1][i].tolist(),
            "COM_velocity_world_v_omega": velocities[i].tolist()} for i, path in enumerate(wrapper_paths)}
        selected = [self.contract["sensor_binding"][key] for key in ("palm_body", "contact_body", "thumb_contact_body")]
        art = articulation_readback(self.robot, selected, want_jacobians=self.jacobians_available)
        self.jacobians_available = art["jacobians_status"] == "RECORDED_NATIVE_FIXED_BASE"
        frame["native_articulation"] = art
        after = self.clock.before_command()
        if before != after: raise RuntimeError("Physics advanced between wrapper and direct diagnostic reads")
        frame["readback_transaction"] = {"physics_callbacks_before": before[0], "physics_callbacks_after": after[0],
            "physics_time_before_s": before[1], "physics_time_after_s": after[1], "no_intervening_physics_step": True,
            "monotonic_start_ns": started, "monotonic_end_ns": time.monotonic_ns(), "requested_wrapper_backend": requested,
            "rigid_tensor_entity_valid": bool(self.reader.bodies.is_physics_tensor_entity_valid()),
            "wrapper_path_order": wrapper_paths, "reader_declared_path_order": list(self.reader.paths),
            "direct_tensor_path_order": list(direct)}
        # Retain only the original small sensor frame in the bounded safety tail;
        # the complete diagnostic tensors remain in the lossless on-disk stream.
        self.trace.append({key: value for key, value in frame.items() if key not in
                           ("native_articulation", "direct_rigid_tensors", "forced_tensor_wrapper")})
        self.stream.write(json.dumps(frame, allow_nan=False) + "\n"); self.stream.flush()
        self.recorded += 1; self.last_frame = frame
        return frame


def execute_original_control(session, job):
    """Replay only the frozen engineering actions, followed by its exact hold."""
    events = []
    for index, action in enumerate(job["motor_plan"]["steps"]):
        session.phase = "scripted_motor_control"; session.motor_step_index = index; before = session.clock.time
        session.controller.execute(action)
        events.append({"index": index, "action": action, "start_s": before, "end_s": session.clock.time})
    session.phase = "final_hold"; session.motor_step_index = None
    name = session.controller.names[0]
    session.controller.execute({"joint_targets_rad": {name: session.controller.command[name]}, "duration_s": job["final_hold_s"]})
    return events


def run(folder, output, wall_s=240.):
    if not math.isfinite(wall_s) or not 30 <= wall_s <= 600: raise ValueError("Bound diagnostic wall time to30..600s")
    if os.environ.get("PRB_ISAAC_LOCK_HELD") != "1": raise ValueError("Run the physical diagnostic under the shared resource guard")
    contract, job, candidate = load_probe(folder)
    output = Path(output).absolute(); output.mkdir(parents=True, exist_ok=False)
    report = {"schema_version": EXECUTION, "status": "STARTING", "number": contract["number"],
        "contract": base.artifact(Path(folder) / "contract.json"), "model_calls": 0, "task_outcome": "NOT_EVALUATED",
        "physical_quality": "NOT_EVALUATED", "source_persona_outcome": "NOT_EVALUATED",
        "original_acceptance_checker_executed": False}
    base.save(output / "execution_started.json", report)
    app, session, exit_code = None, None, 1; start = time.monotonic()
    try:
        from isaacsim import SimulationApp
        gpu = int(os.environ.get("PRB_GPU_INDEX", "0"))
        if gpu < 0: raise ValueError("GPU index must be nonnegative")
        app = native.create_sdk_app(SimulationApp, {"headless": True, "multi_gpu": False, "active_gpu": gpu,
            "physics_gpu": gpu, "limit_cpu_threads": 4, "create_new_stage": False, "fast_shutdown": True,
            "extra_args": ["--/renderer/multiGpu/enabled=false", "--/app/renderer/enabled=false", "--/app/fastShutdown=true"]},
            experience=contract["runtime_experience"]["path"])
        import carb.settings, omni.kit.app, omni.usd
        if not carb.settings.get_settings().get_as_bool("/app/fastShutdown"): raise RuntimeError("Expected official fast standalone exit")
        omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.core.experimental.prims", True)
        physical_contract = {"candidate_directory": job["candidate_directory"], "sensor_binding": job["sensors"], "reset_state": job["reset_state"]}
        session = HighRateSession(physical_contract, candidate, output, start, wall_s)
        session.start(app)
        base.save(output / "effective_scene_settings.json", {"settings": settings_snapshot(omni.usd.get_context().get_stage()),
            "articulation_wrapper_solver_iteration_counts": [array(x).tolist() for x in session.robot.get_solver_iteration_counts()],
            "articulation_wrapper_stabilization_thresholds": array(session.robot.get_stabilization_thresholds()).tolist(),
            "scope": "Runtime composed stage attributes with SDK schemas registered; solver backend may apply further internal constraints"})
        base.save(output / "collision_context.json", collision_context(omni.usd.get_context().get_stage(), candidate, job["sensors"]["support_body"]))
        events = execute_original_control(session, job)
        session.close_trace(); load_probe(folder)
        if session.recorded != session.clock.events: raise RuntimeError("High-rate trace omitted a physics callback")
        base.save(output / "motor_execution_events.json", {"events": events, "model_calls": 0})
        report.update(status="DIAGNOSTIC_COMPLETED", simulation_time_s=session.clock.time,
            physical_step_callback_count=session.clock.events, trace_frames=session.recorded,
            trace_file="trace.jsonl.gz", trace_sha256=base.digest(output / "trace.jsonl.gz"),
            sample_every_verified_callback=1, native_jacobians_available=session.jacobians_available, worker_exit_code_requested=0)
        exit_code = 0
    except Exception as exc:
        report.update(status="ERROR", error_type=type(exc).__name__, error=str(exc), worker_exit_code_requested=1)
        raise
    finally:
        if session is not None:
            try: session.close_trace()
            except Exception as exc:
                exit_code = 1; report.update(status="ERROR", trace_close_error=str(exc), worker_exit_code_requested=1)
        report["wall_s_before_shutdown"] = time.monotonic() - start
        base.save(output / "probe_report.json", report)
        if app is not None:
            base.finish_candidate_worker(app, output, exit_code=exit_code,
                release_callback=session.release_callbacks if session is not None else lambda: None)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__); sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare"); p.add_argument("--job", required=True); p.add_argument("--out", required=True); p.add_argument("--sdk-root", required=True)
    p = sub.add_parser("run"); p.add_argument("--job", required=True); p.add_argument("--out", required=True); p.add_argument("--wall-seconds", type=float, default=240.)
    args = parser.parse_args()
    if args.command == "prepare": result = prepare(args.job, args.out, args.sdk_root)
    else: result = run(args.job, args.out, args.wall_seconds)
    print(json.dumps({"status": result.get("status", "FROZEN_PROBE_NOT_EXECUTED"), "model_calls": 0}))


if __name__ == "__main__": main()
