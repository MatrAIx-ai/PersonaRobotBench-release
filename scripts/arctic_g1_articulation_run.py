"""Source-bound authored hinge cycles using native G1 joint motor commands.

This optional task is explicitly separate from the source `use` label. Physical
object motion is passive; no source trajectory or prescribed object movement is
played. Contracts, geometry, code and plans are frozen before execution. Scalar
normal-force magnitudes need no signed-wrench calibration and make no work or
causal-exclusive-contact claim. Model dispatch is a separate integration step.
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

import numpy as np

import arctic_articulation_cycle as cycle
import arctic_g1_box_use_sensors as sensors
import arctic_g1_box_use_run as motor
import arctic_g1_reset as reset
import arctic_grasp_physx as native
import prepare_arctic_g1_candidate as base
import prepare_arctic_g1_sources as sources
from audit_arctic_g1_initial_collisions import audit as geometry_audit
from prepare_arctic_source_packages import geometry_admitted
from arctic_trace_io import open_trace, iter_trace

ROOT = Path(__file__).resolve().parents[1]
VERSION = "arctic.g1_authored_cycle_job/1"
CONTROL = {"actuation": "joint_motor_targets", "object_motion": "dynamic_contact",
    "direct_state_writes": False, "teleportation": False, "kinematic_state_replay": False,
    "object_kinematic": False, "object_joint_actuation": "passive", "object_joint_motor_enabled": False}


def read(path):
    value = json.loads(Path(path).read_text()); json.dumps(value, allow_nan=False); return value


def source_identity(candidate):
    original = candidate["source"]["source_sample"]
    return {key: original[key] for key in ("dataset", "sample_id", "user_id")}


def verify_native_limit_encoding(degrees, original_radians):
    """USD physics limits are float32 degrees; require the exact encoding.

    No radian/task tolerance is enlarged: e.g.2.5rad converts to the original
    float32 value143.2394561767578deg, whose double roundtrip differs by1.6e-7.
    """
    actual, original = np.asarray(degrees, dtype=float), np.asarray(original_radians, dtype=float)
    if (actual.shape != (2,) or original.shape != (2,) or not np.isfinite(actual).all()
            or not np.isfinite(original).all()
            or not np.array_equal(actual, np.asarray(np.degrees(original), dtype=np.float32).astype(float))):
        raise ValueError("Composed hinge limits differ from original float32 degree encoding")


def native_binding(stage, candidate, *, selected="right_index_PP"):
    """Bind unchanged live USD bodies/hinge; no geometry or source writes."""
    from pxr import Usd, UsdPhysics
    robots = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(candidate["robot_path"])):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            body = UsdPhysics.RigidBodyAPI(prim)
            if body.GetRigidBodyEnabledAttr().Get() is False or body.GetKinematicEnabledAttr().Get():
                raise ValueError("Every native robot body must remain enabled and dynamic")
            robots.append(str(prim.GetPath()))
    robots.sort()
    if len(set(robots)) != 96 or len(robots) != 96:
        raise ValueError("Require all96 native full-G1/Sharpa rigid bodies")
    selected_paths = [p for p in robots if p.rsplit("/", 1)[-1] == selected]
    if len(selected_paths) != 1 or not selected_paths[0].startswith("/World/Robot/RightHand/"):
        raise ValueError("Select one actual right-hand rigid body")
    objects = candidate["object_bodies"]
    if len(objects) != 2:
        raise ValueError("Require the original two-body articulated object")
    for path in objects:
        prim = stage.GetPrimAtPath(path)
        body = UsdPhysics.RigidBodyAPI(prim)
        if not body or body.GetKinematicEnabledAttr().Get() or body.GetRigidBodyEnabledAttr().Get() is False:
            raise ValueError("Both original object parts must remain passive dynamic bodies")
    joints = [p for p in Usd.PrimRange(stage.GetPrimAtPath("/World/Object")) if p.IsA(UsdPhysics.RevoluteJoint)]
    if len(joints) != 1:
        raise ValueError("Require exactly one unchanged native revolute joint")
    prim = joints[0]; joint = UsdPhysics.RevoluteJoint(prim)
    if (list(map(str, joint.GetBody0Rel().GetTargets())) != [objects[0]] or
            list(map(str, joint.GetBody1Rel().GetTargets())) != [objects[1]]):
        raise ValueError("Native hinge part order differs")
    verify_native_limit_encoding([joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()],
                                 candidate["source_binding"]["object_joint_limits_rad"])
    drive = UsdPhysics.DriveAPI.Get(prim, "angular")
    if drive and any(float(attr.Get() or 0.) != 0. for attr in
                     (drive.GetStiffnessAttr(), drive.GetDampingAttr(), drive.GetMaxForceAttr())):
        raise ValueError("Object joint must have no active motor")
    rotation = joint.GetLocalRot0Attr().Get()
    frame = {"position_m": list(joint.GetLocalPos0Attr().Get()),
             "quaternion_wxyz": [rotation.GetReal(), *list(rotation.GetImaginary())]}
    axis = {"X": [1., 0., 0.], "Y": [0., 1., 0.], "Z": [0., 0., 1.]}[str(joint.GetAxisAttr().Get())]
    return {"schema_version": "arctic.g1_authored_cycle_sensors/1", "number": candidate["number"],
        "robot_bodies": robots, "object_bodies": objects, "moving_body": objects[1], "fixed_body": objects[0],
        "selected_hand_body": selected_paths[0], "filters": [*robots, "/World/Table"],
        "joint_path": str(prim.GetPath()), "joint_frame0": frame, "joint_axis": axis,
        "support_body": "/World/Table", "support_mirror_filters": list(objects),
        "max_contact_count": 8192, "physics_dt_s": candidate["physics_dt_s"],
        "scope": cycle.SCOPE, "force_quantity": "Sum of measured unsigned normal patch magnitudes on one exact hand/moving-part pair; not signed work"}


def bind_contract(frozen, candidate, binding):
    contract = cycle.validate_contract(frozen.get("contract"))
    if frozen.get("schema_version") != cycle.FROZEN_SCHEMA or frozen.get("contract_sha256") != cycle._digest(contract):
        raise ValueError("Require an unchanged frozen authored-cycle contract")
    if contract["sample"] != source_identity(candidate):
        raise ValueError("Authored contract belongs to another exact source identity")
    if (contract.get("source_numeric_sha256") != candidate["source"]["source_sha256"]
            or contract.get("source_action_label") != candidate["source"]["source_sample"]["action"]):
        raise ValueError("Authored contract must retain the exact original source hash and separate action label")
    b = contract["binding"]
    expected = {"hand_body": binding["selected_hand_body"], "object_body": binding["fixed_body"],
        "support_body": binding["support_body"], "moving_body": binding["moving_body"], "joint_path": binding["joint_path"]}
    if any(b.get(key) != value for key, value in expected.items()):
        raise ValueError("Frozen contract body/joint binding differs from native scene")
    asset = candidate["source_binding"]["object_urdf"]
    limits = contract["independent_joint_limits"]
    if (limits["asset_path"] != asset["path"] or limits["asset_sha256"] != asset["sha256"]
            or [limits["lower_rad"], limits["upper_rad"]] != candidate["source_binding"]["object_joint_limits_rad"]
            or contract["object_name"] != candidate["source"]["source_sample"]["action"].split(" ", 1)[1]):
        raise ValueError("Frozen task uses another object's independent limits")
    return contract


def author_contract(prepared, output, *, preset, selected="right_index_PP"):
    """Prospective new task definition from independent asset limits only."""
    from pxr import Usd
    if preset != "half_range_cycle_v1":
        raise ValueError("Explicit named authored-task opt-in required")
    spec = sources.preflight(prepared)
    binding = native_binding(Usd.Stage.Open(str(Path(prepared) / spec["scene"])), spec, selected=selected)
    lower, upper = spec["source_binding"]["object_joint_limits_rad"]
    asset = spec["source_binding"]["object_urdf"]
    contract = {"schema_version": cycle.CONTRACT_SCHEMA, "scope": cycle.SCOPE,
        "sample": source_identity(spec), "object_name": spec["source"]["source_sample"]["action"].split(" ", 1)[1],
        "sequence": ["closed", "open", "closed"],
        "binding": {"entity_id": "authored_hand_moving_part", "hand_body": binding["selected_hand_body"],
            "object_body": binding["fixed_body"], "support_body": binding["support_body"],
            "moving_body": binding["moving_body"], "joint_path": binding["joint_path"]},
        "independent_joint_limits": {"lower_rad": lower, "upper_rad": upper,
            "asset_path": asset["path"], "asset_sha256": asset["sha256"], "joint_name": "rotation",
            "basis": "independent_object_asset_limits_not_query_motion"},
        "criteria": {"closed_max_rad": lower + .05 * (upper - lower), "open_min_rad": lower + .5 * (upper - lower),
            "hold_s": .5, "max_gap_s": 1 / 120, "max_rest_velocity_rad_s": .1,
            "min_transition_contact_force_N": .5, "joint_limit_tolerance_rad": 1e-4},
        "criteria_rationale": "Prospective authored exercise: closed lower5% and open halfway through independent URDF range;0.5s rest holds,0.1rad/s rest bound,0.5N measured finger/lid normal force on both transitions, two240Hz callback gap limit,1e-4rad numerical joint tolerance. Fixed before controls/model calls; no source endpoint or observed success was used.",
        "embodiment_description": "Fixed-base native29DOF G1 with two22DOF Sharpa hands; one explicitly bound right-hand contact body.",
        "fixture_assumptions": ["Original source first-frame object pose, hinge angle and authentic mesh/limits preserved.",
            "Authored support table; dynamic two-part object with gravity and passive hinge; no root or object targets after reset.",
            "Task is only a new hinge cycle, not brewing, dispensing, typing, full source-use success, or persona consistency.",
            "Contact force is a magnitude criterion, not a signed-work or exclusive-causality criterion."],
        "authored_task_preset": preset, "source_action_label": spec["source"]["source_sample"]["action"],
        "source_numeric_sha256": spec["source"]["source_sha256"]}
    return cycle.freeze_contract(contract, output)


def prepare(prepared, frozen_contract, output, *, mode, motor_plan=None, selected="right_index_PP"):
    from pxr import Usd
    if mode not in ("positive", "no_action", "wrong_action") or (mode == "no_action") != (motor_plan is None):
        raise ValueError("Explicit positive/wrong-action motor plans required; no-action has none")
    spec = sources.preflight(prepared); frozen = read(frozen_contract)
    stage = Usd.Stage.Open(str(Path(prepared) / spec["scene"]))
    binding = native_binding(stage, spec, selected=selected); bind_contract(frozen, spec, binding)
    geometry = geometry_audit(prepared)
    if not geometry_admitted(geometry) or geometry.get("boundary_touch_pairs"):
        raise ValueError("Complete initial enabled-collider separation is required")
    plan = None if motor_plan is None else motor.validate_plan(read(motor_plan), spec)
    output = Path(output).absolute(); output.mkdir(parents=True, exist_ok=False)
    for name, source in (("frozen_contract.json", frozen_contract), ("motor_plan.json", motor_plan)):
        if source is not None: shutil.copyfile(source, output / name)
    base.save(output / "complete_geometry_audit.json", geometry)
    dependencies = [Path(__file__), Path(cycle.__file__), Path(sensors.__file__), Path(motor.__file__),
        Path(reset.__file__), Path(native.__file__), Path(base.__file__), Path(sources.__file__),
        ROOT / "scripts/arctic_trace_io.py", ROOT / "scripts/arctic_grasp_measurements.py",
        ROOT / "scripts/arctic_box_use_contract.py", ROOT / "scripts/audit_arctic_g1_initial_collisions.py",
        ROOT / "scripts/prepare_arctic_source_packages.py", *[ROOT / p for p in native.EXECUTION_DEPENDENCIES]]
    originals = {str(p.resolve()): base.artifact(p) for p in dependencies}
    snapshots = []
    for path, record in originals.items():
        destination = output / "source_snapshot" / Path(path).relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(path, destination)
        snap = base.artifact(destination)
        if snap["sha256"] != record["sha256"]: raise ValueError("Worker producer changed while freezing")
        snapshots.append(snap)
    job = {"schema_version": VERSION, "number": spec["number"], "mode": mode,
        "candidate_directory": str(Path(prepared).resolve()), "candidate_spec": base.artifact(Path(prepared) / "g1_candidate.json"),
        "contract": base.artifact(output / "frozen_contract.json"), "sensors": binding,
        "reset_state": reset.capture_object_reset(stage, spec), "motor_plan": plan,
        "motor_plan_file": None if motor_plan is None else base.artifact(output / "motor_plan.json"),
        "complete_geometry_audit": base.artifact(output / "complete_geometry_audit.json"),
        "worker_sources": list(originals.values()), "worker_source_snapshots": snapshots,
        "initial_settle_s": 1., "final_hold_s": 2., "initial_penetration_limit_m": .002,
        "scope": cycle.SCOPE, "model_calls_allowed": 0, "source_use_outcome": "NOT_VALIDATED",
        "source_persona_outcome": "NOT_VALIDATED", "runtime": "actual240Hz CPU PhysX; joint-motor targets only after declared reset"}
    base.save(output / "job.json", job); load_job(output); return job


def load_job(folder, *, inspect_usd=True):
    folder = Path(folder).resolve(strict=True); job = read(folder / "job.json")
    if job.get("schema_version") != VERSION or job.get("model_calls_allowed") != 0:
        raise ValueError("Unsupported zero-model authored-cycle job")
    files = [job["candidate_spec"], job["contract"], job["complete_geometry_audit"], *job["worker_sources"], *job["worker_source_snapshots"]]
    if job["motor_plan_file"] is not None: files.append(job["motor_plan_file"])
    for record in files:
        if base.artifact(record["path"]) != record: raise ValueError("Frozen authored-cycle input/code changed")
    original = {r["path"]: r for r in job["worker_sources"]}
    expected = {str(folder / "source_snapshot" / Path(p).relative_to(ROOT)): r for p, r in original.items()}
    if len(expected) != len(job["worker_source_snapshots"]): raise ValueError("Frozen producer coverage differs")
    for row in job["worker_source_snapshots"]:
        if row["path"] not in expected or any(row[k] != expected[row["path"]][k] for k in ("sha256", "bytes")):
            raise ValueError("Frozen producer bytes do not match original logical source")
    spec = sources.preflight(job["candidate_directory"]); frozen = read(job["contract"]["path"])
    geometry = read(job["complete_geometry_audit"]["path"])
    if (not geometry_admitted(geometry) or geometry.get("boundary_touch_pairs")
            or geometry.get("candidate_spec_sha256") != job["candidate_spec"]["sha256"]
            or geometry.get("scene_sha256") != spec["scene_sha256"]
            or geometry.get("candidate") != job["candidate_directory"]):
        raise ValueError("Complete geometry proof does not admit this exact candidate")
    if spec["number"] != job["number"]: raise ValueError("Native source identity changed")
    bind_contract(frozen, spec, job["sensors"])
    if inspect_usd:
        # CPU preparation can inspect USD directly. An Isaac worker must first
        # initialize SimulationApp so its ABI-compatible USD bindings win.
        from pxr import Usd
        stage = Usd.Stage.Open(str(Path(job["candidate_directory"]) / spec["scene"]))
        rebind_stage(stage, job, spec, frozen)
    if job["mode"] == "no_action":
        if job["motor_plan"] is not None or job["motor_plan_file"] is not None: raise ValueError("No-action contains a plan")
    elif job["mode"] not in ("positive", "wrong_action") or motor.validate_plan(read(job["motor_plan_file"]["path"]), spec) != job["motor_plan"]:
        raise ValueError("Invalid frozen motor plan")
    return job, spec, frozen


def rebind_stage(stage, job, spec, frozen):
    actual = native_binding(stage, spec, selected=job["sensors"]["selected_hand_body"].rsplit("/", 1)[-1])
    if actual != job["sensors"]: raise ValueError("Native source/sensor binding changed")
    bind_contract(frozen, spec, actual)
    if not reset.same_reset(reset.capture_object_reset(stage, spec), job["reset_state"]):
        raise ValueError("Native source reset changed")


def contact_magnitude(row, binding):
    """Exact selected-body patch magnitudes from complete raw native topology."""
    raw = row["raw_normal"]; col = binding["robot_bodies"].index(binding["selected_hand_body"])
    part = binding["object_bodies"].index(binding["moving_body"])
    count, start = raw["pair_counts"][part][col], raw["pair_start_indices"][part][col]
    if type(count) is not int or count < 0 or type(start) is not int or start < 0:
        raise ValueError("Invalid raw selected-pair topology")
    ids, values = raw["occupied_indices"], raw["force_N"]
    if len(ids) != len(values) or len(set(ids)) != len(ids): raise ValueError("Malformed raw occupied index map")
    lookup = dict(zip(ids, values)); result = 0.
    for i in range(start, start + count):
        value = lookup[i]
        if len(value) != 1 or not math.isfinite(value[0]): raise ValueError("Invalid raw scalar normal force")
        result += abs(value[0])
    return result


def export_frame(row, binding, contract):
    """No resampling, synthetic forces, source-trajectory values or timestamp edits."""
    b = contract["binding"]
    def measurement(value, unit, entity, origin, pair=None):
        item = {"value": value, "unit": unit, "entity_id": entity, "origin": origin,
            "source": "sensor" if origin == "contact_report" else "simulator_state", "valid": row["valid"]}
        if pair is not None: item["body_pair"] = pair
        return item
    return {"t": row["t"], "measurements": {
        "object_joint_angle": measurement(row["q_rad"], "rad", b["joint_path"], "joint_state_readback"),
        "object_joint_velocity": measurement(row["qdot_rad_s"], "rad/s", b["joint_path"], "joint_velocity_readback"),
        "hand_contact_force": measurement(contact_magnitude(row, binding), "N", b["entity_id"], "contact_report", [b["hand_body"], b["moving_body"]]),
        "object_control_source": measurement("contact_dynamics", "1", b["object_body"], "control_audit")}}


def score(job, frozen, trace_path):
    telemetry = {"schema_version": cycle.TRACE_SCHEMA, "sample": frozen["contract"]["sample"],
        "contract_sha256": frozen["contract_sha256"], "control": dict(CONTROL),
        "provenance": {"kind": "robot_execution", "producer": VERSION, "run_id": str(Path(trace_path).resolve()), "clock": "measured"},
        "frames": [export_frame(row, job["sensors"], frozen["contract"]) for row in iter_trace(trace_path)]}
    return cycle.score_cycle(frozen, telemetry)


def readback_diagnostic(output, phase, **details):
    """Retain startup evidence even if an SDK extension aborts the process."""
    modules = {}
    for name in ("numpy", "scipy", "warp", "torch"):
        module = sys.modules.get(name)
        if module is not None:
            modules[name] = {"version": getattr(module, "__version__", None),
                             "path": getattr(module, "__file__", None)}
    record = {"phase": phase, "python": sys.version, "modules": modules,
              "physics_device": "cpu", "model_calls": 0, **details}
    base.save(Path(output) / ("readback_" + phase + ".json"), record)
    print("G1_AUTHORED_CYCLE_READBACK", phase, json.dumps(details), flush=True)


def run(folder, output, *, wall_s=120.):
    if type(wall_s) not in (int, float) or not math.isfinite(wall_s) or not 10 <= wall_s <= 600:
        raise ValueError("Use bounded10..600second wall limit and shared resource guard")
    job, spec, frozen = load_job(folder, inspect_usd=False)
    output = Path(output).absolute(); output.mkdir(parents=True, exist_ok=False)
    report = {"schema_version": "arctic.g1_authored_cycle_execution/1", "number": job["number"], "mode": job["mode"],
        "status": "STARTING", "job": base.artifact(Path(folder) / "job.json"), "scope": cycle.SCOPE,
        "authored_cycle_outcome": "NOT_EVALUABLE", "source_use_outcome": "NOT_VALIDATED", "source_persona_outcome": "NOT_VALIDATED",
        "model_calls": 0, "source_motion_replayed": False, "control": dict(CONTROL), "random_seed": None}
    base.save(output / "execution_started.json", report)
    start = time.monotonic(); app = None; subscriptions = []; exit_code = 1; trace_path = output / "trace.jsonl.gz"
    try:
        readback_diagnostic(output, "before_application",
                            loaded_pxr_modules=sorted(name for name in sys.modules if name.startswith("pxr")))
        from isaacsim import SimulationApp
        gpu = int(os.environ.get("PRB_GPU_INDEX", "0"))
        app = native.create_sdk_app(SimulationApp, {"headless": True, "multi_gpu": False, "active_gpu": gpu,
            "physics_gpu": gpu, "limit_cpu_threads": 4, "create_new_stage": False, "fast_shutdown": True,
            "extra_args": ["--/renderer/multiGpu/enabled=false", "--/app/renderer/enabled=false", "--/app/fastShutdown=true"]},
            experience=base.selected_experience(spec)["path"])
        import omni.usd, omni.timeline, omni.physx, omni.kit.app
        omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.core.experimental.prims", True)
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager
        SimulationManager.enable_usd_notice_handler(True)
        context = omni.usd.get_context(); context.open_stage(str(Path(job["candidate_directory"]) / spec["scene"]))
        for _ in range(5): app.update()
        rebind_stage(context.get_stage(), job, spec, frozen)
        robot = Articulation(spec["articulation_path"], reset_xform_op_properties=False)
        passive = Articulation(spec["object_bodies"][0], reset_xform_op_properties=False)
        probe = RigidPrim(spec["observed_body_paths"], reset_xform_op_properties=False)
        reader = sensors.BoxUseReader(job["sensors"], passive)
        if not reset.same_reset(reset.capture_object_reset(context.get_stage(), spec), job["reset_state"]): raise ValueError("Actual source pose differs before setup")
        native.register_existing_physics_scene(SimulationManager, context.get_stage())
        SimulationManager.setup_simulation(dt=spec["physics_dt_s"], device="cpu")
        if SimulationManager.get_active_physics_engine() != "physx": raise RuntimeError("Actual native PhysX required")
        omni.timeline.get_timeline_interface().play(); app.update()
        readback_diagnostic(output, "before_cpu_array", articulation_valid=bool(passive.valid),
                            passive_dof_count=int(passive.num_dofs))
        # This allocates only a disposable CPU index array. It neither changes
        # scene state nor supplies a substitute for actual joint-limit data.
        import warp as wp
        index_probe = wp.array([0], dtype=wp.int32, device="cpu")
        readback_diagnostic(output, "before_native_limits", cpu_index_probe=index_probe.numpy().tolist())
        native_limits = passive.get_dof_limits()
        readback_diagnostic(output, "after_native_limits",
                            native_shapes=[list(value.shape) for value in native_limits],
                            native_devices=[str(value.device) for value in native_limits])
        lower, upper = [sensors.array(v) for v in native_limits]
        if lower.shape != (1, 1) or upper.shape != (1, 1) or not np.allclose([lower[0, 0], upper[0, 0]], spec["source_binding"]["object_joint_limits_rad"], atol=1e-6, rtol=0): raise ValueError("Runtime native hinge limits differ")
        clock = native.PhysicsStepClock(expected_dt=spec["physics_dt_s"]); phase = "initial_settle"
        streams = []; count = 0; penetration = 0.; controller = None
        def advance():
            nonlocal count, penetration
            if time.monotonic() - start > wall_s: raise TimeoutError("Authored-cycle wall bound reached")
            before = clock.before_command(); SimulationManager.step(); clock.verify_command(before)
            boundary.require_fresh_contacts(clock.events)
            row = reader.frame(t=clock.time, callback_index=clock.events, phase=phase)
            row.update(joint_names=controller.names, joint_positions_rad=sensors.array(robot.get_dof_positions())[0].tolist(),
                joint_targets_rad=[controller.command[n] for n in controller.names], clock_source="sum_of_verified_actual_PhysX_callbacks")
            streams[0].write(json.dumps(row, allow_nan=False) + "\n"); count += 1
            if phase == "initial_settle":
                raw = row["raw_normal"]; lookup = dict(zip(raw["occupied_indices"], raw["separations_m"]))
                for counts, starts in zip(raw["pair_counts"], raw["pair_start_indices"]):
                    for n, offset in zip(counts[:len(job["sensors"]["robot_bodies"])], starts):
                        for i in range(offset, offset + n): penetration = max(penetration, -float(lookup[i][0]))
        controller = motor.RampedController(motor.ActualRobot(robot), advance, spec, probe)
        boundary = reset.ResetBoundary(job["reset_state"]); initialization = boundary.apply(controller, passive, output)
        subscriptions.append(omni.physx.get_physx_interface().subscribe_physics_step_events(clock.on_step))
        events = []
        with open_trace(trace_path, "xt") as stream:
            streams.append(stream)
            def hold(seconds): return controller.execute({"joint_targets_rad": {controller.names[0]: controller.command[controller.names[0]]}, "duration_s": seconds})
            hold(job["initial_settle_s"])
            for i, action in enumerate((job["motor_plan"] or {}).get("steps", [])):
                phase = "authored_motor_control"; before = clock.time; observed = controller.execute(action)
                events.append({"index": i, "action": action, "start_s": before, "end_s": clock.time, "measured_joint_positions_rad": observed["joint_positions_rad"]})
            phase = "final_hold"; hold(job["final_hold_s"])
        result = score(job, frozen, trace_path)
        setup_ok = penetration <= job["initial_penetration_limit_m"]
        base.save(output / "authored_cycle_score.json", result)
        base.save(output / "motor_execution_events.json", {"kind": "authored_engineering_control", "model_calls": 0, "events": events})
        report.update(status="PHYSICAL_CONTROL_COMPLETED", authored_cycle_outcome=result["authored_cycle_outcome"],
            accepted_authored_cycle_success=setup_ok and result["authored_cycle_outcome"] == "PASS",
            initial_setup_outcome="PASS" if setup_ok else "FAIL_INITIAL_ROBOT_OBJECT_PENETRATION", initial_penetration_max_m=penetration,
            frames=count, physical_step_callback_count=clock.events, simulation_time_s=clock.time, physics_device="cpu", physics_engine="physx",
            trace=base.artifact(trace_path), contract=job["contract"], object_initialization=initialization,
            worker_exit_code_requested=0, object_state_writes_after_reset=0)
        # The live USD stage cache now contains legitimate physical motion.
        # Initial native/reset binding was checked before timeline playback;
        # final provenance checks must read frozen bytes, not compare end poses
        # with the declared initial reset through that cached live stage.
        load_job(folder, inspect_usd=False); exit_code = 0
    except Exception as exc:
        report.update(status="ERROR", error_type=type(exc).__name__, error=str(exc), worker_exit_code_requested=1)
        raise
    finally:
        report["wall_s_before_shutdown"] = time.monotonic() - start
        def release():
            while subscriptions: subscriptions.pop().unsubscribe()
        try: base.save(output / "verification.json", report)
        except BaseException:
            if app is not None: base.finish_candidate_worker(app, output, exit_code=1, release_callback=release)
            raise
        print("G1_AUTHORED_CYCLE_RESULT", json.dumps({k: report.get(k) for k in ("status", "authored_cycle_outcome", "model_calls")}), flush=True)
        if app is not None: base.finish_candidate_worker(app, output, exit_code=exit_code, release_callback=release)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("contract"); q.add_argument("--prepared", type=Path, required=True); q.add_argument("--out", type=Path, required=True)
    q.add_argument("--preset", choices=("half_range_cycle_v1",), required=True); q.add_argument("--selected", default="right_index_PP")
    q = sub.add_parser("prepare"); q.add_argument("--prepared", type=Path, required=True); q.add_argument("--contract", type=Path, required=True); q.add_argument("--out", type=Path, required=True)
    q.add_argument("--mode", choices=("positive", "no_action", "wrong_action"), required=True); q.add_argument("--motor-plan", type=Path); q.add_argument("--selected", default="right_index_PP")
    q = sub.add_parser("preflight"); q.add_argument("--job", type=Path, required=True)
    q = sub.add_parser("run"); q.add_argument("--job", type=Path, required=True); q.add_argument("--out", type=Path, required=True); q.add_argument("--wall-seconds", type=float, default=120.)
    args = p.parse_args()
    if args.command == "contract": result = author_contract(args.prepared, args.out, preset=args.preset, selected=args.selected)
    elif args.command == "prepare": result = prepare(args.prepared, args.contract, args.out, mode=args.mode, motor_plan=args.motor_plan, selected=args.selected)
    elif args.command == "preflight": result = load_job(args.job)[0]
    else: result = run(args.job, args.out, wall_s=args.wall_seconds)
    print(json.dumps({key: result[key] for key in ("schema_version", "number", "status", "authored_cycle_outcome", "contract_sha256") if key in result}))


if __name__ == "__main__": main()
