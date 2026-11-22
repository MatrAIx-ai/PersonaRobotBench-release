"""Author and physically smoke-test a complete G1 + Sharpa ARCTIC candidate.

Preparation is CPU-only. ``control`` deliberately starts Isaac and must be run
under the host's shared simulator lock/resource guard. Its no-op/joint-nudge
checks establish a motor interface, never an ARCTIC task or persona pass.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PORTABLE = ROOT / "examples/real_human/signing_humanoid_cohort38/shared/assets"
VERSION = "arctic.g1_candidate/1"
PREPARATION_SOURCES = ("scripts/arctic_grasp_physx.py", "scripts/arctic_grab_registry.py",
                       "scripts/arctic_motor_skills.py", "scripts/arctic_grasp_quality.py")
DEFAULT_EXPERIENCE = ROOT / "scripts/arctic_g1_physics_worker.kit"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def artifact(path):
    path = Path(path).resolve(strict=True)
    if not path.is_file():
        raise ValueError("Require a regular input file")
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest(path)}


def save(path, data):
    path = Path(path)
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def vector(value, size, label):
    if (not isinstance(value, (list, tuple)) or len(value) != size or
            any(type(x) not in (int, float) or not math.isfinite(x) for x in value)):
        raise ValueError(label + " must contain finite numbers")
    return [float(x) for x in value]


def validate_action(action, joints, current, *, dt=1 / 240):
    if not isinstance(action, dict) or set(action) != {"joint_targets_rad", "duration_s"}:
        raise ValueError("Use joint_targets_rad and duration_s only")
    duration = action["duration_s"]
    if type(duration) not in (int, float) or not math.isfinite(duration) or not .05 <= duration <= 5:
        raise ValueError("Motor command duration must be 0.05..5 seconds")
    targets = action["joint_targets_rad"]
    if not isinstance(targets, dict) or not targets or set(targets) - set(joints):
        raise ValueError("Every requested target must name an actual robot joint")
    command = dict(current)
    for name, value in targets.items():
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("Joint targets must be finite numbers")
        lower, upper = joints[name]["limits_rad"]
        if not lower <= value <= upper:
            raise ValueError("Target exceeds unchanged native limit: " + name)
        command[name] = float(value)
    steps = max(1, round(duration / dt))
    return command, steps


class G1JointController:
    """Actual articulation targets; object/root-pose setters are not exposed."""

    def __init__(self, robot, advance, spec, body_probe=None):
        self.robot, self.advance, self.spec, self.body_probe = robot, advance, spec, body_probe
        self.names = list(robot.dof_names)
        if len(set(self.names)) != len(self.names) or set(self.names) != set(spec["joints"]):
            raise ValueError("Runtime DOFs differ from the frozen whole-robot interface")
        self.command = dict(spec["initial_joint_positions_rad"])
        self.t = 0.

    def reset_robot(self):
        """Initialization-only robot state reset, with no object manipulation."""
        import numpy as np
        if self.t != 0:
            raise ValueError("Open a fresh candidate for another reset")
        q = np.asarray([[self.command[n] for n in self.names]], dtype=np.float32)
        self.robot.set_joint_positions(q)
        self.robot.set_joint_velocities(np.zeros_like(q))
        self.robot.set_joint_position_targets(q)
        return self.observe()

    def observe(self):
        import numpy as np
        q = np.asarray(self.robot.get_joint_positions()[0], dtype=float)
        dq = np.asarray(self.robot.get_joint_velocities()[0], dtype=float)
        if q.shape != (len(self.names),) or dq.shape != q.shape or not np.isfinite(q).all() or not np.isfinite(dq).all():
            raise RuntimeError("Invalid measured whole-robot joint state")
        result = {"time_s": self.t, "joint_names": list(self.names),
                  "joint_positions_rad": q.tolist(), "joint_velocities_rad_s": dq.tolist(),
                  "commanded_targets_rad": [self.command[n] for n in self.names],
                  "measurement_source": "Actual Isaac articulation and rigid-body readback"}
        if self.body_probe is not None:
            positions, quaternions = self.body_probe.get_world_poses()
            positions = np.asarray(positions.numpy() if hasattr(positions, "numpy") else positions)
            quaternions = np.asarray(quaternions.numpy() if hasattr(quaternions, "numpy") else quaternions)
            if not np.isfinite(positions).all() or not np.isfinite(quaternions).all():
                raise RuntimeError("Invalid measured body pose")
            result.update(body_paths=self.spec["observed_body_paths"],
                          body_positions_m=positions.tolist(), body_quaternions_wxyz=quaternions.tolist())
        return result

    def execute(self, action):
        import numpy as np
        command, steps = validate_action(action, self.spec["joints"], self.command, dt=self.spec["physics_dt_s"])
        self.command = command
        self.robot.set_joint_position_targets(np.asarray([[command[n] for n in self.names]], dtype=np.float32))
        for _ in range(steps):
            self.advance()
            self.t += self.spec["physics_dt_s"]
        return self.observe()


def _native_fixture(destination, resource_root, number):
    from arctic_grasp_physx import build_scene
    return build_scene(destination, root=resource_root, number=number,
                       contact_link="right_index_PP", thumb_contact_link="right_thumb_DP",
                       solver_profile="pgs", grasp_object_part="base", enable_wrist_rotation=False)


def compose_full_robot(stage, g1_asset, hand_assets, source, *, palm_offset_m=(-.35, 0., .10)):
    """Replace the Cartesian carriage with 29 body + 44 native finger DOFs."""
    import numpy as np
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
    offset = vector(list(palm_offset_m), 3, "Authored initial palm offset")
    if not stage.RemovePrim("/World/Fixture"):
        raise ValueError("Expected native Cartesian fixture before G1 replacement")
    UsdGeom.Xform.Define(stage, "/World/Robot")
    body = UsdGeom.Xform.Define(stage, "/World/Robot/Body")
    body.GetPrim().GetReferences().AddReference(str(Path(g1_asset).resolve(strict=True)))
    body.GetPrim().GetVariantSet("Physics").SetVariantSelection("physx")
    physical = {p.GetName(): p for p in Usd.PrimRange(body.GetPrim()) if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    for name in ("pelvis", "left_wrist_yaw_link", "right_wrist_yaw_link"):
        if name not in physical:
            raise ValueError("G1 asset lacks physical body: " + name)
    # Upright robot placement is authored once. The source object/table remain
    # in their original numerical world; no hand reference path is replayed.
    cache = UsdGeom.XformCache()
    wrist = cache.GetLocalToWorldTransform(physical["right_wrist_yaw_link"])
    desired = np.asarray(source["hand_position"]) + np.asarray(offset)
    translation = desired - np.asarray(wrist.ExtractTranslation())
    body.MakeMatrixXform().Set(Gf.Matrix4d().SetTranslate(Gf.Vec3d(*translation)))
    mount_records, hand_links = {}, {}
    for side in ("left", "right"):
        cache = UsdGeom.XformCache()
        wrist_prim = physical[side + "_wrist_yaw_link"]
        rubber = [p for p in Usd.PrimRange(wrist_prim) if p.GetName() == side + "_rubber_hand"]
        if len(rubber) != 1:
            raise ValueError("Require one documented stock-palm mounting origin per wrist")
        wrist_world = cache.GetLocalToWorldTransform(wrist_prim)
        rubber_local = cache.GetLocalToWorldTransform(rubber[0]) * wrist_world.GetInverse()
        mount_translation = rubber_local.ExtractTranslation()
        mount_rotation = Gf.Rotation(Gf.Vec3d(0., 1., 0.), 90.)
        mount_matrix = Gf.Matrix4d().SetRotate(mount_rotation)
        mount_matrix.SetTranslateOnly(mount_translation)
        desired_hand = mount_matrix * wrist_world
        rubber[0].SetActive(False)
        hand = UsdGeom.Xform.Define(stage, "/World/Robot/" + side.title() + "Hand")
        hand.GetPrim().GetReferences().AddReference(str(Path(hand_assets[side]).resolve(strict=True)))
        hand.GetPrim().GetVariantSet("Physics").SetVariantSelection("physx")
        links = {p.GetName(): str(p.GetPath()) for p in Usd.PrimRange(hand.GetPrim()) if p.HasAPI(UsdPhysics.RigidBodyAPI)}
        palm_path = links.get(side + "_hand_C_MC")
        if not palm_path:
            raise ValueError("Missing exact native Sharpa palm")
        current = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(palm_path))
        hand.MakeMatrixXform().Set(current.GetInverse() * desired_hand)
        joint = UsdPhysics.FixedJoint.Define(stage, "/World/Robot/Mount_" + side)
        joint.CreateBody0Rel().SetTargets([wrist_prim.GetPath()])
        joint.CreateBody1Rel().SetTargets([palm_path])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*mount_translation))
        joint.CreateLocalRot0Attr(Gf.Quatf(mount_rotation.GetQuat()))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0., 0., 0.))
        joint.CreateLocalRot1Attr(Gf.Quatf(1.))
        hand_links[side] = links
        mount_records[side] = {"wrist_body": str(wrist_prim.GetPath()), "palm_body": palm_path,
            "position_local_m": list(mount_translation), "rotation_local_xyzw": [0., math.sqrt(.5), 0., math.sqrt(.5)],
            "basis": "Original USD stock-rubber-palm translation; declared +90deg Y Sharpa adapter"}
    joints, q0 = {}, {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Robot")):
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(prim).CreateKinematicEnabledAttr(False)
            UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(True)
            prim.CreateAttribute("physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool).Set(False)
        if not prim.IsA(UsdPhysics.RevoluteJoint):
            continue
        name = prim.GetName()
        if name in joints:
            raise ValueError("Whole-robot DOF names must be unique")
        native = UsdPhysics.RevoluteJoint(prim)
        limits = [math.radians(native.GetLowerLimitAttr().Get()), math.radians(native.GetUpperLimitAttr().Get())]
        hand = "Hand/" in str(prim.GetPath())
        # New whole-body condition starts with a declared neutral robot shape;
        # preserve the released hand vector in provenance rather than silently
        # clamping its serialized boundary values to a different robot reset.
        value = 0.
        if not all(math.isfinite(v) for v in limits) or not limits[0] <= value <= limits[1]:
            raise ValueError("Initial joint value exceeds native limits: " + name)
        drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(8. if hand else 2000.)
        drive.CreateDampingAttr(.8 if hand else 80.)
        drive.CreateMaxForceAttr(1.5 if hand else 100.)
        drive.CreateTargetPositionAttr(math.degrees(value))
        drive.CreateTargetVelocityAttr(0.)
        joints[name] = {"path": str(prim.GetPath()), "limits_rad": limits,
                        "group": "hand" if hand else "body"}
        q0[name] = value
    if sum(v["group"] == "body" for v in joints.values()) != 29 or sum(v["group"] == "hand" for v in joints.values()) != 44:
        raise ValueError("Expected full G1 29DOF and two native 22DOF Sharpa hands")
    pelvis = UsdGeom.XformCache().GetLocalToWorldTransform(physical["pelvis"])
    anchor = UsdPhysics.FixedJoint.Define(stage, "/World/Robot/BaseAnchor")
    anchor.CreateBody1Rel().SetTargets([physical["pelvis"].GetPath()])
    anchor.CreateLocalPos0Attr(Gf.Vec3f(*pelvis.ExtractTranslation()))
    anchor.CreateLocalRot0Attr(Gf.Quatf(pelvis.ExtractRotationQuat()))
    UsdPhysics.ArticulationRootAPI.Apply(anchor.GetPrim())
    anchor.GetPrim().AddAppliedSchema("PhysxArticulationAPI")
    anchor.GetPrim().CreateAttribute("physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool).Set(False)
    anchor.GetPrim().CreateAttribute("physxArticulation:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(32)
    anchor.GetPrim().CreateAttribute("physxArticulation:solverVelocityIterationCount", Sdf.ValueTypeNames.Int).Set(8)
    return {"robot_path": "/World/Robot", "pelvis_body": str(physical["pelvis"].GetPath()),
            "joints": joints, "initial_joint_positions_rad": q0, "hand_links": hand_links,
            "hand_mounts": mount_records, "authored_body_translation_m": translation.tolist(),
            "authored_initial_palm_offset_from_source_wrist_m": offset,
            "base_mode": "fixed", "self_collision_enabled": False,
            "runtime_root_pose_commands": False, "runtime_object_commands": False}


def prepare(resource_root, output, *, number=412, g1_asset=None, left_hand_asset=None,
            palm_offset_m=(-.35, 0., .10), experience=None):
    from pxr import Usd, UsdGeom, UsdPhysics, UsdUtils
    resource_root, output = Path(resource_root).resolve(strict=True), Path(output).absolute()
    if output.exists():
        raise FileExistsError("Use a fresh candidate directory")
    output.mkdir(parents=True)
    preparation_sources = [artifact(ROOT / p) for p in PREPARATION_SOURCES]
    runtime_experience = artifact(experience or DEFAULT_EXPERIENCE)
    native = _native_fixture(output / "initial.usda", resource_root, number)
    stage = Usd.Stage.Open(str(output / "initial.usda"))
    g1 = Path(g1_asset or PORTABLE / "00_g1_29dof_rev_1_0.usda").resolve(strict=True)
    hands = {"left": Path(left_hand_asset or PORTABLE / "08_left_sharpa_wave.usda").resolve(strict=True),
             "right": Path(native["assets"]["hand"]["path"]).resolve(strict=True)}
    robot = compose_full_robot(stage, g1, hands, native["source"], palm_offset_m=palm_offset_m)
    if any(p.IsA(UsdPhysics.PrismaticJoint) for p in Usd.PrimRange(stage.GetPrimAtPath("/World/Robot"))):
        raise ValueError("A whole-G1 candidate must not contain Cartesian carriage joints")
    stage.GetRootLayer().Save()
    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(output / "initial.usda"))
    if unresolved:
        raise ValueError("Whole-G1 scene has unresolved dependencies")
    dependencies = {Path(p.realPath).resolve() for p in layers if p.realPath}
    dependencies.update(Path(p).resolve() for p in assets)
    dependencies.discard((output / "initial.usda").resolve())
    observed = [robot["pelvis_body"], robot["hand_mounts"]["left"]["palm_body"],
                robot["hand_mounts"]["right"]["palm_body"], *native["object_bodies"]]
    spec = {"schema_version": VERSION, "number": number, "scene": "initial.usda", **robot,
        "physics_dt_s": 1 / 240, "observed_body_paths": observed,
        "articulation_path": "/World/Robot/BaseAnchor",
        "source": native["source"], "original_checker": artifact(native["config"]),
        "original_checker_thresholds_changed": False, "object_bodies": native["object_bodies"],
        "support_body": native["support_body"], "grasp_object_body": native["grasp_object_body"],
        "source_persona_outcome": "NOT_VALIDATED", "task_outcome": "NOT_EVALUABLE",
        "readiness": "CPU_AUTHORED_REQUIRES_PHYSICAL_CONTROLS_AND_FROZEN_ASTRA_ADAPTER",
        "scope": "Complete fixed-base G1 body with physically mounted native Sharpa hands; authored manipulation candidate",
        "future_source_motion_in_observation": False, "source_full_body_reconstruction": False,
        "robot_reset": "Authored zero native joint coordinates; source hand vector retained as provenance only",
        "action_interface": {"skill": "command_joint_positions", "joint_names": sorted(robot["joints"]),
            "targets": "Explicit named subset of native robot joints; unspecified targets persist",
            "duration_s": [.05, 5.], "control": "Actual force-drive joint position targets, no Cartesian fixture"},
        "required_acceptance": ["motor_readback", "task_positive", "task_no_action", "task_wrong_action",
                                "checker_measurements", "Astra Medium receipt/action audit", "measured-state replay"],
        "asset_dependencies": [artifact(p) for p in sorted(dependencies)],
        "generator": artifact(__file__), "preparation_sources": preparation_sources,
        "runtime_experience": runtime_experience,
        "runtime_configuration": {"headless": True, "renderer_required": False,
            "experience_selection": "Explicit frozen physics-only Kit experience, never the full default application",
            "task_argv_forwarded_to_kit": False, "fast_shutdown": True,
            "worker_exit": "Official standalone SDK fast worker exit after evidence flush and timeline stop",
            "full_extension_cleanup_fixed": False},
        "motor_smoke_criteria": {"max_joint_tracking_error_rad": .2, "max_fixed_pelvis_drift_m": .005,
            "minimum_directional_fraction_of_nudge": .5, "max_nudge_tracking_error_rad": .05,
            "scope": "Prospectively fixed diagnostic criteria, separate from original ARCTIC task thresholds"},
        "source_config_sha256": native["config_sha256"],
        "scene_sha256": digest(output / "initial.usda")}
    snapshot = output / "generator_snapshot.py"
    with snapshot.open("xb") as stream:
        stream.write(Path(__file__).read_bytes())
    spec["generator_snapshot"] = artifact(snapshot)
    save(output / "g1_candidate.json", spec)
    preflight(output)
    return spec


def preflight(prepared):
    prepared = Path(prepared).resolve(strict=True)
    spec = json.loads((prepared / "g1_candidate.json").read_text())
    if spec.get("schema_version") != VERSION or spec.get("scene") != "initial.usda":
        raise ValueError("Unsupported candidate schema/scene")
    if digest(prepared / spec["scene"]) != spec["scene_sha256"]:
        raise ValueError("Prepared scene changed")
    for row in [spec["original_checker"], spec["generator"], spec["generator_snapshot"], spec["runtime_experience"],
                *spec["asset_dependencies"], *spec["preparation_sources"]]:
        if artifact(row["path"]) != row:
            raise ValueError("Candidate input/dependency changed")
    if spec.get("runtime_root_pose_commands") is not False or spec.get("runtime_object_commands") is not False:
        raise ValueError("Candidate must forbid runtime root/object pose control")
    return spec


def selected_experience(spec, override=None):
    """Require the explicitly frozen Kit experience, including CLI overrides."""
    selected = artifact(override or spec["runtime_experience"]["path"])
    if selected != spec["runtime_experience"]:
        raise ValueError("Runtime experience differs from the frozen candidate; prepare a fresh condition")
    return selected


def finish_candidate_worker(app, output, *, exit_code, release_callback, timeline=None, finish=None):
    """Release owned events, then deliver the real outcome to official fast exit.

    The SDK helper stops the timeline and delivers stop callbacks before exiting.
    A callback-release failure is always an environment error, even when motor
    measurements passed. All caller-owned evidence streams must be closed first.
    """
    if type(exit_code) is not int or exit_code < 0:
        raise ValueError("Explicit nonnegative worker exit code required")
    try:
        release_callback()
    except BaseException as exc:
        exit_code = 1
        try:
            save(Path(output) / "candidate_callback_cleanup_error.json",
                 {"status": "ERROR", "error_type": type(exc).__name__, "error": str(exc),
                  "worker_exit_code_requested": 1, "physical_result_unchanged": True})
        except Exception:
            pass
    if finish is None:
        from arctic_grasp_physx import finish_sdk_worker
        finish = finish_sdk_worker
    finish(app, output, shutdown="fast", exit_code=exit_code, timeline=timeline)
    return exit_code  # A test double may return; the actual fast SDK does not.


def control(prepared, output, *, mode, joint="right_shoulder_pitch_joint", delta_rad=.05, wall_s=75., experience=None):
    """Run bounded real joint readback. Parent must own the shared GPU lock."""
    import numpy as np
    spec = preflight(prepared)
    runtime_experience = selected_experience(spec, experience)
    if mode not in ("no_action", "joint_nudge") or joint not in spec["joints"]:
        raise ValueError("Choose an actual candidate joint and supported diagnostic mode")
    if type(delta_rad) not in (int, float) or not math.isfinite(delta_rad) or not 0 < abs(delta_rad) <= .1:
        raise ValueError("Diagnostic nudge must be finite and within 0.1 rad")
    if not math.isfinite(wall_s) or not 10 <= wall_s <= 300:
        raise ValueError("Bound wall time to 10..300 seconds; also use the external host guard")
    output = Path(output).absolute()
    output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    report = {"schema_version": "arctic.g1_motor_smoke/1", "number": spec["number"], "mode": mode,
              "candidate_spec": artifact(Path(prepared) / "g1_candidate.json"),
              "status": "RUNNING", "task_outcome": "NOT_EVALUABLE", "source_persona_outcome": "NOT_VALIDATED",
              "model_calls": 0, "object_pose_commands_after_reset": 0, "root_pose_commands_after_reset": 0,
              "wall_limit_s": wall_s, "runtime_experience": runtime_experience,
              "scope": "Whole-G1 motor/readback diagnostic; task controls remain required"}
    save(output / "control_started.json", report)
    app = None
    subscriptions = []
    trace_path = output / "measured_trace.jsonl"
    try:
        from isaacsim import SimulationApp
        from arctic_grasp_physx import create_sdk_app
        gpu = int(os.environ.get("PRB_GPU_INDEX", "0"))
        if gpu < 0:
            raise ValueError("PRB_GPU_INDEX must be nonnegative")
        app = create_sdk_app(SimulationApp,
            {"headless": True, "multi_gpu": False, "active_gpu": gpu, "physics_gpu": gpu,
             "limit_cpu_threads": 4, "create_new_stage": False, "fast_shutdown": True,
             "extra_args": ["--/renderer/multiGpu/enabled=false", "--/app/renderer/enabled=false",
                            "--/app/fastShutdown=true"]},
            experience=runtime_experience["path"])
        import carb.settings
        actual_fast = carb.settings.get_settings().get_as_bool("/app/fastShutdown")
        report["sdk_shutdown"] = {"requested": "fast", "effective_fast_shutdown": actual_fast,
            "full_extension_cleanup_fixed": False,
            "scope": "Official standalone worker exit; retained v2 full-cleanup crash remains unresolved"}
        if not actual_fast:
            raise RuntimeError("Effective SDK shutdown setting differs from the frozen fast-worker condition")
        import omni.kit.app
        manager = omni.kit.app.get_app().get_extension_manager()
        manager.set_extension_enabled_immediate("isaacsim.core.experimental.prims", True)
        import omni.usd, omni.timeline, omni.physx
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager
        from arctic_grasp_physx import register_existing_physics_scene, PhysicsStepClock, initialize_passive_object_joint
        context = omni.usd.get_context()
        context.open_stage(str(Path(prepared).resolve() / spec["scene"]))
        for _ in range(5):
            app.update()
        robot = Articulation(spec["articulation_path"], reset_xform_op_properties=False)
        passive = Articulation(spec["object_bodies"][0], reset_xform_op_properties=False)
        probe = RigidPrim(spec["observed_body_paths"], reset_xform_op_properties=False)
        register_existing_physics_scene(SimulationManager, context.get_stage())
        SimulationManager.setup_simulation(dt=spec["physics_dt_s"], device="cpu")
        if SimulationManager.get_active_physics_engine() != "physx":
            raise RuntimeError("Whole-G1 control requires the actual PhysX backend")
        omni.timeline.get_timeline_interface().play()
        app.update()
        lower, upper = passive.get_dof_limits()
        lower, upper = lower.numpy(), upper.numpy()
        angle = float(spec["source"]["object_joint_rad"])
        if lower.shape != (1, 1) or upper.shape != (1, 1) or not lower[0, 0] <= angle <= upper[0, 0]:
            raise ValueError("Released source hinge exceeds unchanged native object limits")
        report["object_initialization"] = initialize_passive_object_joint(passive, angle, output)

        class ActualArticulation:
            dof_names = list(robot.dof_names)
            def set_joint_positions(self, q): robot.set_dof_positions(q)
            def set_joint_velocities(self, q): robot.set_dof_velocities(q)
            def set_joint_position_targets(self, q): robot.set_dof_position_targets(q)
            def get_joint_positions(self): return robot.get_dof_positions().numpy()
            def get_joint_velocities(self): return robot.get_dof_velocities().numpy()

        step_clock = PhysicsStepClock(expected_dt=spec["physics_dt_s"])
        subscriptions.append(omni.physx.get_physx_interface().subscribe_physics_step_events(step_clock.on_step))

        def advance():
            if time.monotonic() - start > wall_s:
                raise TimeoutError("Whole-G1 control wall limit exceeded")
            before = step_clock.before_command()
            SimulationManager.step()
            step_clock.verify_command(before)

        controller = G1JointController(ActualArticulation(), advance, spec, probe)
        initial_robot = controller.reset_robot()
        frames = []
        with trace_path.open("x") as stream:
            def record(row):
                row["passive_object_joint_positions_rad"] = passive.get_dof_positions().numpy()[0].tolist()
                row["observed_physics_step_callbacks"] = step_clock.events
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                frames.append(row)
            record(initial_robot)
            record(controller.execute({"joint_targets_rad": {joint: controller.command[joint]}, "duration_s": 1.}))
            initial = frames[-1]["joint_positions_rad"][controller.names.index(joint)]
            target = controller.command[joint] + (delta_rad if mode == "joint_nudge" else 0.)
            for _ in range(4):
                record(controller.execute({"joint_targets_rad": {joint: target}, "duration_s": .25}))
        final = frames[-1]["joint_positions_rad"][controller.names.index(joint)]
        moved = final - initial
        directional = moved * math.copysign(1., delta_rad)
        criteria = spec["motor_smoke_criteria"]
        tracking = max(abs(q - target) for row in frames[1:] for q, target in
                       zip(row["joint_positions_rad"], row["commanded_targets_rad"]))
        pelvis_index = spec["observed_body_paths"].index(spec["pelvis_body"])
        pelvis0 = np.asarray(frames[0]["body_positions_m"][pelvis_index])
        drift = max(float(np.linalg.norm(np.asarray(row["body_positions_m"][pelvis_index]) - pelvis0)) for row in frames)
        passed = tracking <= criteria["max_joint_tracking_error_rad"] and drift <= criteria["max_fixed_pelvis_drift_m"]
        if mode == "joint_nudge":
            passed = passed and directional >= criteria["minimum_directional_fraction_of_nudge"] * abs(delta_rad) and abs(final - target) <= criteria["max_nudge_tracking_error_rad"]
        report.update(status="PASS_MOTOR_READBACK" if passed else "FAIL_MOTOR_READBACK",
                      control_execution_completed=True, joint=joint, measured_initial_rad=initial,
                      target_rad=target, measured_final_rad=final, measured_delta_rad=moved,
                      absolute_tracking_error_rad=abs(final - target), measured_robot_dofs=len(controller.names),
                      whole_robot_tracking_error_max_rad=tracking, fixed_pelvis_drift_max_m=drift,
                      diagnostic_criteria=criteria, observed_physics_step_callbacks=step_clock.events,
                      simulation_time_s=controller.t, trace=artifact(trace_path),
                      native_task_checkers_executed=False)
        preflight(prepared)
    except Exception as exc:
        report.update(status="ERROR", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        report["wall_s_before_shutdown"] = time.monotonic() - start
        exit_code = 0 if report["status"] == "PASS_MOTOR_READBACK" else 1

        def release_owned_callback():
            while subscriptions:
                subscription = subscriptions.pop()
                unsubscribe = getattr(subscription, "unsubscribe", None)
                if unsubscribe is not None:
                    unsubscribe()
                subscription = None

        try:
            save(output / "motor_smoke.json", report)
        except BaseException:
            if app is not None:
                finish_candidate_worker(app, output, exit_code=1, release_callback=release_owned_callback)
            raise
        if app is not None:
            finish_candidate_worker(app, output, exit_code=exit_code, release_callback=release_owned_callback)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--resource-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--number", type=int, default=412)
    p.add_argument("--g1-asset", type=Path)
    p.add_argument("--left-hand-asset", type=Path)
    p.add_argument("--palm-offset", type=float, nargs=3, default=(-.35, 0., .10))
    p.add_argument("--experience", type=Path, default=DEFAULT_EXPERIENCE,
                   help="Explicit physics-only Kit experience bound into the candidate")
    p = sub.add_parser("preflight")
    p.add_argument("--prepared", type=Path, required=True)
    p = sub.add_parser("control")
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=("no_action", "joint_nudge"), required=True)
    p.add_argument("--joint", default="right_shoulder_pitch_joint")
    p.add_argument("--delta-rad", type=float, default=.05)
    p.add_argument("--wall-seconds", type=float, default=75.)
    p.add_argument("--experience", type=Path,
                   help="Optional explicit path; must match the candidate's frozen experience")
    args = parser.parse_args(argv)
    if args.command == "prepare":
        spec = prepare(args.resource_root, args.out, number=args.number, g1_asset=args.g1_asset,
                       left_hand_asset=args.left_hand_asset, palm_offset_m=args.palm_offset,
                       experience=args.experience)
        print(json.dumps({"status": spec["readiness"], "number": spec["number"], "robot_dofs": len(spec["joints"]), "out": str(args.out)}))
    elif args.command == "preflight":
        spec = preflight(args.prepared)
        print(json.dumps({"status": "PASS_FROZEN_CPU_INPUTS", "number": spec["number"], "robot_dofs": len(spec["joints"])}))
    else:
        report = control(args.prepared, args.out, mode=args.mode, joint=args.joint,
                         delta_rad=args.delta_rad, wall_s=args.wall_seconds, experience=args.experience)
        print(json.dumps({"status": report["status"], "task_outcome": report["task_outcome"]}))
        return 0 if report["status"] == "PASS_MOTOR_READBACK" else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
