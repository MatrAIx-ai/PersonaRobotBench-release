"""Bounded G1 tool engineering for clips 113/685, never a benchmark success shortcut.

The peeler probe commands the actual G1 and measures a physical grasp/lift with
the existing peeler. It is an authored calibration fixture, not source replay or
a peeling positive control. Original assets, trajectories and criteria are read
only. The release audit keeps both clips excluded until complete task controls
and independent source-persona scoring exist. No API/model call is supported.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PEEL = ROOT / "motion_player/task_models/groups/peel_potato"
HELPERS = ROOT / "motion_player/interaction/196_success_v11/evidence/196_success_v11/tested_scripts"


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def material_observability(clip, signals):
    """Do not equate a clamp-position Boolean with mass or damage measurement.

    These are measurement requirements, not replacement task thresholds. The
    original food/nail checkers remain the authorities for their task results.
    """
    if clip not in (113, 685):
        raise ValueError("Only audited tool clips 113 and 685 are supported")
    required = ({"detached_skin_area", "initial_skin_area", "retained_edible_mass", "initial_edible_mass", "tool_core_depth", "hand_tool_contact"}
                if clip == 113 else {"initial_nail_lengths", "final_nail_lengths", "target_nail_ids", "tissue_damage_area", "hand_tool_contact", "clipper_joint_state"})
    present = {key for key, value in signals.items() if value is not None}
    missing = sorted(required - present)
    return {"status": "COMPLETE_MEASUREMENT_SCHEMA" if not missing else "MISSING_MEASUREMENTS",
            "missing": missing, "task_success": None,
            "note": "Presence does not prove measurement validity or task success; frozen checker execution is still required."}


def cylinder_intrusion(points, center, axis, radius, half_length):
    """Measured point intrusion into a finite cylindrical food core, in metres.

    A collision diagnostic only: it never replaces lost-food mass or sets a
    success threshold. Points beyond the cylinder ends are not inside the core.
    """
    import numpy as np
    points, center, axis = map(lambda x: np.asarray(x, dtype=float), (points, center, axis))
    if (points.ndim != 2 or points.shape[1] != 3 or center.shape != (3,) or axis.shape != (3,)
            or not np.isfinite(np.r_[points.ravel(), center, axis, radius, half_length]).all()):
        raise ValueError("Finite Nx3 tool points required")
    length = float(np.linalg.norm(axis))
    if not length or radius <= 0 or half_length <= 0:
        raise ValueError("Nondegenerate cylinder required")
    axis /= length
    delta = points-center
    axial = delta @ axis
    radial = np.linalg.norm(delta-axial[:, None]*axis, axis=1)
    depth = np.minimum(radius-radial, half_length-np.abs(axial))
    return {"intruding_points": int(np.sum(depth > 0)),
            "maximum_sampled_intrusion_m": float(np.maximum(depth, 0).max(initial=0)),
            "scope": "Sampled tool-point collision diagnostic, not a continuum cutting/material-loss model"}


def build113(output):
    """Derive a supported peeler grasp fixture with full 43-DOF G1 composition."""
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics, Gf, Sdf
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = PEEL / "initial.usda"
    source_hash = sha(source)
    sys.path.insert(0, str(HELPERS))
    geometry = importlib.import_module("interaction_geometry")
    grasp = importlib.import_module("contact_box_grasp")
    stage = Usd.Stage.CreateNew(str(output / "initial.usda"))
    stage.GetRootLayer().subLayerPaths = [str(source)]
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    stage.Load()
    errors = [str(e) for p in stage.TraverseAll() for e in p.GetPrimIndex().localErrors]
    if errors:
        raise ValueError("Unresolved active G1 composition: " + str(errors[:3]))
    joints = [p for p in Usd.PrimRange(stage.GetPrimAtPath("/World/Robot")) if p.IsA(UsdPhysics.RevoluteJoint)]
    if len(joints) != 43:
        raise ValueError(f"Expected complete G1 29 + 14 hand DOFs, got {len(joints)}")
    q = read(PEEL / "scene.json")["initial_joint_positions_rad"]
    graph = geometry.joint_graph(stage)
    rotation = np.eye(3)
    # Explicit authored calibration placement. No source-object reconstruction claim.
    target = np.array([.36, .19, 1.00])
    offset = np.array([.085, -.035, -.012])
    handle_center = target + rotation @ offset
    closed, delta, gaps = grasp.fit_box(stage, q, "left", offset, np.array([.05, .0115, .012]))
    opened = {**q, **{n: v - 4 * delta.get(n, 0) for n, v in closed.items() if n.startswith("left_hand_")}}
    tight = {n: float(v + .75 * delta.get(n, 0)) for n, v in closed.items() if n.startswith("left_hand_")}
    limits = {p.GetName(): (math.radians(UsdPhysics.RevoluteJoint(p).GetLowerLimitAttr().Get()),
                           math.radians(UsdPhysics.RevoluteJoint(p).GetUpperLimitAttr().Get())) for p in joints}
    opened = {n: float(np.clip(v, *limits[n])) for n, v in opened.items()}
    tight = {n: float(np.clip(v, *limits[n])) for n, v in tight.items()}
    start, error = geometry.palm_ik(stage, opened, "left", target + [0, 0, .10], rotation, graph)
    descend, descend_error = geometry.palm_ik(stage, start, "left", target, rotation, graph)
    lift, lift_error = geometry.palm_ik(stage, {**descend, **tight}, "left", target + [0, 0, .10], rotation, graph)
    for e in (error, descend_error, lift_error):
        if e["position_m"] > .01 or e["rotation_rad"] > .15:
            raise ValueError("G1 peeler approach is unreachable: " + str(e))
    # Author reset joint poses consistently; subsequent actuation uses drives only.
    geometry.author_pose(stage, geometry.forward_kinematics(*graph, start))
    peeler = stage.GetPrimAtPath("/World/Objects/peeler")
    peeler_root = handle_center + [.04, 0, 0]
    UsdGeom.Xformable(peeler).MakeMatrixXform().Set(Gf.Matrix4d().SetTranslate(Gf.Vec3d(*peeler_root)))
    pedestal = UsdGeom.Cube.Define(stage, "/World/ToolProbeSupport")
    pedestal.CreateSizeAttr(1)
    pedestal.AddTranslateOp().Set(Gf.Vec3d(*[float(handle_center[0]), float(handle_center[1]), float(handle_center[2] - .012 - .020)]))
    pedestal.AddScaleOp().Set(Gf.Vec3f(.09, .021, .04))
    pedestal.CreateDisplayColorAttr([Gf.Vec3f(.25, .28, .32)])
    UsdPhysics.CollisionAPI.Apply(pedestal.GetPrim())
    # Declare the usual fixed-base assembly; do not weld the hand or tool.
    anchors = []
    for p in Usd.PrimRange(stage.GetPrimAtPath("/World/Robot")):
        if p.IsA(UsdPhysics.FixedJoint):
            joint = UsdPhysics.FixedJoint(p)
            if not joint.GetBody0Rel().GetTargets() and joint.GetBody1Rel().GetTargets():
                anchors.append(str(p.GetPath()))
    if not anchors:
        raise ValueError("Expected existing fixed-base G1 constraint")
    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            p.CreateAttribute("physxRigidBody:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(32)
            p.CreateAttribute("physxRigidBody:solverVelocityIterationCount", Sdf.ValueTypeNames.Int).Set(8)
    scene = stage.GetPrimAtPath("/World/Physics")
    scene.CreateAttribute("physxScene:timeStepsPerSecond", Sdf.ValueTypeNames.Int).Set(240)
    stage.GetRootLayer().Save()
    assert sha(source) == source_hash
    report = dict(schema="v2d_tool_probe.v1", clip_id=113,
        status="G1_PEELER_PROBE_PREPARED_NOT_TASK_READY", model_calls=0,
        scope="Authored prepositioned tool grasp/lift calibration; not source replay, peeling or benchmark success",
        source_scene=str(source), source_scene_sha256=source_hash,
        output_scene_sha256=sha(output / "initial.usda"), complete_G1_revolute_joints=len(joints),
        active_composition_errors=errors, fixed_base_anchors=anchors,
        tool_path="/World/Objects/peeler", tool_source_dimensions_unchanged=True,
        initial_joint_positions_rad=start, closed_hand_positions_rad=tight,
        descend_positions_rad=descend, lift_positions_rad=lift,
        nominal_handle_center_m=handle_center.tolist(), initial_peeler_root_m=peeler_root.tolist(),
        IK_errors={"start": error, "descend": descend_error, "lift": lift_error},
        initial_collision_fit_gaps_m=gaps,
        original_source_motion_used=False, object_runtime_pose_commands=0, hand_tool_constraints=0,
        authored_changes=["Peeler relocated to a reachable pedestal", "Existing complete G1 initialized in fitted approach pose", "Existing solver iterations raised to32/8"],
        missing_task_components=["Potato-hand grasp/holding", "Peeler contact and stripping path", "Edible material/depth measurements", "Full task positive and negative controls"],
        code_sha256=sha(__file__), helper_sha256={p.name: sha(p) for p in [HELPERS / "interaction_geometry.py", HELPERS / "contact_box_grasp.py"]})
    write(output / "build.json", report)
    return report


def probe113(scene, output, mode):
    """Short actual PhysX probe, with a no-action comparison; no success substitution."""
    import numpy as np
    scene = Path(scene).resolve(strict=True)
    build = read(scene.parent / "build.json")
    if sha(scene) != build["output_scene_sha256"]:
        raise ValueError("Probe scene changed after preparation")
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "driver_snapshot.py").write_bytes(Path(__file__).read_bytes())
    report = dict(schema="v2d_tool_control.v1", clip_id=113, status="STARTED", mode=mode,
        model_calls=0, task_success=None, source_persona_success=None, physical_quality=None,
        scope="G1 peeler grasp/lift diagnostic only; not complete peeling or source-motion evaluation",
        scene_sha256=sha(scene), source_scene_sha256=build["source_scene_sha256"],
        object_pose_commands_after_reset=0, hand_tool_constraints=0, external_tool_forces=0,
        code_sha256=sha(__file__))
    write(out / "control.json", report)
    try:
        from isaacsim import SimulationApp
        app = SimulationApp(dict(headless=True, multi_gpu=False, active_gpu=0, physics_gpu=0,
                                 create_new_stage=False, limit_cpu_threads=6,
                                 extra_args=["--/renderer/multiGpu/enabled=false"]))
    except BaseException as exc:
        report.update(status="BOOTSTRAP_FAILED", error=f"{type(exc).__name__}: {exc}", simulation_started=False)
        write(out / "control.json", report)
        raise
    trace = []
    started = time.monotonic()
    try:
        import omni.usd
        import omni.physx
        from isaacsim.core.api import World
        from isaacsim.core.prims import Articulation, RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager
        SimulationManager.enable_usd_notice_handler(True)
        context = omni.usd.get_context()
        context.open_stage(str(scene))
        for _ in range(8):
            app.update()
        stage = context.get_stage()
        hand_paths = [str(p.GetPath()) for p in stage.Traverse() if "left_hand" in str(p.GetPath()) and p.HasAPI(__import__('pxr', fromlist=['UsdPhysics']).UsdPhysics.RigidBodyAPI)]
        world = World(physics_dt=1/240, rendering_dt=1/60, physics_prim_path="/World/Physics", device="cpu")
        robot = world.scene.add(Articulation("/World/Robot", name="g1_tool_probe"))
        tool = world.scene.add(RigidPrim([build["tool_path"]], name="peeler_measurement", reset_xform_properties=False,
                    track_contact_forces=True, contact_filter_prim_paths_expr=[hand_paths], max_contact_count=2048))
        world.reset()
        names = list(robot.dof_names)
        if len(names) != 43:
            raise ValueError(f"Incomplete physical G1: {len(names)} DOFs")
        initial = np.array([build["initial_joint_positions_rad"][n] for n in names], dtype=np.float32)
        robot.set_joint_positions(initial[None]); robot.set_joint_velocities(np.zeros((1, len(names)), dtype=np.float32))
        robot.set_joint_position_targets(initial[None])
        current = initial.copy()
        sim = omni.physx.get_physx_simulation_interface()
        clock = 0.
        def advance(phase, seconds, values=None):
            nonlocal current, clock
            target = current.copy()
            if mode != "no_action" and values:
                for key, value in values.items():
                    target[names.index(key)] = value
            start = current.copy()
            for i in range(round(seconds*240)):
                alpha = (i+1)/(seconds*240); alpha = alpha*alpha*(3-2*alpha)
                robot.set_joint_position_targets((start + (target-start)*alpha)[None])
                sim.simulate(1/240, clock); sim.fetch_results(); clock += 1/240
                if i % 8 == 0:
                    position, rotation = tool.get_world_poses()
                    force = np.asarray(tool.get_contact_force_matrix(dt=1/240))
                    q = np.asarray(robot.get_joint_positions())[0]
                    if not np.isfinite(np.r_[position.ravel(), rotation.ravel(), force.ravel(), q]).all():
                        raise RuntimeError("Nonfinite measured state")
                    trace.append(dict(t=clock, phase=phase, tool_position_m=position[0].tolist(),
                        tool_quaternion_wxyz=rotation[0].tolist(), hand_contact_N=float(np.linalg.norm(force, axis=-1).sum()),
                        joint_positions_rad=q.tolist(), joint_target_max_error_rad=float(np.max(np.abs(q-target)))))
            current = target.copy()
        advance("settle", 1.)
        settled = trace[-1]["tool_position_m"]
        advance("descend", 2., build["descend_positions_rad"])
        advance("close", 1.5, build["closed_hand_positions_rad"])
        advance("lift", 2., {**build["lift_positions_rad"], **build["closed_hand_positions_rad"]})
        advance("hold", 1.)
        holding = [x for x in trace if x["phase"] == "hold"]
        rise = float(np.median([x["tool_position_m"][2] for x in holding]) - settled[2])
        contact_fraction = float(np.mean([x["hand_contact_N"] > .1 for x in holding]))
        grasp_pass = rise >= .05 and contact_fraction >= .8
        report.update(status="PROBE_COMPLETED", robot_dof_count=len(names), joint_names=names,
            lift_m=rise, hold_hand_contact_fraction=contact_fraction,
            maximum_measured_hand_contact_N=max(x["hand_contact_N"] for x in trace),
            initial_tool_drift_m=float(np.linalg.norm(np.asarray(settled)-build["initial_peeler_root_m"])),
            grasp_lift_diagnostic=bool(grasp_pass), expected_grasp_lift=(mode != "no_action"),
            expected_outcome_matched=bool(grasp_pass == (mode != "no_action")),
            complete_peeling_control=False, simulated_seconds=clock, elapsed_seconds=time.monotonic()-started)
        write(out / "trace.json", trace)
        report["trace_sha256"] = sha(out / "trace.json")
        write(out / "control.json", report)
    except BaseException as exc:
        import traceback
        report.update(status="PROBE_ERROR", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc(), elapsed_seconds=time.monotonic()-started)
        write(out / "control.json", report)
        raise
    finally:
        app.close()
    return report


def audit(output, probe_root=None):
    """Release exclusions with precise reusable inputs, never read old PASS as G1 PASS."""
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    source = {s["number"]: s for s in read(ROOT / "motion_player/index.json")["samples"]}
    rows = []
    data_root = Path(os.environ.get("PRB_DATA_ROOT", ROOT)).resolve()
    for clip in (113, 685):
        criteria_path = ROOT / f"reports/v2d_tasks/interface_snapshots/20261107/clip_{clip}/criteria.json"
        criteria = read(criteria_path)
        missing = (["G1 potato grasp/support controller", "G1 physical peeler grasp and stripping controller", "Measured edible-material retention and cut depth", "Full task positive/no-action/wrong-depth controls", "Frozen ActionSense support-only persona criterion"] if clip == 113 else
                   ["Handheld clipper articulation with a pressure-operated jaw", "G1 physical tool grasp and squeeze controller", "Reachable nail target with measurable retained length and tissue proxy damage", "Full G1 positive/no-action/wrong-target/injury controls", "G1 calibrated source-persona contract"])
        row = dict(clip_id=clip, dataset=source[clip]["dataset"], sample_id=source[clip]["sample_id"],
            user_id=source[clip]["user_id"], release_status="EXCLUDED_NEEDS_G1_TOOL_AND_MATERIAL_CONTROLS",
            ready=False, task_success=None, physical_quality=None, source_persona_success=None,
            source_criteria_status=criteria["status"], missing_components=missing,
            source_criteria_path=str(criteria_path.relative_to(ROOT)), source_criteria_sha256=sha(criteria_path),
            original_criteria_unchanged=True, inference_calls=0,
            legacy_scope="Mounted Cartesian blade plus fixed core; not G1" if clip == 113 else "World-anchored two-prismatic-axis nail coupon fixture; not G1 or a hinged clipper",
            reusable_paths=[str(PEEL.relative_to(ROOT)), "scripts/components_food_b05.py"] if clip == 113 else ["scripts/components_hands_nail.py", "success_check/rules/test_nail_trimming.py"],
            reason="Existing tool geometry is reusable. Complete G1 task execution and negative controls are not established.")
        manifest = read(ROOT / "manifests" / (source[clip]["dataset"] + ".json"))["samples"]
        sample = next(s for s in manifest if s["sample_id"] == source[clip]["sample_id"])
        row["source_inputs"] = {key: {"path": str(data_root / value), "exists": (data_root / value).is_file()}
                                for key, value in sample.get("files", {}).items()}
        row["available_explicit_persona_fields"] = sample.get("available_user_metadata", [])
        if clip == 113:
            inventory = {}
            for sample in manifest:
                motion = sample.get("files", {}).get("motion")
                if motion and (data_root / motion).is_file():
                    user = sample["user_id"]
                    inventory.setdefault(user, {"motion_samples": 0, "actions": set(), "potato_peeling_samples": 0})
                    inventory[user]["motion_samples"] += 1
                    inventory[user]["actions"].add(sample["action"])
                    inventory[user]["potato_peeling_samples"] += int(sample["action"].lower() == "peel a potato")
            row["local_support_inventory"] = {user: {**values, "actions": sorted(values["actions"])} for user, values in inventory.items()}
            row["source_criterion_note"] = "Released ActionSense profile information and local Xsens history exist; the old empty motion-criterion file does not imply absent user metadata. Extract and validate independent support features before creating a new frozen checker."
        if clip == 113 and probe_root:
            p = Path(probe_root)
            row["engineering_controls"] = {str(path.parent.relative_to(p)): {**read(path),
                "launch_outcome": read(path.parent / "launch_outcome.json") if (path.parent / "launch_outcome.json").is_file() else None}
                for path in sorted(p.glob("*/control.json"))}
            row["material_measurement_audit"] = material_observability(113, {"peeled_fraction": 0., "retained_fraction": 1.})
        rows.append(row)
    report = dict(schema="v2d_tool_release_audit.v1", rows=rows,
        code_sha256=sha(__file__), no_benchmark_trials=True, model_calls=0,
        interpretation="A local G1 tool probe is an engineering diagnostic, never task/persona success. These two clips remain outside the usable release until the declared missing controls pass.")
    write(out / "exclusions.json", report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build113"); build.add_argument("--output", type=Path, required=True)
    probe = sub.add_parser("probe113"); probe.add_argument("--scene", type=Path, required=True); probe.add_argument("--output", type=Path, required=True); probe.add_argument("--mode", choices=("positive", "no_action"), required=True)
    report = sub.add_parser("audit"); report.add_argument("--output", type=Path, required=True); report.add_argument("--probe-root", type=Path)
    args = p.parse_args()
    result = build113(args.output) if args.command == "build113" else probe113(args.scene, args.output, args.mode) if args.command == "probe113" else audit(args.output, args.probe_root)
    print(json.dumps({k: v for k, v in result.items() if k in ("status", "grasp_lift_diagnostic", "expected_outcome_matched", "model_calls")}))


if __name__ == "__main__":
    main()
