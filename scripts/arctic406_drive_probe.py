"""Isolated read-only drive instrumentation of the unchanged source406 control07.

No new command, scene, contact selection, reset, criterion or solver change.
Native observations and original score remain in a new diagnostic episode.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import importlib
import json
from pathlib import Path
import sys
import types

VERSION = "arctic406.read_only_drive_probe/1"
INSERT_AT = "            trace.append(frame)\n"
INSERT = "            frame[\"diagnostic_drive_readback\"] = drive_snapshot(robot)\n"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def capture(path, expected):
    data = Path(path).read_bytes()
    if sha(data) != expected:
        raise ValueError("Pinned input changed: " + str(path))
    return data


def instrument(source):
    text = source.decode("utf-8")
    if text.count(INSERT_AT) != 1 or "diagnostic_drive_readback" in text:
        raise ValueError("Exact original record boundary required")
    changed = text.replace(INSERT_AT, INSERT + INSERT_AT)
    tree = ast.parse(changed)
    original = ast.parse(text)
    matches = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "record_contact":
            matches = [x for x in node.body if isinstance(x, ast.Assign) and
                       ast.unparse(x.targets[0]) == "frame['diagnostic_drive_readback']"]
            if len(matches) != 1:
                raise ValueError("Unexpected observer insertion")
            node.body.remove(matches[0])
    if len(matches) != 1 or ast.dump(tree) != ast.dump(original):
        raise ValueError("Instrumentation changed original executable AST")
    return changed.encode("utf-8")


def drive_snapshot(robot):
    # Read tensor values directly; never fall back to the USD getter's unit
    # conversion. Applied actuation forces are external set-effort commands,
    # not assumed to equal the implicit PD drive's generated effort.
    if not robot.is_physics_tensor_entity_valid():
        raise RuntimeError("Live physics tensor readback is unavailable")
    view = robot._physics_articulation_view
    fields = {
        "stiffness": view.get_dof_stiffnesses(),
        "damping": view.get_dof_dampings(),
        "max_effort": view.get_dof_max_forces(),
        "velocity_rad_s": view.get_dof_velocities(),
        "velocity_target_rad_s": view.get_dof_velocity_targets(),
        "external_actuation_force": view.get_dof_actuation_forces(),
        "projected_joint_force": view.get_dof_projected_joint_forces(),
    }
    data = {k: value.numpy()[0].tolist() for k, value in fields.items()}
    data["source"] = "live PhysX articulation tensor view; no setter called"
    # Finite serialization rejects broken native measurements as ERROR.
    json.dumps(data, allow_nan=False)
    return data


def run(plan_path, expected, preflight=False):
    plan_bytes = capture(plan_path, expected)
    p = json.loads(plan_bytes)
    if p["schema"] != VERSION or p["source"] != 406 or p["model_calls"] != 0:
        raise ValueError("Only the frozen source406 diagnostic is admitted")
    for row in p["inputs"]:
        capture(row["path"], row["sha256"])
    root = Path(p["producer_root"])
    sys.path[:] = [str(root / "scripts"), str(root), *[
        x for x in sys.path if x and not Path(x).resolve().is_relative_to(Path(p["mutable_root"]))]]
    launcher_path = root / "scripts/arctic_frozen_control_launcher.py"
    launcher = types.ModuleType("probe_verified_launcher")
    launcher.__file__ = str(launcher_path)
    data = capture(launcher_path, p["launcher_sha256"])
    exec(compile(data, str(launcher_path), "exec", dont_inherit=True), launcher.__dict__)
    manifest = launcher.read_manifest(p["producer_manifest"], p["producer_manifest_sha256"])
    receipt = Path(p["preflight_origin_receipt"] if preflight else p["origin_receipt"])
    recorder = launcher.OriginRecorder(manifest, receipt)
    launcher.reject_preloaded(recorder)
    sys.meta_path.insert(0, launcher.OriginFinder(recorder))
    worker = importlib.import_module("arctic_g1_grasp_run")
    job, candidate = worker.load_job(p["job"])
    if candidate["number"] != 406 or job["mode"] != "positive":
        raise ValueError("Exact previous positive job required")
    launcher.verify_receipt(manifest, receipt, job)
    source = capture(worker.__file__, p["worker_sha256"])
    observed = instrument(source)
    if sha(observed) != p["instrumented_worker_sha256"]:
        raise ValueError("Observer transform changed")
    if preflight:
        print(json.dumps({"status": "CPU_READ_ONLY_INSTRUMENTATION_VERIFIED", "new_simulations": 0}))
        return
    out = Path(p["episode"])
    if out.exists():
        raise FileExistsError(out)
    module = types.ModuleType("source406_observed_worker")
    module.__file__ = worker.__file__
    module.__dict__["drive_snapshot"] = drive_snapshot
    exec(compile(observed, worker.__file__, "exec", dont_inherit=True), module.__dict__)
    proof = dict(schema=VERSION, original_worker_sha256=sha(source),
        observed_worker_sha256=sha(observed), original_ast_equal_after_removing_observer=True,
        original_job=p["job"], plan_sha256=expected, model_calls=0,
        qualification=False, observation_only=True)
    Path(p["instrumentation_receipt"]).write_text(json.dumps(proof, indent=2) + "\n")
    # The original worker owns cleanup, trace streaming, native scoring and
    # SDK exit. No global module methods are replaced.
    module.run(p["job"], out, wall_s=120.)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    run(args.plan, args.plan_sha256, args.preflight_only)
