"""Offline actual-contact diagnostics; produces no policy/task calibration permit.

Compare mirrored support point forces and whole-box momentum conservation for
both possible native force signs. Friction requires observable relative sliding
against the fixed table. Zero/slip-free contact cannot calibrate its sign.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import arctic_g1_box_use_run as worker
from arctic_trace_io import iter_trace


def pair_points(raw, row, column):
    counts, starts = raw["pair_counts"], raw["pair_start_indices"]
    n, start = int(counts[row][column]), int(starts[row][column])
    lookup = {index: i for i, index in enumerate(raw["occupied_indices"])}
    for index in range(start, start + n):
        i = lookup[index]; force = np.asarray(raw["force_N"][i], dtype=float)
        if raw["component"] == "normal": force = force[0] * np.asarray(raw["normals_world"][i])
        yield np.asarray(raw["points_world_m"][i], dtype=float), force


def summed_force(raw, row=None, column=None):
    result = np.zeros(3)
    rows = range(len(raw["pair_counts"])) if row is None else [row]
    for i in rows:
        columns = range(len(raw["pair_counts"][i])) if column is None else [column]
        for j in columns:
            for _, force in pair_points(raw, i, j): result += force
    return result


def frame_quantities(frame, spec):
    momentum = np.zeros(3); mass = 0.
    for path in spec["object_bodies"]:
        body = frame["object_bodies"][path]; m = body["mass_kg"]
        momentum += m * np.asarray(body["linear_velocity_m_s"]); mass += m
    normal, friction = frame["raw_normal"], frame["raw_friction"]
    nforce, fforce = summed_force(normal), summed_force(friction)
    mirrored_residual = np.zeros(3)
    table_column = len(spec["robot_bodies"])
    friction_power = 0.; observable_power = 0.; max_speed = 0.; friction_force_norm = 0.
    robot_patch_count = 0
    for component, raw in (("normal", normal), ("friction", friction)):
        robot_patch_count += sum(sum(row[:table_column]) for row in raw["pair_counts"])
        for row in range(2):
            mirrored_residual += summed_force(raw, row, table_column)
            mirrored_residual += summed_force(frame["raw_support_mirror_" + component], 0, row)
    for i, path in enumerate(spec["object_bodies"]):
        body = frame["object_bodies"][path]
        for point, force in pair_points(friction, i, table_column):
            velocity = np.asarray(body["linear_velocity_m_s"]) + np.cross(
                body["angular_velocity_rad_s"], point - np.asarray(body["center_of_mass_world_m"]))
            speed = float(np.linalg.norm(velocity)); magnitude = float(np.linalg.norm(force))
            friction_power += float(force @ velocity)
            observable_power += magnitude * speed
            max_speed = max(max_speed, speed); friction_force_norm += magnitude
    return {"t": frame["t"], "callback": frame["callback_index"], "momentum": momentum, "mass": mass,
        "normal": nforce, "friction": fforce, "mirrored_residual": mirrored_residual,
        "friction_power": friction_power, "observable_power": observable_power,
        "friction_force_norm": friction_force_norm, "max_support_point_speed": max_speed,
        "robot_patch_count": robot_patch_count}


def analyze_frames(frames, spec):
    previous = first = last = None; n_impulse = np.zeros(3); f_impulse = np.zeros(3)
    friction_work = observable_work = friction_scalar_impulse = 0.
    mirrored_max = max_support_speed = 0.; count = robot_patches = 0
    hypotheses_by_sign = {(n, f): {"per_step_residual_l1_Ns": 0., "per_step_residual_squared_Ns2": 0.,
        "per_step_residual_max_Ns": 0.} for n in (-1, 1) for f in (-1, 1)}
    normal_scalar_impulse = friction_vector_scalar_impulse = 0.
    for frame in frames:
        row = frame_quantities(frame, spec)
        if first is None: first = row
        if previous is not None:
            dt = row["t"] - previous["t"]
            if row["callback"] != previous["callback"] + 1 or abs(dt - spec["physics_dt_s"]) > 1e-7:
                raise ValueError("Raw force-sign diagnostic requires every actual callback")
            if abs(row["mass"] - first["mass"]) > 1e-8: raise ValueError("Actual object mass changed")
            # SDK contact force is the completed step's impulse divided by dt.
            # Momentum endpoints are after those same completed physical steps.
            n_impulse += row["normal"] * dt; f_impulse += row["friction"] * dt
            expected = row["momentum"] - previous["momentum"] - np.array([0., 0., -9.81]) * row["mass"] * dt
            for (n, f), item in hypotheses_by_sign.items():
                residual = float(np.linalg.norm(expected - dt * (n * row["normal"] + f * row["friction"])))
                item["per_step_residual_l1_Ns"] += residual
                item["per_step_residual_squared_Ns2"] += residual * residual
                item["per_step_residual_max_Ns"] = max(item["per_step_residual_max_Ns"], residual)
            normal_scalar_impulse += float(np.linalg.norm(row["normal"])) * dt
            friction_vector_scalar_impulse += float(np.linalg.norm(row["friction"])) * dt
            friction_work += row["friction_power"] * dt
            observable_work += row["observable_power"] * dt
            friction_scalar_impulse += row["friction_force_norm"] * dt
        mirrored_max = max(mirrored_max, float(np.linalg.norm(row["mirrored_residual"])))
        max_support_speed = max(max_support_speed, row["max_support_point_speed"])
        robot_patches += row["robot_patch_count"]; count += 1; previous = last = row
    if count < 2: raise ValueError("At least two actual frames are required")
    duration = last["t"] - first["t"]
    dp = last["momentum"] - first["momentum"]
    gravity = np.array([0., 0., -9.81]) * first["mass"] * duration
    explained = dp - gravity; scale = max(float(np.linalg.norm(explained)), 1e-9)
    hypotheses = []
    for normal_sign in (-1, 1):
        for friction_sign in (-1, 1):
            predicted = normal_sign * n_impulse + friction_sign * f_impulse
            residual = float(np.linalg.norm(explained - predicted))
            hypotheses.append({"native_normal_force_sign": normal_sign, "native_friction_force_sign": friction_sign,
                "external_contact_impulse_Ns": predicted.tolist(), "momentum_balance_residual_Ns": residual,
                "relative_residual": residual / scale, **hypotheses_by_sign[(normal_sign, friction_sign)]})
    hypotheses.sort(key=lambda row: row["relative_residual"])
    observed_friction = observable_work >= 1e-4 and max_support_speed >= .01 and friction_scalar_impulse >= .001
    return {"status": "DIAGNOSTIC_ONLY_REQUIRES_PHYSICAL_REVIEW", "frames": count, "duration_s": duration,
        "mass_kg": first["mass"], "momentum_change_Ns": dp.tolist(), "gravity_impulse_Ns": gravity.tolist(),
        "raw_normal_impulse_hypothesis_Ns": n_impulse.tolist(), "raw_friction_impulse_hypothesis_Ns": f_impulse.tolist(),
        "integrated_normal_force_norm_Ns": normal_scalar_impulse,
        "integrated_friction_force_norm_Ns": friction_vector_scalar_impulse,
        "force_sign_hypotheses": hypotheses,
        "maximum_mirrored_support_action_reaction_residual_N": mirrored_max,
        "friction": {"native_support_contact_work_hypothesis_J": friction_work,
            "support_force_times_relative_speed_integral_J": observable_work,
            "maximum_support_point_relative_speed_m_s": max_support_speed,
            "support_friction_scalar_impulse_Ns": friction_scalar_impulse,
            "observable_sliding": observed_friction,
            "candidate_sign_for_dissipation": (-1 if friction_work > 0 else 1) if observed_friction and abs(friction_work) >= 1e-4 else None},
        "robot_contact_points_across_frames": robot_patches,
        "calibration_permit_created": False, "task_outcome": "NOT_EVALUATED", "source_persona_outcome": "NOT_VALIDATED"}


def analyze(job_directory, episode_directory):
    job, _, _ = worker.load_job(job_directory, verify_live_sources=False); episode = Path(episode_directory).resolve(strict=True)
    report = worker.read(episode / "verification.json"); trace = episode / report["trace_file"]
    if report.get("status") != "PHYSICAL_CONTROL_COMPLETED" or report.get("model_calls") != 0 or report.get("trace_sha256") != worker.base.digest(trace):
        raise ValueError("Need a completed actual zero-model episode with unchanged raw trace")
    if report.get("job") != worker.base.artifact(Path(job_directory) / "job.json"):
        raise ValueError("Episode belongs to another frozen job")
    value = analyze_frames(iter_trace(trace), job["sensors"])
    value["episode_verification"] = worker.base.artifact(episode / "verification.json")
    value["raw_trace"] = worker.base.artifact(trace)
    value["source_validation"] = {"mode": "HISTORICAL_ORIGINAL_SAVED_SOURCES_READ_ONLY",
        "current_execution_sources_permitted": False,
        "current_review_producer": worker.base.artifact(__file__),
        "current_review_loader": worker.base.artifact(worker.__file__),
        "original_worker_source_snapshots": job["worker_source_snapshots"]}
    return value


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--job", type=Path, required=True)
    p.add_argument("--episode", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv); value = analyze(a.job, a.episode)
    if a.out.exists(): raise FileExistsError("Use a fresh diagnostic output")
    worker.base.save(a.out, value); print(json.dumps({"status": value["status"], "best_force_sign_hypothesis": value["force_sign_hypotheses"][0], "friction": value["friction"]}))


if __name__ == "__main__": main()
