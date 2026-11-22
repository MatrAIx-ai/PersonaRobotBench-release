"""CPU-only wrapper/direct-tensor and 240Hz pose/twist diagnostic comparison.

Finite differences, lag comparisons and contact-point velocities are diagnostic
signals. They never replace a task/quality criterion or reclassify an old trial.
"""
from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from arctic_trace_io import iter_trace
import prepare_arctic_g1_candidate as base

VERSION = "arctic.g1_high_rate_slip_analysis/1"


def state(row):
    position = np.asarray(row["position_m"], dtype=float)
    rotation = Rotation.from_quat(row["quaternion_wxyz"], scalar_first=True).as_matrix()
    local = np.asarray(row.get("local_COM_position_m", row.get("center_of_mass_local_m")), dtype=float)
    velocity = np.asarray(row.get("COM_velocity_world_v_omega", row.get("velocity")), dtype=float)
    if position.shape != (3,) or local.shape != (3,) or velocity.shape != (6,):
        raise ValueError("Diagnostic body state shape mismatch")
    if not np.isfinite(np.r_[position, local, velocity]).all(): raise ValueError("Nonfinite diagnostic body state")
    return position, rotation, position + rotation @ local, velocity


def pose_rates(previous, following, dt):
    if not np.isfinite(dt) or dt <= 0: raise ValueError("Positive finite measured time interval required")
    p0, r0, c0, _ = state(previous); p1, r1, c1, _ = state(following)
    return (p1 - p0) / dt, (c1 - c0) / dt, Rotation.from_matrix(r1 @ r0.T).as_rotvec() / dt


def point_slip(points, normals, object_com, object_twist, hand_com, hand_twist):
    points, normals = np.asarray(points, dtype=float), np.asarray(normals, dtype=float)
    if points.size == 0: return 0.
    if points.ndim != 2 or points.shape[1] != 3 or points.shape != normals.shape:
        raise ValueError("Contact point/normal shape mismatch")
    relative = (object_twist[:3] + np.cross(object_twist[3:], points - object_com)
                - hand_twist[:3] - np.cross(hand_twist[3:], points - hand_com))
    tangent = relative - np.sum(relative * normals, axis=1)[:, None] * normals
    return float(np.linalg.norm(tangent, axis=1).max())


class Statistics:
    def __init__(self): self.values = {}
    def add(self, name, value):
        value = float(np.linalg.norm(value))
        if not np.isfinite(value): raise ValueError("Nonfinite consistency metric")
        row = self.values.setdefault(name, {"n": 0, "sum": 0., "sum_squared": 0., "min": value, "max": value})
        row["n"] += 1; row["sum"] += value; row["sum_squared"] += value * value
        row["min"] = min(row["min"], value); row["max"] = max(row["max"], value)
    def report(self):
        return {name: {"samples": row["n"], "mean_norm": row["sum"] / row["n"],
                       "rms_norm": (row["sum_squared"] / row["n"]) ** .5,
                       "min_norm": row["min"], "max_norm": row["max"]} for name, row in self.values.items()}


def compare_triplet(previous, current, following, statistics):
    """No smoothing: one symmetric derivative and native twists at−1/0/+1 step."""
    frames = [previous, current, following]; dt = following["t"] - previous["t"]
    if any(frame["phase"] != current["phase"] or frame.get("motor_step_index") != current.get("motor_step_index") for frame in frames):
        return
    rates = {}; direct = current["direct_rigid_tensors"]
    if set(direct) != set(current["bodies"]) or set(direct) != set(current["forced_tensor_wrapper"]):
        raise ValueError("Wrapper/direct body inventories differ")
    for body in direct:
        p, rotation, com, twist = state(direct[body])
        origin_rate, com_rate, angular_rate = pose_rates(previous["direct_rigid_tensors"][body], following["direct_rigid_tensors"][body], dt)
        rates[body] = (com, np.r_[com_rate, angular_rate])
        prefix = body + "/"
        statistics.add(prefix + "FD_COM_speed_m_s", com_rate)
        statistics.add(prefix + "native_COM_speed_m_s", twist[:3])
        statistics.add(prefix + "FD_angular_speed_rad_s", angular_rate)
        statistics.add(prefix + "native_angular_speed_rad_s", twist[3:])
        for lag, frame in zip((-1, 0, 1), frames):
            lag_twist = state(frame["direct_rigid_tensors"][body])[3]
            statistics.add(prefix + f"lag{lag:+d}_native_COM_minus_FD_m_s", lag_twist[:3] - com_rate)
            statistics.add(prefix + f"lag{lag:+d}_native_angular_minus_FD_rad_s", lag_twist[3:] - angular_rate)
        statistics.add(prefix + "native_origin_minus_origin_FD_m_s", twist[:3] + np.cross(twist[3:], p - com) - origin_rate)
        for provider in ("bodies", "forced_tensor_wrapper"):
            wp, wr, wc, wv = state(current[provider][body])
            statistics.add(prefix + provider + "_minus_direct_position_m", wp - p)
            statistics.add(prefix + provider + "_minus_direct_COM_m", wc - com)
            statistics.add(prefix + provider + "_minus_direct_orientation_rad", Rotation.from_matrix(wr @ rotation.T).as_rotvec())
            statistics.add(prefix + provider + "_minus_direct_linear_m_s", wv[:3] - twist[:3])
            statistics.add(prefix + provider + "_minus_direct_angular_rad_s", wv[3:] - twist[3:])
    art = current["native_articulation"]
    qd_fd = (np.asarray(following["native_articulation"]["q_rad"]) - np.asarray(previous["native_articulation"]["q_rad"])) / dt
    for lag, frame in zip((-1, 0, 1), frames):
        qd = np.asarray(frame["native_articulation"]["qdot_rad_s"])
        statistics.add(f"all_DOF_lag{lag:+d}_qdot_minus_q_FD_L2_rad_s", qd - qd_fd)
        statistics.add(f"all_DOF_lag{lag:+d}_qdot_minus_q_FD_max_abs_rad_s", np.max(np.abs(qd - qd_fd)))
    statistics.add("wrapper_minus_direct_q_L2_rad", np.asarray(current["joint_positions"]) - art["q_rad"])
    statistics.add("wrapper_minus_direct_qdot_L2_rad_s", np.asarray(current["joint_velocities_rad_s"]) - art["qdot_rad_s"])
    for body, row in art["links"].items():
        if body not in direct: continue
        p, _, com, twist = state(direct[body]); native_link = np.asarray(row["native_COM_twist_world"])
        statistics.add(body + "/articulation_minus_rigid_COM_twist_L2", native_link - twist)
        if "native_J_qdot_world" in row:
            predicted = np.asarray(row["native_J_qdot_world"])
            statistics.add(body + "/Jqdot_linear_minus_COM_linear_m_s", predicted[:3] - twist[:3])
            statistics.add(body + "/Jqdot_linear_minus_origin_linear_m_s", predicted[:3] - twist[:3] - np.cross(twist[3:], p - com))
            statistics.add(body + "/Jqdot_angular_minus_native_angular_rad_s", predicted[3:] - twist[3:])
    for patch_name in ("selected_contact_patch", "thumb_contact_patch"):
        patch = current[patch_name]; object_body, hand_body = patch["body_pair"]
        object_com, diagnostic_object_twist = rates[object_body]; hand_com, diagnostic_hand_twist = rates[hand_body]
        native_slip = point_slip(patch["points"], patch["normals"], object_com, state(direct[object_body])[3], hand_com, state(direct[hand_body])[3])
        fd_slip = point_slip(patch["points"], patch["normals"], object_com, diagnostic_object_twist, hand_com, diagnostic_hand_twist)
        statistics.add(patch_name + "/stored_slip_m_s", patch["slip_speed_m_s"])
        statistics.add(patch_name + "/direct_native_slip_m_s", native_slip)
        statistics.add(patch_name + "/direct_native_minus_stored_slip_m_s", native_slip - patch["slip_speed_m_s"])
        statistics.add(patch_name + "/diagnostic_FD_slip_m_s", fd_slip)


def analyze(episode, output):
    episode = Path(episode).resolve(strict=True); output = Path(output).absolute()
    if output.exists(): raise FileExistsError("Use a fresh diagnostic analysis output")
    report = json.loads((episode / "probe_report.json").read_text())
    if report.get("schema_version") != "arctic.g1_high_rate_slip_execution/1" or report.get("status") != "DIAGNOSTIC_COMPLETED":
        raise ValueError("Require a completed diagnostic episode, never a model/task result")
    if report.get("trace_file") != "trace.jsonl.gz": raise ValueError("Unexpected diagnostic trace filename")
    trace = episode / "trace.jsonl.gz"; before = base.artifact(trace)
    if before["sha256"] != report.get("trace_sha256"): raise ValueError("High-rate trace hash changed")
    groups = {}; window = deque(maxlen=3); count = 0; last_t = 0.
    for frame in iter_trace(trace):
        count += 1
        if (frame["observed_physics_step_callbacks"] != count or
                abs(frame["t"] - last_t - 1 / 240) > 1e-7 or
                frame["readback_transaction"]["no_intervening_physics_step"] is not True or
                frame["readback_transaction"]["physics_callbacks_before"] != count or
                frame["readback_transaction"]["physics_callbacks_after"] != count):
            raise ValueError("Missing callback, timing gap or non-atomic readback transaction")
        last_t = frame["t"]; window.append(frame)
        if len(window) == 3:
            current = window[1]; key = current["phase"]
            if current.get("motor_step_index") is not None: key += ":step" + str(current["motor_step_index"])
            compare_triplet(*window, groups.setdefault(key, Statistics()))
    if count != report["trace_frames"] or count != report["physical_step_callback_count"] or base.artifact(trace) != before:
        raise ValueError("Diagnostic trace/report count mismatch or concurrent mutation")
    result = {"schema_version": VERSION, "number": report["number"], "status": "CPU_DIAGNOSTIC_ANALYSIS_COMPLETED",
        "trace": before, "probe_report": base.artifact(episode / "probe_report.json"), "analyzer": base.artifact(__file__),
        "samples": count, "sampling_rate_hz": 240, "lag_offsets_physics_callbacks": [-1, 0, 1],
        "method": "Symmetric adjacent-pose COM/quaternion derivative; native twists compared at preceding/current/following callback. No acceptance criterion changes or smoothing.",
        "Jqdot_linear_reference": "Both COM and actor-origin comparisons retained; no undocumented linear-anchor convention is assumed.",
        "groups": {key: statistics.report() for key, statistics in groups.items()},
        "task_outcome": "NOT_EVALUATED", "physical_quality": "NOT_EVALUATED", "runtime_health": "NOT_EVALUATED",
        "source_persona_outcome": "NOT_EVALUATED", "model_calls": 0, "simulator_steps": 0}
    output.parent.mkdir(parents=True, exist_ok=True); base.save(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--episode", required=True); parser.add_argument("--out", required=True)
    args = parser.parse_args(); result = analyze(args.episode, args.out)
    print(json.dumps({"status": result["status"], "samples": result["samples"], "task_outcome": "NOT_EVALUATED"}))


if __name__ == "__main__": main()
