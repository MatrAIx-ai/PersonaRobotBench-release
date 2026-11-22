"""Read-only velocity diagnostics; never replace the frozen native slip score."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def artifact(path):
    path = Path(path).resolve()
    data = path.read_bytes()
    return {"path": str(path), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def norm_summary(values):
    values = np.linalg.norm(np.asarray(values), axis=1)
    return {"samples": len(values), "mean": float(values.mean()), "max": float(values.max())}


def slip(row, patch):
    if not patch["count"]:
        return 0.0
    obj, hand = [row["bodies"][p] for p in patch["body_pair"]]
    point = np.asarray(patch["points"])
    normal = np.asarray(patch["normals"])
    ov, hv = np.asarray(obj["velocity"]), np.asarray(hand["velocity"])
    relative = (ov[:3] + np.cross(ov[3:], point - obj["center_of_mass_world_m"])
                - hv[:3] - np.cross(hv[3:], point - hand["center_of_mass_world_m"]))
    tangent = relative - (relative * normal).sum(axis=1)[:, None] * normal
    return float(np.linalg.norm(tangent, axis=1).max())


def audit(episode, out):
    if out.exists():
        raise ValueError("Fresh diagnostic output required")
    verification_path = episode / "verification.json"
    verification = json.loads(verification_path.read_text())
    trace = episode / verification["trace_file"]
    original = [artifact(verification_path), artifact(trace)]
    if verification["number"] != 413 or original[1]["sha256"] != verification["trace_sha256"]:
        raise ValueError("Exact original source413 trace binding required")
    with gzip.open(trace, "rt") as stream:
        rows = [json.loads(line) for line in stream]
    if len(rows) != verification["trace_frames"] or not all(r["contact_measurements_valid"] for r in rows):
        raise ValueError("Complete valid raw contact trace required; no row dropping")
    callback_steps = np.diff([r["observed_physics_step_callbacks"] for r in rows])
    dt = np.diff([r["t"] for r in rows])
    if not np.all(callback_steps == 4) or not np.allclose(dt, 4 / 240, rtol=0, atol=1e-7):
        raise ValueError("Original four-callback sample cadence changed")
    errors = {key: max(abs(slip(r, r[key]) - r[key]["slip_speed_m_s"]) for r in rows)
              for key in ("selected_contact_patch", "thumb_contact_patch")}
    if max(errors.values()) > 1e-12:
        raise ValueError("Saved native slip is not reproducible")
    tail = rows[-verification["final_tail_rows"]:]
    if tail[0]["t"] != verification["physical_quality"]["window"]["first_t_s"]:
        raise ValueError("Original fixed tail differs")
    body = tail[0]["cross_part_binding"]["opposing_body"]
    fd_linear, fd_angular = [], []
    for before, after in zip(tail, tail[1:]):
        a, b = before["bodies"][body], after["bodies"][body]
        delta = after["t"] - before["t"]
        fd_linear.append((np.asarray(b["center_of_mass_world_m"]) - a["center_of_mass_world_m"]) / delta)
        qa = Rotation.from_quat(a["quaternion_wxyz"], scalar_first=True)
        qb = Rotation.from_quat(b["quaternion_wxyz"], scalar_first=True)
        fd_angular.append((qb * qa.inv()).as_rotvec() / delta)
    velocity = np.asarray([r["bodies"][body]["velocity"] for r in tail[1:]])
    thumb_ids = [i for i, n in enumerate(tail[0]["joint_names"]) if n.startswith("right_thumb_")]
    q = np.asarray([r["joint_positions"] for r in tail])[:, thumb_ids]
    report = {
        "schema": "arctic413.saved_velocity_semantics_diagnostic/1",
        "status": "ORIGINAL_FAIL_RETAINED_NO_RESCORING",
        "source": 413, "raw_rows": len(rows), "fixed_tail_rows": len(tail),
        "task_outcome_original": verification["strict_task_outcome"],
        "physical_outcome_original": verification["physical_quality"]["status"],
        "original_physical_metrics": verification["physical_quality"]["metrics"],
        "original_physical_checks": verification["physical_quality"]["checks"],
        "native_slip_recomputation_max_abs_error_m_s": errors,
        "callback_stride": 4, "sample_dt_range_s": [float(dt.min()), float(dt.max())],
        "maximum_time_minus_callbacks_over_240_s": max(abs(r["t"] - r["observed_physics_step_callbacks"] / 240) for r in rows),
        "fixed_tail_opposing_body": body,
        "COM_speed_pose_FD_diagnostic_m_s": norm_summary(fd_linear),
        "COM_speed_native_m_s": norm_summary(velocity[:, :3]),
        "angular_speed_pose_FD_diagnostic_rad_s": norm_summary(fd_angular),
        "angular_speed_native_rad_s": norm_summary(velocity[:, 3:]),
        "thumb_joint_position_max_peak_to_peak_rad": float(np.ptp(q, axis=0).max()),
        "interpretation": [
            "Frozen slip is exactly reproduced from native world-COM velocity and contact geometry.",
            "Finite differences are diagnostics only; no task/quality score is replaced or reclassified.",
            "This saved 60Hz trace alone cannot distinguish a 240Hz cycle from position/velocity solver stage semantics.",
            "Same-source runtime readback or independently retained evidence is required for stronger causal claims."
        ],
        "source_inputs": original, "analyzer": artifact(__file__),
        "new_simulations": 0, "new_model_calls": 0, "source_arrays_changed": False,
        "thresholds_changed": False,
    }
    if original != [artifact(verification_path), artifact(trace)]:
        raise ValueError("Original inputs changed during read-only diagnostic")
    out.mkdir(parents=True)
    (out / "analysis.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(artifact(out / "analysis.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    audit(args.episode.resolve(), args.out.resolve())
