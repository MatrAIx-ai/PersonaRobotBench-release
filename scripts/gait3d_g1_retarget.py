#!/usr/bin/env python3
"""Fit released Gait3D SMPL24 joint directions to G1 without new reconstruction.

Root translation is a fixed display convention. Source camera/translation,
shape, pose, detection confidence and original frame numbers remain archival
observations, never fabricated calibrated body metadata or capture timing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SOURCE_FIELDS = ("joints", "poses", "betas", "camera", "translations", "center_conf", "frame_indices")
SMPL24_NAMES = ("pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2",
                "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot", "neck",
                "left_collar", "right_collar", "head", "left_shoulder", "right_shoulder",
                "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hand", "right_hand")
DEFAULT_ASSETS = ROOT / "data/v2d/ntu_first/S018C003P008R001A061/retarget_run03/retarget_result.json"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_source(source):
    arrays = {key: np.asarray(source[key]) for key in SOURCE_FIELDS}
    count = len(arrays["frame_indices"])
    if count < 2:
        raise ValueError("At least two complete released frames are required")
    shapes = {"joints": (count, 24, 3), "poses": (count, 72), "betas": (count, 10),
              "camera": (count, 3), "translations": (count, 3), "center_conf": (count, 1)}
    for key, shape in shapes.items():
        if arrays[key].shape != shape or arrays[key].dtype.kind != "f" or not np.isfinite(arrays[key]).all():
            raise ValueError(f"Invalid released {key}: require finite floating {shape}")
    indices = arrays["frame_indices"]
    if (indices.shape != (count,) or indices.dtype.kind not in "iu"
            or np.any(indices < 0) or np.any(np.diff(indices.astype(np.int64)) <= 0)):
        raise ValueError("Original frame_indices must be nonnegative, unique and ordered")
    return arrays


def unit(value):
    value = np.asarray(value, dtype=np.float64)
    norm = np.linalg.norm(value, axis=-1, keepdims=True)
    if not np.isfinite(value).all() or np.any(norm < 1e-8):
        raise ValueError("Degenerate or nonfinite anatomical direction")
    return value / norm


def display_coordinates(joints):
    """One fixed proper rotation defined by predicted anatomy, not camera gravity."""
    points = np.asarray(joints, dtype=np.float64)
    if points.ndim != 3 or points.shape[1:] != (24, 3) or not np.isfinite(points).all():
        raise ValueError("Expected finite [frames,24,3] SMPL joints")
    up = unit(np.median(points[:, 12] - points[:, 0], axis=0))
    lateral = np.median(points[:, 1] - points[:, 2], axis=0)
    lateral = unit(lateral - np.dot(lateral, up) * up)
    forward = unit(np.cross(lateral, up))
    rotation = np.stack([forward, lateral, up])
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-10) or not np.isclose(np.linalg.det(rotation), 1):
        raise ValueError("Display rotation must be proper and orthonormal")
    return (points - points[:, :1]) @ rotation.T, rotation


def verified_assets(report_path):
    report = json.loads(Path(report_path).read_text())
    assets = report["assets"]
    mjcf = Path(assets["prepared_mjcf"])
    if sha256(mjcf) != assets["prepared_mjcf_sha256"]:
        raise ValueError("Reused G1 MJCF hash mismatch")
    for entry in assets["meshes"]:
        if sha256(entry["file"]) != entry["sha256"]:
            raise ValueError("Reused G1 mesh hash mismatch")
    return mjcf, assets


def sequence_identity(descriptor, count):
    expected = descriptor.get("expected_frames")
    frames = descriptor.get("frames")
    if (descriptor.get("status") != "DOWNLOADED_VERIFIED" or type(expected) is not int
            or not isinstance(frames, list) or expected != len(frames) or expected != count):
        raise ValueError("Require the complete indexed sequence, not a schema probe or partial download")
    for field in ("sample_id", "user_id"):
        if not isinstance(descriptor.get(field), str) or not descriptor[field].strip():
            raise ValueError(f"Require original sequence {field}")
    return descriptor["sample_id"], descriptor["user_id"]


def fit_directions(joints, frame_indices, mjcf, *, max_nfev=150):
    """Bounded G1 direction fit adapted from the audited NTU solver.

    Every included target has equal solver weight, not invented confidence.
    SMPL rotation parameters are retained but not used as orientation targets.
    """
    import mujoco
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    world, transform = display_coordinates(joints)
    count = len(world)
    model = mujoco.MjModel.from_xml_path(str(mjcf))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    names = [model.joint(i).name for i in range(1, model.njnt)]
    if model.nq != 36 or model.nv != 35 or len(names) != 29:
        raise ValueError("Expected original G1 free-root 29DOF model")
    ids = {model.body(i).name: i for i in range(model.nbody)}
    lower, upper = model.jnt_range[1:, 0], model.jnt_range[1:, 1]
    segments = []
    for side, h in (("left", (16, 18, 20, 1, 4, 7, 10)), ("right", (17, 19, 21, 2, 5, 8, 11))):
        for tag, parent, child, a, b, offset in (
            ("upper_arm", "shoulder_roll_link", "elbow_link", h[0], h[1], None),
            ("forearm", "elbow_link", "wrist_yaw_link", h[1], h[2], None),
            ("thigh", "hip_pitch_link", "knee_link", h[3], h[4], None),
            ("shin", "knee_link", "ankle_pitch_link", h[4], h[5], None),
            ("foot_direction", "ankle_roll_link", "ankle_roll_link", h[5], h[6], [.08, 0, -.03]),
        ):
            segments.append((f"{side}_{tag}", ids[f"{side}_{parent}"], ids[f"{side}_{child}"], a, b,
                             None if offset is None else np.asarray(offset)))
    goals = np.stack([unit(world[:, b] - world[:, a]) for _, _, _, a, b, _ in segments], axis=1)
    hip_lateral = world[:, 1] - world[:, 2]
    hip_lateral[:, 2] = 0
    root_y = unit(hip_lateral)
    root_z = np.tile([0., 0., 1.], (count, 1))
    root_matrices = np.stack([np.cross(root_y, root_z), root_y, root_z], axis=-1)
    root_quats = Rotation.from_matrix(root_matrices).as_quat(scalar_first=True)
    root_positions = np.tile(model.qpos0[:3], (count, 1))
    torso_z = unit(world[:, 12] - world[:, 0])
    torso_y = unit(world[:, 16] - world[:, 17])
    active = np.array([i for i, name in enumerate(names) if "_wrist_" not in name])
    q = np.clip(model.qpos0[7:].copy(), lower + 1e-6, upper - 1e-6)
    q[[i for i, name in enumerate(names) if "_wrist_" in name]] = 0
    joints_out, fk_pos, fk_quat, errors, fits, prior_history = [], [], [], [], [], []

    def robot_directions():
        return unit(np.asarray([data.xpos[child] - data.xpos[parent] if offset is None
                                else data.xmat[child].reshape(3, 3) @ offset
                                for _, parent, child, _, _, offset in segments]))

    for frame in range(count):
        data.qpos[:3], data.qpos[3:7] = root_positions[frame], root_quats[frame]
        previous = q.copy()
        contiguous = frame > 0 and int(frame_indices[frame]) == int(frame_indices[frame - 1]) + 1
        prior = np.full(len(active), .025 if contiguous else 0.)
        if contiguous:
            for side, offset in (("left", 0), ("right", 5)):
                angle = np.rad2deg(np.arccos(np.clip(np.dot(goals[frame, offset], goals[frame, offset + 1]), -1, 1)))
                index = list(active).index(names.index(f"{side}_shoulder_yaw_joint"))
                prior[index] += .3 * max(0., 1. - angle / 20.)
        prior_history.append(prior.copy())

        def residual(candidate_active):
            candidate = np.zeros(29)
            candidate[active] = candidate_active
            data.qpos[7:] = candidate
            mujoco.mj_forward(model, data)
            torso = data.xmat[ids["torso_link"]].reshape(3, 3)
            return np.concatenate([(robot_directions() - goals[frame]).ravel(),
                                   .7 * (torso[:, 2] - torso_z[frame]), .4 * (torso[:, 1] - torso_y[frame]),
                                   prior * (candidate_active - previous[active]), .005 * candidate_active])

        solved = least_squares(residual, q[active], bounds=(lower[active] + 1e-7, upper[active] - 1e-7),
                               max_nfev=max_nfev, ftol=1e-7, xtol=1e-7, gtol=1e-7)
        q = np.zeros(29)
        q[active] = solved.x
        residual(solved.x)
        errors.append(np.rad2deg(np.arccos(np.clip(np.sum(robot_directions() * goals[frame], axis=-1), -1, 1))))
        joints_out.append(q.copy())
        fk_pos.append(data.xpos[1:].copy())
        fk_quat.append(data.xquat[1:].copy())
        fits.append({"source_frame": int(frame_indices[frame]), "converged": bool(solved.success),
                     "nfev": int(solved.nfev), "weighted_cost": float(solved.cost)})
        if frame % 30 == 0:
            print(f"Gait3D G1 fitted {frame + 1}/{count}", flush=True)
    joints_out, errors = np.asarray(joints_out), np.asarray(errors)
    violation = float(np.maximum(np.maximum(lower - joints_out, joints_out - upper), 0).max())
    if violation or not np.isfinite(joints_out).all():
        raise ValueError("Nonfinite or out-of-limit G1 fit")
    arrays = {"source_frame_indices": np.asarray(frame_indices), "root_position_m": root_positions,
              "root_quaternion_wxyz": root_quats, "joint_positions_rad": joints_out, "joint_names": np.asarray(names),
              "link_names": np.asarray([model.body(i).name for i in range(1, model.nbody)]),
              "fk_link_positions_m": np.asarray(fk_pos), "fk_link_quaternions_wxyz": np.asarray(fk_quat),
              "source_to_display_rotation": transform, "target_directions": goals,
              "segment_names": np.asarray([s[0] for s in segments]), "segment_direction_errors_degrees": errors,
              "active_joint_indices": active, "continuity_prior_weights": np.asarray(prior_history)}
    diagnostics = {"converged_frames": sum(f["converged"] for f in fits), "fits": fits,
                   "joint_limit_violation_rad": violation,
                   "unobserved_dofs_held_at_neutral": [n for n in names if "_wrist_" in n],
                   "maximum_adjacent_joint_displacement_rad": float(np.max(np.abs(np.diff(joints_out, axis=0)))),
                   "segment_errors": {s[0]: {"median_degrees": float(np.median(errors[:, i])),
                                               "p95_degrees": float(np.percentile(errors[:, i], 95)),
                                               "maximum_degrees": float(np.max(errors[:, i]))}
                                      for i, s in enumerate(segments)}}
    return arrays, diagnostics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence-index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reuse-assets-from", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--nominal-playback-fps", type=float, default=30.)
    args = parser.parse_args(argv)
    if not np.isfinite(args.nominal_playback_fps) or not 1 <= args.nominal_playback_fps <= 120:
        parser.error("Nominal display frequency must be between 1 and 120 Hz")
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("Use an empty output directory; prior attempts are retained")
    from persona_robot_bench.datasets.gait3d import Gait3DDataset
    started = time.monotonic()
    index_path = args.sequence_index.resolve()
    descriptor = json.loads(index_path.read_text())
    sample_id, user_id = sequence_identity(descriptor, len(descriptor.get("frames", [])))
    source = Gait3DDataset.read_smpl_sequence(index_path)
    values = validate_source(source)
    count = len(values["frame_indices"])
    sequence_identity(descriptor, count)
    mjcf, assets = verified_assets(args.reuse_assets_from)
    output.mkdir(parents=True, exist_ok=True)
    (output / "source_sequence_index.json").write_bytes(index_path.read_bytes())
    (output / "retarget_script.py").write_bytes(Path(__file__).read_bytes())
    parser_path = Path(sys.modules[Gait3DDataset.__module__].__file__)
    (output / "gait3d_parser.py").write_bytes(parser_path.read_bytes())
    archive = output / "source_motion.npz"
    np.savez_compressed(archive, **values, joint_names=np.asarray(SMPL24_NAMES))
    arrays, diagnostics = fit_directions(values["joints"], values["frame_indices"], mjcf)
    motion = output / "g1_motion.npz"
    np.savez_compressed(motion, **arrays)
    report = {"status": "PASS_KINEMATIC_RETARGET" if diagnostics["converged_frames"] == count else "PARTIAL_IK_NONCONVERGENCE",
              "source_dataset": "gait3d", "sample_id": sample_id, "user_id": user_id, "action": "walking",
              "explicit_persona": {}, "sex": None, "source_frames": count,
              "source_kind": "released_ROMP_SMPL_predictions", "source_timestamps_available": False,
              "nominal_playback_fps": args.nominal_playback_fps, "timing_is_capture_timing": False,
              "source_frame_indices": values["frame_indices"].tolist(),
              "source_frame_gaps": [{"previous": int(a), "next": int(b)} for a, b in zip(values["frame_indices"][:-1], values["frame_indices"][1:]) if b != a + 1],
              "source_sequence_index": str(index_path), "source_sequence_index_sha256": sha256(index_path),
              "source_motion_file": str(archive), "source_motion_sha256": sha256(archive),
              "motion_file": str(motion), "motion_sha256": sha256(motion), "assets": assets,
              "robot": "V2D G1 29DOF rev1.0 with fixed rubber hands",
              "source_to_display_rotation": arrays["source_to_display_rotation"].tolist(),
              "display_alignment_rule": "One sequence-wide proper rotation: median predicted pelvis-to-neck direction as display up; orthogonalized median right-to-left hip direction as display left. Not calibrated gravity.",
              "root_position_rule": "Fixed original G1 neutral root position; source camera, rough translation and pelvis translation are not applied.",
              "root_orientation_rule": "Per-frame predicted hip direction projected onto the declared display horizontal plane; torso tilt solved separately.",
              "target_weights": "Equal numerical objective weights, not per-joint confidence. center_conf is retained only as detector evidence.",
              "source_shape_policy": "All per-frame released betas are preserved unchanged; no sex, measured morphology or explicit persona is inferred.",
              "run_policy": {"max_nfev": 150, "solver_tolerances": 1e-7, "torso_up_weight": .7,
                             "torso_lateral_weight": .4, "rest_prior_weight": .005, "continuity_prior_weight": .025,
                             "straight_arm_shoulder_yaw_prior": "add 0.3 * max(0,1-angle_degrees/20)",
                             "gap_policy": "No interpolation. Temporal prior is disabled at the first frame and across missing source frames."},
              "physics_feasibility_evaluated": False, "task_success_evaluated": False,
              "primary_metric": {"status": "NOT_EVALUATED", "value": None},
              "provenance": {"retarget_script_sha256": sha256(output / "retarget_script.py"),
                             "parser_sha256": sha256(output / "gait3d_parser.py"),
                             "asset_report_sha256": sha256(args.reuse_assets_from)},
              "limitations": ["Released SMPL24 is model-derived, not motion capture or independently calibrated 3D.",
                              "Direction-only fitting changes body proportions to G1. Released pose parameters and betas remain archival; full mesh geometry is not reconstructed.",
                              "Root position and display alignment do not recover a physical floor, world path, camera calibration or human height.",
                              "Source cam/trans and center_conf do not become measured world motion or joint-tracking confidence.",
                              "Wrists are neutral; fingers and neck are not retargeted. Explicit IK priors resolve unobserved axial twist.",
                              "Available frames are played in source order at a declared nominal rate; gaps remain recorded and no capture speed is claimed.",
                              "Kinematic replay only; no physical balance, contact, locomotion policy or personalized task success."],
              "elapsed_seconds": time.monotonic() - started, **diagnostics}
    (output / "retarget_result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("status", "sample_id", "source_frames", "converged_frames", "joint_limit_violation_rad")}, indent=2))


if __name__ == "__main__":
    main()
