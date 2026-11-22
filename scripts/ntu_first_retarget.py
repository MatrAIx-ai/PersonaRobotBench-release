#!/usr/bin/env python3
"""Retarget one released NTU Kinect skeleton to the external V2D G1 model.

This is a bounded, position-derived kinematic fit, not an estimate of missing
fingers, object state, ground contact, or capture timing. Original observations
and tracking confidence are exported alongside all derived quantities.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from persona_robot_bench.datasets.ntu120 import NTU120Dataset

JOINT_NAMES = ["SpineBase", "SpineMid", "Neck", "Head", "ShoulderLeft", "ElbowLeft",
               "WristLeft", "HandLeft", "ShoulderRight", "ElbowRight", "WristRight",
               "HandRight", "HipLeft", "KneeLeft", "AnkleLeft", "FootLeft", "HipRight",
               "KneeRight", "AnkleRight", "FootRight", "SpineShoulder", "HandTipLeft",
               "ThumbLeft", "HandTipRight", "ThumbRight"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare_assets(v2d, output, download):
    relative = Path("robotic_grounding/source/robotic_grounding/robotic_grounding/assets")
    original = v2d / relative / "xmls/g1/g1_29dof_rev_1_0.xml"
    tree = ET.parse(original)
    root = tree.getroot()
    mesh_dir = output / "meshes"
    mesh_dir.mkdir(parents=True)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=v2d, text=True).strip()
    assets = []
    for mesh in root.findall("asset/mesh"):
        name = mesh.attrib["file"]
        source = v2d / relative / "meshes/g1" / name
        target = mesh_dir / name
        raw = source.read_bytes()
        expected = None
        if raw.startswith(b"version https://git-lfs"):
            fields = dict(line.split(" ", 1) for line in raw.decode().splitlines())
            expected = fields["oid"].split(":", 1)[1]
            if target.exists():
                raw = target.read_bytes()
            elif download:
                url = f"https://media.githubusercontent.com/media/nvidia-isaac/video_to_data/{revision}/{relative}/meshes/g1/{name}"
                with urllib.request.urlopen(url, timeout=120) as response:
                    raw = response.read()
            else:
                raise ValueError(f"Missing G1 mesh {name}; use --download-assets for official public LFS files")
            if hashlib.sha256(raw).hexdigest() != expected or len(raw) != int(fields["size"]):
                raise ValueError(f"LFS SHA/size mismatch: {name}")
        if not target.exists():
            target.write_bytes(raw)
        if sha256(target) != hashlib.sha256(raw).hexdigest():
            raise ValueError(f"Existing asset mismatch: {target}")
        assets.append({"file": str(target), "sha256": sha256(target), "bytes": len(raw)})
    root.find("compiler").set("meshdir", str(mesh_dir))
    # Exclude the upstream demonstration floor/lights from the robot asset.
    # The original file, geometry, inertia, joints and kinematics remain intact.
    for world in root.findall("worldbody"):
        for node in list(world):
            if node.tag != "body":
                world.remove(node)
    path = output / "g1_29dof_rev_1_0.xml"
    tree.write(path, encoding="unicode")
    return path, {"repository": "https://github.com/nvidia-isaac/video_to_data", "revision": revision,
                  "original_mjcf": str(original), "original_mjcf_sha256": sha256(original),
                  "prepared_mjcf": str(path), "prepared_mjcf_sha256": sha256(path), "meshes": assets}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-id", default="S018C003P008R001A061")
    parser.add_argument("--v2d-root", type=Path, default=Path("../video_to_data"))
    parser.add_argument("--manifest", type=Path, default=Path("manifests/ntu120.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--nominal-playback-fps", type=float, default=30)
    parser.add_argument("--download-assets", action="store_true")
    parser.add_argument("--reuse-assets-from", type=Path,
                        help="Prior retarget_result.json; reuse its hash-verified G1 assets without duplication")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("Use an empty output directory; previous attempts are retained")
    if not 1 <= args.nominal_playback_fps <= 120:
        parser.error("Invalid nominal playback frequency")
    output.mkdir(parents=True, exist_ok=True)
    import mujoco
    import numpy as np
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    started = time.monotonic()
    sample = next(s for s in json.loads(args.manifest.read_text())["samples"] if s["sample_id"] == args.sample_id)
    source = Path(sample["files"]["skeleton"]).resolve()
    if sha256(source) != sample["provenance"]["skeleton_sha256"]:
        raise ValueError("Released skeleton does not match the selected manifest")
    source_positions, states = NTU120Dataset.read_skeleton(source)
    positions, states = np.asarray(source_positions), np.asarray(states, dtype=np.int8)
    if not np.isfinite(positions).all() or np.any(~np.isin(states, [0, 1, 2])):
        raise ValueError("Invalid source coordinates/tracking state")
    source_record = output / "source_manifest_record.json"
    source_record.write_text(json.dumps(sample, indent=2) + "\n")
    script_snapshot = output / "retarget_script.py"
    script_snapshot.write_bytes(Path(__file__).read_bytes())
    parser_source = Path(sys.modules[NTU120Dataset.__module__].__file__)
    parser_snapshot = output / "ntu120_parser.py"
    parser_snapshot.write_bytes(parser_source.read_bytes())
    provenance = {"manifest_path": str(args.manifest.resolve()), "manifest_sha256": sha256(args.manifest),
                  "source_record_path": str(source_record), "source_record_sha256": sha256(source_record),
                  "adapter_snapshot": str(script_snapshot), "adapter_sha256": sha256(script_snapshot),
                  "parser_snapshot": str(parser_snapshot), "parser_sha256": sha256(parser_snapshot)}
    anchors = [0, 12, 16, 20]
    if np.any(states[:, anchors] != 2):
        unavailable = {"status": "PARTIAL_UNTRUSTED_ANCHORS", "sample_id": sample["sample_id"],
                       "user_id": sample["user_id"], "source_skeleton_sha256": sha256(source),
                       "reason": "Pelvis, both hips and SpineShoulder must be tracked in every frame; no inferred replacement used.",
                       "provenance": provenance,
                       "untrusted_anchor_frames": np.where(np.any(states[:, anchors] != 2, axis=1))[0].tolist()}
        (output / "retarget_result.json").write_text(json.dumps(unavailable, indent=2) + "\n")
        raise ValueError(unavailable["reason"])
    # Camera: X sensor-left, Y up, Z away. World: X away, Y left, Z up.
    transform = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
    assert np.linalg.det(transform) == 1
    world = positions @ transform.T
    if args.reuse_assets_from:
        previous_report = json.loads(args.reuse_assets_from.read_text())
        asset_provenance = previous_report["assets"]
        mjcf = Path(asset_provenance["prepared_mjcf"])
        if sha256(mjcf) != asset_provenance["prepared_mjcf_sha256"]:
            raise ValueError("Reused MJCF hash mismatch")
        for asset in asset_provenance["meshes"]:
            if sha256(asset["file"]) != asset["sha256"]:
                raise ValueError("Reused mesh hash mismatch")
    else:
        mjcf, asset_provenance = prepare_assets(args.v2d_root.resolve(), output / "assets", args.download_assets)
    model = mujoco.MjModel.from_xml_path(str(mjcf))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    names = [model.joint(j).name for j in range(1, model.njnt)]
    if model.nq != 36 or model.nv != 35 or len(names) != 29:
        raise ValueError("Expected G1 free root and 29 scalar joints")
    ids = {model.body(i).name: i for i in range(model.nbody)}
    lower, upper = model.jnt_range[1:, 0], model.jnt_range[1:, 1]
    segments = []
    for side, h in (("left", [4, 5, 6, 7, 12, 13, 14, 15]),
                    ("right", [8, 9, 10, 11, 16, 17, 18, 19])):
        for tag, parent, child, a, b, offset in (
            ("upper_arm", "shoulder_roll_link", "elbow_link", h[0], h[1], None),
            ("forearm", "elbow_link", "wrist_yaw_link", h[1], h[2], None),
            ("palm_direction", "wrist_yaw_link", "wrist_yaw_link", h[2], h[3], [.07, 0, 0]),
            ("thigh", "hip_pitch_link", "knee_link", h[4], h[5], None),
            ("shin", "knee_link", "ankle_pitch_link", h[5], h[6], None),
            ("foot_direction", "ankle_roll_link", "ankle_roll_link", h[6], h[7], [.08, 0, -.03]),
        ):
            segments.append((f"{side}_{tag}", ids[f"{side}_{parent}"], ids[f"{side}_{child}"], a, b,
                             np.asarray(offset) if offset is not None else None))
    def unit(v):
        norm = np.linalg.norm(v, axis=-1, keepdims=True)
        if np.any(norm < 1e-5):
            raise ValueError("Degenerate observed anatomical segment")
        return v / norm
    scale_frames = np.all(states[:, [12, 13, 14]] == 2, axis=1)
    if scale_frames.sum() < 4:
        raise ValueError("At least four fully tracked leg frames are required for morphology scale")
    human_leg = np.median((np.linalg.norm(world[:, 12] - world[:, 13], axis=-1)
                           + np.linalg.norm(world[:, 13] - world[:, 14], axis=-1))[scale_frames])
    robot_leg = (np.linalg.norm(data.xpos[ids['left_hip_pitch_link']] - data.xpos[ids['left_knee_link']])
                 + np.linalg.norm(data.xpos[ids['left_knee_link']] - data.xpos[ids['left_ankle_pitch_link']]))
    scale = float(robot_leg / human_leg)
    root_positions = (world[:, 0] - world[0, 0]) * scale + model.qpos0[:3]
    hip_left = world[:, 12] - world[:, 16]
    hip_left[:, 2] = 0
    root_y = unit(hip_left)
    root_z = np.tile([0., 0., 1.], (len(world), 1))
    root_x = np.cross(root_y, root_z)
    root_rot = np.stack([root_x, root_y, root_z], axis=-1)
    root_quat = Rotation.from_matrix(root_rot).as_quat(scalar_first=True)
    goals = np.stack([unit(world[:, b] - world[:, a]) for _, _, _, a, b, _ in segments], axis=1)
    confidence = np.stack([np.minimum(states[:, a], states[:, b]) for _, _, _, a, b, _ in segments], axis=1)
    weights = np.where(confidence == 2, 1., np.where(confidence == 1, .2, 0.))
    terminal_indices = [i for i, segment in enumerate(segments)
                        if segment[0].endswith(("palm_direction", "foot_direction"))]
    # A short SDK-inferred wrist/hand vector can reverse even though the arm is
    # continuous. It does not observe terminal orientation: retain its data but
    # exclude it from IK, instead of turning sensor inference into wrist motion.
    for index in terminal_indices:
        weights[confidence[:, index] < 2, index] = 0.
    # Kinect wrist-to-hand points do not supply a stable 3-axis palm frame. This
    # body-only G1 pilot retains those observations but leaves all six robot
    # wrist DOFs at neutral. No wrist articulation is invented from SDK points.
    for index, segment in enumerate(segments):
        if segment[0].endswith("palm_direction"):
            weights[:, index] = 0.
    torso_z = unit(world[:, 20] - world[:, 0])
    torso_y = unit(world[:, 4] - world[:, 8])
    lateral_torso_confidence = np.minimum(states[:, 4], states[:, 8])
    lateral_torso_weights = np.where(lateral_torso_confidence == 2, 1.,
                                    np.where(lateral_torso_confidence == 1, .2, 0.))
    q = np.clip(model.qpos0[7:], lower + 1e-6, upper - 1e-6)
    active = np.asarray([i for i, name in enumerate(names) if "_wrist_" not in name])
    neutral_wrist = [name for name in names if "_wrist_" in name]
    joint_output, fk_positions, fk_quats, errors, fits, continuity_weights = [], [], [], [], [], []
    def robot_directions():
        vectors = []
        for _, parent, child, _, _, offset in segments:
            vector = (data.xmat[child].reshape(3, 3) @ offset if offset is not None
                      else data.xpos[child] - data.xpos[parent])
            vectors.append(vector)
        return unit(np.asarray(vectors))
    for frame in range(len(world)):
        data.qpos[:3] = root_positions[frame]
        data.qpos[3:7] = root_quat[frame]
        previous = q.copy()
        prior_weights = np.full(len(active), .025)
        for side, segment in (("left", 0), ("right", 6)):
            # When upper arm and forearm approach collinearity, their positions
            # cease to observe axial shoulder twist. Resolve this nullspace by
            # favoring the preceding robot configuration, never a made-up human
            # orientation. Source target positions/directions are not smoothed.
            elbow_angle = np.rad2deg(np.arccos(np.clip(np.dot(goals[frame, segment],
                                                             goals[frame, segment + 1]), -1, 1)))
            index = list(active).index(names.index(f"{side}_shoulder_yaw_joint"))
            prior_weights[index] += .3 * max(0., 1. - elbow_angle / 20.)
        continuity_weights.append(prior_weights.copy())
        def residual(active_candidate):
            candidate = np.zeros(29)
            candidate[active] = active_candidate
            data.qpos[7:] = candidate
            mujoco.mj_forward(model, data)
            directional = (robot_directions() - goals[frame]) * np.sqrt(weights[frame, :, None])
            torso = data.xmat[ids['torso_link']].reshape(3, 3)
            # Source positions do not observe axial bone twist. A small explicit
            # rest/continuity prior resolves nullspaces; it is not human evidence.
            return np.concatenate([directional.ravel(), .7 * (torso[:, 2] - torso_z[frame]),
                                   .4 * np.sqrt(lateral_torso_weights[frame]) * (torso[:, 1] - torso_y[frame]),
                                   prior_weights * (candidate[active] - previous[active]), .005 * candidate[active]])
        fit = least_squares(residual, q[active], bounds=(lower[active] + 1e-7, upper[active] - 1e-7), max_nfev=150,
                            ftol=1e-7, xtol=1e-7, gtol=1e-7)
        q = np.zeros(29)
        q[active] = fit.x
        residual(q[active])
        dots = np.clip(np.sum(robot_directions() * goals[frame], axis=-1), -1, 1)
        errors.append(np.rad2deg(np.arccos(dots)))
        joint_output.append(q)
        fk_positions.append(data.xpos[1:].copy())
        fk_quats.append(data.xquat[1:].copy())
        fits.append({"source_frame": frame, "converged": bool(fit.success), "nfev": fit.nfev,
                     "weighted_cost": float(fit.cost)})
        if frame % 30 == 0:
            print(f"Retargeted {frame + 1}/{len(world)} frames", flush=True)
    joint_output, errors = np.asarray(joint_output), np.asarray(errors)
    violation = float(np.maximum(np.maximum(lower - joint_output, joint_output - upper), 0).max())
    if violation or not np.isfinite(joint_output).all():
        raise ValueError("Invalid bounded retarget output")
    motion = output / "g1_motion.npz"
    np.savez_compressed(motion, source_positions_m=positions, source_tracking_states=states,
        source_joint_names=np.asarray(JOINT_NAMES), source_frame_indices=np.arange(len(world)),
        camera_to_replay_rotation=transform, root_position_m=root_positions, root_quaternion_wxyz=root_quat,
        joint_positions_rad=joint_output, joint_names=np.asarray(names),
        link_names=np.asarray([model.body(i).name for i in range(1, model.nbody)]),
        fk_link_positions_m=np.asarray(fk_positions), fk_link_quaternions_wxyz=np.asarray(fk_quats),
        segment_direction_errors_degrees=errors, target_directions=goals, target_confidence=confidence,
        target_weights=weights, active_joint_indices=active,
        continuity_prior_weights=np.asarray(continuity_weights))
    converged = sum(f["converged"] for f in fits)
    report = {"status": "PASS_KINEMATIC_RETARGET" if converged == len(world) else "PARTIAL_IK_NONCONVERGENCE", "sample_id": sample["sample_id"],
        "source_dataset": "ntu120", "user_id": sample["user_id"], "action": sample["action"],
        "condition": sample["condition"], "explicit_persona": sample["explicit_persona"],
        "source_skeleton": str(source), "source_skeleton_sha256": sha256(source),
        "body_tracking_id": source.read_text().splitlines()[2].split()[0],
        "body_tracking_id_scope": "Kinect sequence-local tracker ID; not persistent performer identity",
        "provenance": provenance,
        "source_frames": len(world), "source_timestamps_available": False,
        "nominal_playback_fps": args.nominal_playback_fps, "timing_is_capture_timing": False,
        "source_units": "meters", "camera_to_replay_rotation": transform.tolist(),
        "root_displacement_scale": scale, "scale_rule": "G1 neutral left hip-knee-ankle length / median fully-tracked observed left hip-knee-ankle length",
        "scale_fully_tracked_frames": int(scale_frames.sum()),
        "strictly_tracked_anchor_names": [JOINT_NAMES[i] for i in anchors],
        "lateral_torso_inferred_frames": int(np.sum(lateral_torso_confidence == 1)),
        "lateral_torso_unavailable_frames": int(np.sum(lateral_torso_confidence == 0)),
        "run_policy": {"proximal_tracking_weights": {"tracked": 1, "inferred": .2, "absent": 0},
                       "torso_vertical_weight": .7, "torso_lateral_weight": .4,
                       "continuity_prior_weight": .025, "rest_prior_weight": .005,
                       "axial_twist_prior": "shoulder_yaw continuity weight += 0.3 * max(0,1-observed_elbow_angle_degrees/20); positions cannot observe twist near collinearity",
                       "max_nfev": 150, "ftol": 1e-7, "xtol": 1e-7, "gtol": 1e-7},
        "root_height_rule": "G1 asset neutral root height + scaled observed root displacement; not recovered floor/contact",
        "root_orientation_rule": "source horizontal hip axis and camera up; torso tilt fit separately",
        "robot": "V2D G1 29DOF rev1.0 with fixed rubber hands", "assets": asset_provenance,
        "motion_file": str(motion), "motion_sha256": sha256(motion), "joint_limit_violation_rad": violation,
        "tracked_joint_fraction": float(np.mean(states == 2)), "inferred_joint_fraction": float(np.mean(states == 1)),
        "masked_terminal_directions": {segments[i][0]: int(np.sum(weights[:, i] == 0)) for i in terminal_indices},
        "unobserved_dofs_held_at_neutral": neutral_wrist,
        "maximum_adjacent_joint_displacement_rad": float(np.abs(np.diff(joint_output, axis=0)).max()),
        "converged_frames": converged, "fits": fits,
        "segment_errors": {s[0]: {"median_degrees": float(np.median(errors[:, i])),
                                  "p95_degrees": float(np.percentile(errors[:, i], 95)),
                                  "included_frames": int(np.sum(weights[:, i] > 0)),
                                  "included_median_degrees": float(np.median(errors[weights[:, i] > 0, i])) if np.any(weights[:, i] > 0) else None}
                           for i, s in enumerate(segments)},
        "joint_mapping_source": "https://github.com/Kinect/Docs/blob/master/Kinect4Windows2.0/k4w2/Reference/Kinect_for_Windows_v2/Kinect/JointType_Enumeration.md",
        "limitations": ["Kinematic replay only; no task success, contact, balance, dynamics, object or finger target inferred.",
                        "Bone directions preserve measured pose with G1 proportions; no identical human joint trajectory is claimed.",
                        "Axial twist and missing neck DOFs are underconstrained; explicit small rest/continuity priors are not observed style.",
                        "Near-straight-arm shoulder twist uses a stronger explicitly recorded closest-previous-configuration prior; no human axial orientation is claimed.",
                        "All six robot wrist DOFs remain neutral; Kinect wrist/hand points do not reliably recover 3-axis palm orientation. Palm direction errors are diagnostics of omitted targets, not fitted motion.",
                        "Tracked joints weight 1, Kinect-inferred proximal segments weight 0.2, untracked weight 0; inferred terminal palm/foot directions are excluded.",
                        "All original 25 positions and tracking states are preserved; hand tips/thumbs retained but do not control fingers.",
                        "Playback uses declared nominal 30Hz by default; original capture timestamps and physical speed are unknown."],
        "elapsed_seconds": time.monotonic() - started}
    (output / "retarget_result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ["status", "sample_id", "source_frames", "root_displacement_scale",
                                            "converged_frames", "joint_limit_violation_rad", "elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
