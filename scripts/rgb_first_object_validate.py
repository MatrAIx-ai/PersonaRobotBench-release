"""Audit tracked RGB knife artifacts after visual inspection of actual overlays."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(args):
    out = args.output
    report_path = out / "tracking_result.json"
    report = json.loads(report_path.read_text())
    sample = out.parent
    poses = np.load(out / report["poses_file"], allow_pickle=False)
    mesh = trimesh.load(out / report["mesh_file"], force="mesh", process=False)
    timestamps = np.load(out / report["timestamps_file"], allow_pickle=False)
    source = np.load(sample / "S00_split2_label008_C01_timestamps.npz", allow_pickle=False)
    epoch_ns = source["source_epoch_seconds"]*np.int64(10**9)+source["source_nanoseconds"]
    checks = {
        "all_176_camera_poses": poses.shape == (176,4,4),
        "finite_poses": bool(np.isfinite(poses).all()),
        "proper_rotations": bool(np.allclose(np.linalg.det(poses[:,:3,:3]),1,atol=1e-5)),
        "orthogonal_rotations": bool(np.allclose(poses[:,:3,:3]@poses[:,:3,:3].transpose(0,2,1),np.eye(3),atol=1e-5)),
        "homogeneous_bottom_rows": bool(np.allclose(poses[:,3], [0,0,0,1])),
        "nonempty_finite_mesh": bool(len(mesh.faces)>0 and np.isfinite(mesh.vertices).all()),
        "mesh_hash": digest(out / report["mesh_file"]) == report["mesh_sha256"],
        "poses_hash": digest(out / report["poses_file"]) == report["poses_sha256"],
        "timestamps_hash": digest(out / report["timestamps_file"]) == report["timestamps_sha256"],
        "source_video_hash": digest(sample / "S00_split2_label008_C01.mp4") == report["source_video_sha256"],
        "exact_local_frame_indices": bool(np.array_equal(timestamps["local_frame_indices"],np.arange(176))),
        "exact_source_frame_indices": bool(np.array_equal(timestamps["source_frame_indices"],source["source_frame_index"])),
        "exact_original_epoch_nanoseconds": bool(np.array_equal(timestamps["source_epoch_ns"],epoch_ns)),
        "all_frame_diagnostics": sorted(map(int,report["per_frame_diagnostics"])) == list(range(176)),
    }
    diagnostics = report["per_frame_diagnostics"]
    rotation_steps = np.rad2deg(Rotation.from_matrix(poses[1:,:3,:3] @ poses[:-1,:3,:3].transpose(0,2,1)).magnitude())
    translation_steps = np.linalg.norm(np.diff(poses[:,:3,3],axis=0),axis=1)
    checks["no_tip_handle_flip_over_90_degrees_between_adjacent_frames"] = bool(rotation_steps.max()<90)
    iou = np.array([diagnostics[str(i)]["mask_iou"] for i in range(176)])
    coverage = np.array([diagnostics[str(i)]["visible_mask_recall"] for i in range(176)])
    # Engineering smoke gates measure consistency against model-estimated masks,
    # not reconstruction accuracy against ground truth.
    checks["median_mask_iou_at_least_0_35"] = bool(np.median(iou)>=.35)
    checks["no_frame_mask_iou_below_0_15"] = bool(iou.min()>=.15)
    checks["median_visible_mask_coverage_at_least_0_65"] = bool(np.median(coverage)>=.65)
    required = [0,22,44,66,88,110,132,154,175]
    checks["declared_review_covers_required_frames"] = sorted(args.visually_reviewed_frames)==required
    checks["reviewed_overlays_exist"] = all((out/f"overlay_{i:06d}.png").is_file() for i in required)
    checks["visual_review_approved"] = args.visual_approved
    validation = {"checks": checks, "visual_reviewed_frames":args.visually_reviewed_frames,
        "visual_review_note":args.review_note,
        "mask_iou_min_median_max":[float(iou.min()),float(np.median(iou)),float(iou.max())],
        "visible_mask_recall_min_median_max":[float(coverage.min()),float(np.median(coverage)),float(coverage.max())],
        "adjacent_rotation_degrees_median_max":[float(np.median(rotation_steps)),float(rotation_steps.max())],
        "adjacent_translation_meters_median_max":[float(np.median(translation_steps)),float(translation_steps.max())],
        "geometry_vertices":len(mesh.vertices),"geometry_faces":len(mesh.faces),
        "claim_scope":"Pipeline and image-mask consistency validation only, not ground-truth reconstruction, physical contact, or Isaac validation"}
    report["validation"] = validation
    report["status"] = "PASS_OBJECT_POSE_TRACKING" if all(checks.values()) else "PARTIAL_OBJECT_POSE_TRACKING"
    report_path.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({"status":report["status"],**validation},indent=2))
    return 0 if all(checks.values()) else 2


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--visually-reviewed-frames",type=int,nargs="+",required=True)
    p.add_argument("--review-note",required=True)
    p.add_argument("--visual-approved",action="store_true",help="Only pass after actual visual review confirms no known gross geometric failure")
    raise SystemExit(main(p.parse_args()))
