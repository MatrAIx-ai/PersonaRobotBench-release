"""Track the first RGB-reconstructed knife with external V2D FoundationPose.

Uses the NVLabs research PyTorch model and each frame's own predicted MoGe K.
Exports predicted camera-space poses; never translates objects to force contact.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data/v2d/rgb_first/S00_split2_label008"
os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-12.8")
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(args):
    out = args.output
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Tracking output directory is nonempty; choose a new attempt directory")
    import cv2
    import numpy as np
    import torch
    import trimesh
    from scipy.spatial.transform import Rotation
    from v2d.common.datatypes import CameraIntrinsics, DepthImage, Mask, Transform3d
    from v2d.common.datatypes import Image
    from v2d.mesh.lib.mesh import Mesh
    from v2d.foundation_pose.lib.foundation_pose_tracker import FoundationPoseTracker

    out.mkdir(parents=True, exist_ok=True)
    geometry = args.geometry
    source_transform = Transform3d.load(str(geometry / "knife_transform.json"))
    model = trimesh.load(geometry / "knife.glb", force="mesh", process=False)
    model.vertices *= np.asarray(source_transform.scale)
    model.export(out / "knife_metric.glb")
    started = time.monotonic()
    tracker = FoundationPoseTracker(Mesh.from_trimesh(model),
        str(ROOT / "data/v2d/weights/foundationpose"), backend="nvlabs_pytorch")
    video = SAMPLE / "S00_split2_label008_C01.mp4"
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    poses = {}
    diagnostics = {}
    recovery_frames = []
    def blade_axis_alignment(mask, intrinsics, matrices):
        # First-frame visual prompt: blade tip points from heel (1100,509)
        # toward tip (1183,479). This explicitly documented tracking prompt is
        # not a released annotation. In this selected clip the observed mask
        # stays in that image-plane hemisphere; no true rotation is invented.
        yy,xx = np.where(mask.mask>0)
        points = np.stack([xx,yy],axis=1)
        eigval,eigvec = np.linalg.eigh(np.cov(points.T))
        axis = eigvec[:,-1]
        reference = np.array([83.,-30.])
        if axis @ reference < 0:
            axis = -axis
        # Inspected SAM3D geometry has the pointed blade at canonical +z and
        # the inferred handle at -z. Bind this cue to the exact saved mesh hash.
        center = model.bounds.mean(0)
        tip = center.copy();tip[2] = model.bounds[1,2]
        heel = center.copy();heel[2] = model.bounds[0,2]
        mats = np.asarray(matrices).reshape(-1,4,4)
        a = np.einsum('nij,j->ni',mats[:,:3,:3],tip)+mats[:,:3,3]
        b = np.einsum('nij,j->ni',mats[:,:3,:3],heel)+mats[:,:3,3]
        delta = (a[:,:2]/a[:,2:]-b[:,:2]/b[:,2:])*[intrinsics.fx,intrinsics.fy]
        delta /= np.maximum(np.linalg.norm(delta,axis=1,keepdims=True),1e-9)
        return delta @ axis
    registration_mask = Mask.load(str(geometry / "masks" / f"{args.reference:06d}.png"))
    def load(i):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, bgr = cap.read()
        if not ok:
            raise RuntimeError(f"Source frame {i} unavailable")
        return (Image(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)),
            DepthImage.load(str(SAMPLE / "moge_clip_run01/depth" / f"{i:06d}.png")),
            CameraIntrinsics.load(str(SAMPLE / "moge_clip_run01/intrinsics" / f"{i:06d}.json")))
    def inspect(i, rgb, intrinsics, pose):
        from Utils import nvdiffrast_render
        mat = pose.to_matrix()
        mask = cv2.imread(str(geometry / "masks" / f"{i:06d}.png"),0)>0
        with torch.no_grad():
            _, rendered, _ = nvdiffrast_render(intrinsics.to_matrix(),intrinsics.height,intrinsics.width,
                torch.as_tensor(mat[None],device="cuda",dtype=torch.float) @ torch.linalg.inv(tracker._est.get_tf_to_centered_mesh()),
                glctx=tracker._glctx,mesh_tensors=tracker._est.mesh_tensors,get_normal=False)
        pred = rendered[0].cpu().numpy()>0.001
        union = int((pred|mask).sum())
        iou = float((pred&mask).sum()/max(1,union))
        overlap = float((pred&mask).sum()/max(1,mask.sum()))
        contour,_ = cv2.findContours(pred.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        overlay = cv2.cvtColor(rgb.data,cv2.COLOR_RGB2BGR)
        cv2.drawContours(overlay,contour,-1,(0,255,255),1)
        if i in [0,22,23,24,44,66,88,110,132,154,175]:
            cv2.imwrite(str(out / f"overlay_{i:06d}.png"),overlay)
        diagnostics[i] = {"mask_iou":iou,"visible_mask_recall":overlap,
            "rendered_pixels":int(pred.sum()),"observed_pixels":int(mask.sum()),
            "low_overlap_flag":iou<0.2,"possible_occlusion":int(mask.sum())<int(pred.sum())*.75}
        if args.signed_blade_axis:
            diagnostics[i]["signed_blade_axis_alignment"] = float(blade_axis_alignment(Mask(mask),intrinsics,mat)[0])
        return iou
    def rerank_registration(mask, intrinsics, previous):
        """Select only among current-frame FoundationPose-generated hypotheses.

        The learned ranker alone flips this thin knife by 180 degrees. Score each
        real hypothesis against the current visible mask and a temporal prior.
        No pose is copied/interpolated or tied to the reconstructed human wrist.
        """
        from Utils import nvdiffrast_render
        candidates = tracker._est.poses
        centered_tf = tracker._est.get_tf_to_centered_mesh()
        original = (candidates @ centered_tf).detach().cpu().numpy()
        h,w = mask.mask.shape
        yy,xx = np.where(mask.mask>0)
        x1,x2 = max(0,int(xx.min())-100),min(w,int(xx.max())+101)
        y1,y2 = max(0,int(yy.min())-100),min(h,int(yy.max())+101)
        k = intrinsics.to_matrix().copy()
        k[0,2] -= x1
        k[1,2] -= y1
        obs = torch.as_tensor(mask.mask[y1:y2,x1:x2].astype(bool),device="cuda")
        ious = []
        with torch.no_grad():
            for start in range(0,len(candidates),32):
                _,dep,_ = nvdiffrast_render(k,y2-y1,x2-x1,candidates[start:start+32],
                    glctx=tracker._glctx,mesh_tensors=tracker._est.mesh_tensors,get_normal=False)
                rendered = dep>.001
                intersect = (rendered & obs).sum((1,2))
                union = (rendered | obs).sum((1,2)).clamp(min=1)
                ious.extend((intersect/union).cpu().tolist())
        last = previous.to_matrix()
        angular = Rotation.from_matrix(original[:,:3,:3] @ last[:3,:3].T).magnitude()
        distance = np.linalg.norm(original[:,:3,3]-last[:3,3],axis=1)
        # Fixed engineering temporal prior, recorded verbatim in output metadata.
        objective = np.asarray(ious)-.15*angular-.5*distance
        axis_alignment = blade_axis_alignment(mask,intrinsics,original)
        if args.signed_blade_axis:
            objective -= .5*(1-axis_alignment)
        selected = int(np.argmax(objective))
        chosen = Transform3d.from_matrix(original[selected])
        tracker.reset_to_pose(chosen)
        return chosen, {"selected_rank":selected,"mask_iou":float(ious[selected]),
            "angle_from_previous_radians":float(angular[selected]),
            "translation_from_previous_m":float(distance[selected]),
            "signed_blade_axis_alignment":float(axis_alignment[selected]),
            "candidates":len(candidates),"objective":float(objective[selected])}
    rgb,depth,intrinsics = load(args.reference)
    initial = tracker.register(rgb, depth, registration_mask, intrinsics, iteration=10)
    poses[args.reference] = initial.to_matrix()
    inspect(args.reference,rgb,intrinsics,initial)
    initial.save(str(out / f"{args.reference:06d}.json"))
    directions = [range(args.reference+1, min(total,args.reference+args.frames) if args.frames else total)]
    if not args.frames:
        directions.append(range(args.reference-1,-1,-1))
    for indices in directions:
        tracker.reset_to_pose(initial)
        previous = initial
        for i in indices:
            rgb,depth,intrinsics = load(i)
            rerank_info = None
            if args.rerank_recovery:
                pose = tracker.track_one(rgb,depth,intrinsics,iteration=5)
                iou = inspect(i,rgb,intrinsics,pose)
                delta = pose.to_matrix()[:3,:3] @ previous.to_matrix()[:3,:3].T
                angle = Rotation.from_matrix(delta).magnitude()
                reversed_axis = args.signed_blade_axis and diagnostics[i]["signed_blade_axis_alignment"]<.2
                if iou < args.recovery_iou or angle > np.pi/3 or reversed_axis:
                    mask = Mask.load(str(geometry / "masks" / f"{i:06d}.png"))
                    tracker.register(rgb,depth,mask,intrinsics,iteration=10)
                    pose, rerank_info = rerank_registration(mask,intrinsics,previous)
                    recovery_frames.append(i)
            elif args.recovery_iou > 0:
                mask = Mask.load(str(geometry / "masks" / f"{i:06d}.png"))
                pose, recovered = tracker.track_one_with_recovery(rgb,depth,mask,intrinsics,
                    iteration=5,iou_thresh=args.recovery_iou,recovery_iteration=10)
                if recovered:
                    recovery_frames.append(i)
            else:
                pose = tracker.track_one(rgb,depth,intrinsics,iteration=5)
            matrix = pose.to_matrix()
            if not np.isfinite(matrix).all():
                raise RuntimeError(f"Nonfinite object pose at {i}")
            poses[i] = matrix
            inspect(i,rgb,intrinsics,pose)
            if rerank_info is not None:
                diagnostics[i]["registration_reranking"] = rerank_info
            previous = pose
            pose.save(str(out / f"{i:06d}.json"))
            print(json.dumps({"frame":i,"translation":matrix[:3,3].tolist()}),flush=True)
    cap.release()
    frames = np.array(sorted(poses), dtype=np.int32)
    matrices = np.stack([poses[int(i)] for i in frames])
    np.save(out / "object_to_camera.npy", matrices)
    np.save(out / "local_frame_indices.npy", frames)
    source = np.load(SAMPLE / "S00_split2_label008_C01_timestamps.npz", allow_pickle=False)
    np.savez_compressed(out / "timestamps.npz", local_frame_indices=frames,
        source_frame_indices=source["source_frame_index"][frames],
        source_epoch_ns=(source["source_epoch_seconds"]*np.int64(10**9)+source["source_nanoseconds"])[frames])
    result = {"stage":"v2d_foundationpose", "status":"TRACKING_COMPLETED_REQUIRES_RENDER_INSPECTION",
        "frame_count":len(frames),"source_frame_count":total,"local_frame_indices":frames.tolist(),
        "geometry":str(geometry),"object":"knife","backend":tracker.runtime_info,
        "metric_scale_source":"SAM3D Objects scene scale from MoGe predicted pointmap",
        "coordinate_convention":"OpenCV camera: +x right, +y down, +z forward; no forced wrist contact",
        "pose_convention":"object_to_camera","mesh_units":"m",
        "mesh_file":"knife_metric.glb","mesh_sha256":sha256(out / "knife_metric.glb"),
        "poses_file":"object_to_camera.npy","poses_sha256":sha256(out / "object_to_camera.npy"),
        "timestamps_file":"timestamps.npz","timestamps_sha256":sha256(out / "timestamps.npz"),
        "source_video_sha256":sha256(video),"per_frame_diagnostics":diagnostics,
        "recovery_iou_threshold":args.recovery_iou,"recovery_frames":recovery_frames,
        "registration_reranking":args.rerank_recovery,
        "reranking_objective":"current-mask IoU - 0.15 * angle-from-previous radians - 0.5 * translation-from-previous meters - optional 0.5*(1-signed-blade-axis alignment)" if args.rerank_recovery else None,
        "signed_blade_axis_prior": {"enabled":args.signed_blade_axis,"reference_frame":22,
            "manual_heel_xy":[1100,509],"manual_tip_xy":[1183,479],"canonical_blade_tip_axis":"+z",
            "source":"assistant visual prompt + inspection of predicted mesh, not released annotations",
            "assumption":"Observed mask major axis stays in reference image-plane hemisphere during selected 8-second clip"},
        "render_coordinate_fix":"Apply inverse center transform to original-mesh pose before rendering centered FoundationPose tensors",
        "per_frame_intrinsics":True,"elapsed_seconds":time.monotonic()-started,
        "rotation_orthogonality_max_error":float(np.abs(matrices[:,:3,:3]@matrices[:,:3,:3].transpose(0,2,1)-np.eye(3)).max()),
        "determinant_range":[float(np.linalg.det(matrices[:,:3,:3]).min()),float(np.linalg.det(matrices[:,:3,:3]).max())],
        "translation_bounds":[matrices[:,:3,3].min(0).tolist(),matrices[:,:3,3].max(0).tolist()],
        "limitations":["Monocular geometry and depth are predictions, not calibrated measurements",
            "Handle may be hallucinated or absent because of occlusion", "Rigid knife only; cutting cucumber changes topology and is not reconstructed"]}
    (out / "tracking_result.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k != "per_frame_diagnostics"},indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--geometry",type=Path,default=SAMPLE / "object_run03")
    p.add_argument("--output",type=Path,default=SAMPLE / "object_track_run01")
    p.add_argument("--reference",type=int,default=22)
    p.add_argument("--frames",type=int,default=0,help="Nonzero first-run smoke-test frame count; 0 processes all176")
    p.add_argument("--recovery-iou",type=float,default=0,help="Use upstream mask-based re-registration below this silhouette IoU; 0 disables")
    p.add_argument("--rerank-recovery",action="store_true",help="Rerank actual registration hypotheses by visible-mask IoU and temporal continuity")
    p.add_argument("--signed-blade-axis",action="store_true",help="Apply documented first-frame manual tip/heel cue to resolve knife direction ambiguity")
    main(p.parse_args())
