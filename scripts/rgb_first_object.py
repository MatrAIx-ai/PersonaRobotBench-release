"""First real knife mesh from the already-selected ActionSense RGB interval.

Uses the external SAM2 and V2D SAM3D modules. Manual image prompts identify the
visible knife; they are explicitly not released annotations or measured geometry.
Run in .venv-rgb-object after the native sm120 dependencies are installed.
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
SAM2_REVISION = "665f8e2ad61cf5f53d65644ff27c8ee525124610"
os.environ.setdefault("LIDRA_SKIP_INIT", "1")
os.environ.setdefault("ATTN_BACKEND", "sdpa")
os.environ.setdefault("SPARSE_ATTN_BACKEND", "sdpa")
os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-12.8")
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def segment(out, frame):
    import cv2
    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    if frame != 22:
        raise ValueError("Reviewed prompts apply to local frame 22 only")
    video = SAMPLE / "S00_split2_label008_C01.mp4"
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, bgr = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"Cannot decode source frame {frame}")
    image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    cv2.imwrite(str(out / f"source_frame{frame:06d}.png"), bgr)
    points = np.array([[1145,489], [1117,501], [1167,484],
                       [1143,511], [1126,477], [1070,480],
                       [1178,501], [1160,463], [1109,478], [1109,489],
                       [1130,485], [1130,514]], dtype=np.float32)
    labels = np.array([1,1,1,0,0,0,0,0,0,0,0,0], dtype=np.int32)
    box = np.array([1090,473,1190,518], dtype=np.float32)
    checkpoint = hf_hub_download("facebook/sam2.1-hiera-large", "sam2.1_hiera_large.pt",
                                 revision=SAM2_REVISION, local_files_only=True)
    started = time.monotonic()
    predictor = SAM2ImagePredictor(build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml", checkpoint, device="cuda"))
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        crop_box = [1000,420,1230,580]
        x1,y1,x2,y2 = crop_box
        predictor.set_image(image[y1:y2,x1:x2])
        crop_masks, scores, _ = predictor.predict(point_coords=points-[x1,y1], point_labels=labels,
                                                 box=box-[x1,y1,x1,y1], multimask_output=True)
        masks = np.zeros((len(crop_masks), *image.shape[:2]), dtype=bool)
        masks[:,y1:y2,x1:x2] = crop_masks
    selected = int(np.argmax(scores))
    mask = masks[selected].astype(bool)
    for i, candidate in enumerate(masks):
        cv2.imwrite(str(out / f"mask_candidate{i}.png"), candidate.astype(np.uint8)*255)
    cv2.imwrite(str(out / "knife_mask.png"), mask.astype(np.uint8)*255)
    overlay = bgr.copy()
    overlay[mask] = (overlay[mask] * .45 + np.array([0,0,255])*.55).astype(np.uint8)
    cv2.imwrite(str(out / "knife_mask_overlay.png"), overlay)
    result = {"stage": "sam2_visible_knife_segmentation", "status": "PREDICTION_REQUIRES_VISUAL_INSPECTION",
              "source_video": str(video), "source_sha256": sha256(video), "frame_index": frame,
              "source_frame_index": 12820+frame, "prompt_source": "assistant manually selected visual points and bbox; not dataset ground truth",
              "point_coordinates_xy": points.tolist(), "point_labels": labels.tolist(), "box_xyxy": box.tolist(),
              "prediction_crop_xyxy": crop_box,
              "model": "facebook/sam2.1-hiera-large", "checkpoint_sha256": sha256(checkpoint),
              "model_revision": SAM2_REVISION,
              "scores": scores.tolist(), "selected_candidate": selected, "mask_pixels": int(mask.sum()),
              "elapsed_seconds": time.monotonic()-started,
              "limitations": ["Handle is occluded by glove", "Thin blade occupies few pixels", "Mask is an estimate, not released annotation"]}
    (out / "segmentation.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


def mesh(out, frame):
    import torch
    import trimesh
    import numpy as np
    from huggingface_hub import hf_hub_download
    from v2d.sam3d.lib.image_to_mesh import image_to_mesh

    pipeline_file = hf_hub_download("facebook/sam-3d-objects", "checkpoints/pipeline.yaml",
                                   revision="2e73555018d2741ccd486e56c24fac41155a1dc6", local_files_only=True)
    snapshot = str(Path(pipeline_file).parent.parent)
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    result_path = out / "mesh_result.json"
    result = {"stage": "v2d_sam3d_objects", "status": "RUNNING", "frame_index": frame,
              "upstream_module": "v2d.sam3d.lib.image_to_mesh", "model_revision": "2e73555018d2741ccd486e56c24fac41155a1dc6",
              "object": "knife", "depth_source": "MoGe monocular predicted depth/intrinsics, not calibrated measurements"}
    result_path.write_text(json.dumps(result, indent=2)+"\n")
    try:
        image_to_mesh(image_path=str(out / f"source_frame{frame:06d}.png"),
                      mask_path=str(out / "knife_mask.png"), mesh_path=str(out / "knife.glb"),
                      transform_path=str(out / "knife_transform.json"),
                      intrinsics_path=str(out / "knife_intrinsics.json"), weights_dir=snapshot,
                      seed=42, with_mesh_postprocess=False, with_texture_baking=False,
                      with_layout_postprocess=False, use_vertex_color=True,
                      depth_path=str(SAMPLE / f"moge_clip_run01/depth/{frame:06d}.png"),
                      depth_intrinsics_path=str(SAMPLE / f"moge_clip_run01/intrinsics/{frame:06d}.json"),
                      depth_mask_path=str(SAMPLE / f"moge_clip_run01/masks/{frame:06d}.png"))
        model = trimesh.load(out / "knife.glb", force="mesh")
        result.update(status="MESH_GENERATED_NOT_TRACKED", vertices=len(model.vertices), faces=len(model.faces),
                      vertices_finite=bool(np.isfinite(model.vertices).all()), bounds=model.bounds.tolist(),
                      mesh_sha256=sha256(out / "knife.glb"))
        if not result["vertices_finite"] or not len(model.faces):
            raise ValueError("Generated mesh is empty/nonfinite")
    except Exception as exc:
        result.update(status="FAIL", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        result.update(elapsed_seconds=time.monotonic()-started,
                      peak_gpu_bytes=torch.cuda.max_memory_allocated(), torch_version=torch.__version__)
        result_path.write_text(json.dumps(result, indent=2)+"\n")
        print(json.dumps(result, indent=2))


def mask_video(out, frame):
    import cv2
    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download
    from sam2.build_sam import build_sam2_video_predictor

    metadata = json.loads((out / "segmentation.json").read_text())
    x1,y1,x2,y2 = metadata["prediction_crop_xyxy"]
    initial = cv2.imread(str(out / "knife_mask.png"), 0) > 0
    cropped_frames = out / "sam2_crop_frames"
    cropped_frames.mkdir(exist_ok=True)
    masks_dir = out / "masks"
    masks_dir.mkdir(exist_ok=True)
    cap = cv2.VideoCapture(str(SAMPLE / "S00_split2_label008_C01.mp4"))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for i in range(count):
        ok, bgr = cap.read()
        if not ok:
            raise RuntimeError(f"Could not decode frame {i}")
        cv2.imwrite(str(cropped_frames / f"{i:06d}.jpg"), bgr[y1:y2,x1:x2], [cv2.IMWRITE_JPEG_QUALITY,98])
    cap.release()
    checkpoint = hf_hub_download("facebook/sam2.1-hiera-large", "sam2.1_hiera_large.pt",
                                 revision=SAM2_REVISION, local_files_only=True)
    started = time.monotonic()
    predictor = build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_l.yaml", checkpoint, device="cuda")
    pixels = {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        state = predictor.init_state(video_path=str(cropped_frames), offload_video_to_cpu=True, offload_state_to_cpu=True)
        predictor.add_new_mask(state, frame_idx=frame, obj_id=1, mask=initial[y1:y2,x1:x2])
        for reverse in [False,True]:
            for idx, ids, logits in predictor.propagate_in_video(state, start_frame_idx=frame, reverse=reverse):
                mask = np.zeros(initial.shape, dtype=np.uint8)
                mask[y1:y2,x1:x2] = (logits[0,0] > 0).cpu().numpy().astype(np.uint8)*255
                cv2.imwrite(str(masks_dir / f"{idx:06d}.png"), mask)
                pixels[idx] = int(np.count_nonzero(mask))
    if sorted(pixels) != list(range(count)) or min(pixels.values()) == 0:
        raise RuntimeError("Mask tracking lacks a nonempty prediction on every selected frame")
    result = {"stage":"sam2_video_knife_masks", "status":"PREDICTED_ALL_FRAMES_REQUIRES_VISUAL_INSPECTION",
              "frame_count":count,"reference_frame":frame,"elapsed_seconds":time.monotonic()-started,
              "mask_pixels":pixels, "model":"facebook/sam2.1-hiera-large",
              "model_revision":SAM2_REVISION,
              "prediction_crop_xyxy":[x1,y1,x2,y2], "limitations":["Predicted visible blade mask, not ground truth", "Occluded handle is absent"]}
    (out / "mask_video_result.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k != "mask_pixels"},indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["mask", "mask-video", "mesh"])
    parser.add_argument("--output", type=Path, default=SAMPLE / "object_run01")
    parser.add_argument("--frame", type=int, default=22)
    args = parser.parse_args()
    protected = {
        "mask": ["segmentation.json", "mask_video_result.json", "mesh_result.json"],
        "mask-video": ["mask_video_result.json", "mesh_result.json"],
        "mesh": ["mesh_result.json", "knife.glb"],
    }
    if any((args.output / name).exists() for name in protected[args.stage]):
        parser.error("Stage outputs already exist; use a new attempt directory to preserve provenance")
    args.output.mkdir(parents=True, exist_ok=True)
    {"mask":segment,"mask-video":mask_video,"mesh":mesh}[args.stage](args.output, args.frame)
