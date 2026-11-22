#!/usr/bin/env python3
"""Bounded visible-plate SAM2/SAM3D attempt for EPIC P01_11_0.

Prompts are manually selected visual inputs, never released segmentation labels.
Missing/occluded geometry and monocular scale remain model uncertainty.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

from rgb_first_body import ROOT, sha256

os.environ.setdefault('LIDRA_SKIP_INIT', '1')
os.environ.setdefault('ATTN_BACKEND', 'sdpa')
os.environ.setdefault('SPARSE_ATTN_BACKEND', 'sdpa')
os.environ.setdefault('CUDA_HOME', '/usr/local/cuda-12.8')
os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '12.0')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
SAM2_REVISION = '665f8e2ad61cf5f53d65644ff27c8ee525124610'
SAM3D_REVISION = '2e73555018d2741ccd486e56c24fac41155a1dc6'


def checkpoint():
    from huggingface_hub import hf_hub_download
    return hf_hub_download('facebook/sam2.1-hiera-large', 'sam2.1_hiera_large.pt',
                           revision=SAM2_REVISION, local_files_only=True)


def source_record(source):
    descriptor = source / 'selected_cameras_1.json'
    result = json.loads(descriptor.read_text())
    if result['sample_id'] != 'P01_11_0':
        raise ValueError('These reviewed prompts apply only to P01_11_0 frame 0')
    view = result['views'][0]
    if sha256(view['video_file']) != view['video_sha256']:
        raise ValueError('Source video changed')
    return {'sample_id': result['sample_id'], 'user_id': result['user_id'],
            'action': result['action'], 'source_descriptor_sha256': sha256(descriptor),
            'source_video_sha256': view['video_sha256'], 'source_frame_zero_based': 0,
            'source_image_sha256': sha256(source / 'frames/000000.png'),
            'adapter_sha256': sha256(__file__),
            'created_utc': datetime.now(timezone.utc).isoformat()}


def mask(source, out):
    import cv2
    import numpy as np
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    result = source_record(source)
    bgr = cv2.imread(str(source / 'frames/000000.png'))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    points = np.array([[371,201], [353,184], [394,218], [370,237],
                       [308,257], [438,230], [310,197]], dtype=np.float32)
    labels = np.array([1,1,1,1,0,0,0], dtype=np.int32)
    box = np.array([319,151,427,253], dtype=np.float32)
    weights = checkpoint()
    tick = time.monotonic()
    predictor = SAM2ImagePredictor(build_sam2('configs/sam2.1/sam2.1_hiera_l.yaml', weights, device='cuda'))
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        predictor.set_image(rgb)
        masks, scores, _ = predictor.predict(point_coords=points, point_labels=labels,
                                             box=box, multimask_output=True)
    selected = int(np.argmax(scores))
    for i, candidate in enumerate(masks):
        cv2.imwrite(str(out / f'mask_candidate{i}.png'), candidate.astype(np.uint8)*255)
    visible = masks[selected].astype(bool)
    cv2.imwrite(str(out / 'plate_mask.png'), visible.astype(np.uint8)*255)
    overlay = bgr.copy()
    overlay[visible] = (overlay[visible]*0.45 + np.array([0,0,255])*0.55).astype(np.uint8)
    cv2.imwrite(str(out / 'plate_mask_overlay.png'), overlay)
    result.update(status='PREDICTION_REQUIRES_VISUAL_INSPECTION', object='plate',
                  prompt_source='Assistant manually selected visible image points/bbox; not released ground truth',
                  point_coordinates_xy=points.tolist(), point_labels=labels.tolist(), box_xyxy=box.tolist(),
                  scores=scores.tolist(), selected_candidate=selected, mask_pixels=int(visible.sum()),
                  model='facebook/sam2.1-hiera-large', model_revision=SAM2_REVISION,
                  checkpoint_sha256=sha256(weights), mask_sha256=sha256(out/'plate_mask.png'),
                  elapsed_seconds=time.monotonic()-tick)
    (out/'segmentation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


def mesh(source, out):
    import torch
    import trimesh
    import numpy as np
    from huggingface_hub import hf_hub_download
    from v2d.sam3d.lib.image_to_mesh import image_to_mesh
    result = source_record(source)
    segment = json.loads((out/'segmentation.json').read_text())
    review = json.loads((out/'mask_visual_review.json').read_text())
    if review['status'] != 'PASS_VISIBLE_MASK_ONLY' or review['mask_sha256'] != sha256(out/'plate_mask.png'):
        raise ValueError('A matching explicit visible-mask review is required')
    if segment['mask_sha256'] != sha256(out/'plate_mask.png'):
        raise ValueError('Selected mask changed')
    config = hf_hub_download('facebook/sam-3d-objects', 'checkpoints/pipeline.yaml',
                             revision=SAM3D_REVISION, local_files_only=True)
    weights = str(Path(config).parent.parent)
    tick = time.monotonic(); torch.cuda.reset_peak_memory_stats()
    result.update(status='RUNNING', object='plate', model_revision=SAM3D_REVISION,
                  object_geometry_source='SAM3D prediction, not released geometry',
                  depth_source='MoGe monocular predicted depth/intrinsics; no calibrated metric scale',
                  segmentation_report_sha256=sha256(out/'segmentation.json'),
                  mask_visual_review_sha256=sha256(out/'mask_visual_review.json'))
    result_file=out/'mesh_result.json'; result_file.write_text(json.dumps(result,indent=2)+'\n')
    try:
        image_to_mesh(image_path=str(source/'frames/000000.png'), mask_path=str(out/'plate_mask.png'),
                      mesh_path=str(out/'plate.glb'), transform_path=str(out/'plate_transform.json'),
                      intrinsics_path=str(out/'plate_intrinsics.json'), weights_dir=weights,
                      seed=42, with_mesh_postprocess=False, with_texture_baking=False,
                      with_layout_postprocess=False, use_vertex_color=True,
                      depth_path=str(source/'moge_run01/depth/000000.png'),
                      depth_intrinsics_path=str(source/'moge_run01/intrinsics/000000.json'),
                      depth_mask_path=str(source/'moge_run01/masks/000000.png'))
        model=trimesh.load(out/'plate.glb',force='mesh')
        result.update(status='MESH_GENERATED_NOT_TRACKED',vertices=len(model.vertices),faces=len(model.faces),
                      vertices_finite=bool(np.isfinite(model.vertices).all()),bounds=model.bounds.tolist(),
                      mesh_sha256=sha256(out/'plate.glb'))
        if not result['vertices_finite'] or not len(model.faces):
            raise ValueError('Empty/nonfinite generated mesh')
    except Exception as exc:
        result.update(status='FAIL',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        result.update(elapsed_seconds=time.monotonic()-tick, peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                      torch_version=torch.__version__)
        result_file.write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result,indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['mask','mesh'])
    parser.add_argument('--source',type=Path,default=ROOT/'data/v2d/epic_first/P01_11_0')
    parser.add_argument('--output',type=Path,default=ROOT/'data/v2d/epic_first/P01_11_0/object_run01')
    args=parser.parse_args()
    protected={'mask':['segmentation.json'],'mesh':['mesh_result.json','plate.glb']}[args.stage]
    if any((args.output/name).exists() for name in protected):
        parser.error('Attempt exists; choose a fresh output and preserve prior evidence')
    args.output.mkdir(parents=True,exist_ok=True)
    {'mask':mask,'mesh':mesh}[args.stage](args.source.resolve(),args.output.resolve())
