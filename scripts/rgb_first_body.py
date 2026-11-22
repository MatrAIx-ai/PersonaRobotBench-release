#!/usr/bin/env python3
"""Run external V2D SAM3D Body (both body/hand decoders) on prepared RGB.

Uses the official authorized SAM3D checkpoint and bundled MHR TorchScript;
never substitutes released motion annotations for RGB predictions. Dependencies
are an isolated PYTHONPATH overlay over the Blackwell-capable V2D environment.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
REVISION = '11aaa346c7204874a1cbafe3d39a979080b2c55a'
DINOV3_REVISION = '6876159a11b4df116f30f667f8c9888617df0751'
from rgb_source import timestamp_arrays, timestamp_row


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main(args):
    import cv2
    import numpy as np
    import torch
    import torchvision
    from torchvision.models.detection import (
        FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn,
    )

    external = args.v2d_root / 'reconstruction/modules/v2d_sam3d_body/lib'
    sys.path.insert(0, str(external))
    from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body
    from sam_3d_body.metadata.mhr70 import mhr_names

    dinov3_commit = subprocess.check_output(
        ['git', '-C', str(args.dinov3_root), 'rev-parse', 'HEAD'], text=True).strip()
    if dinov3_commit != DINOV3_REVISION:
        raise ValueError(f'Expected pinned DINOv3 architecture {DINOV3_REVISION}')

    source = args.source.resolve()
    provenance = json.loads((source / 'selected_cameras_1.json').read_text())
    view = provenance['views'][0]
    video = ROOT / view['video_file']
    if sha256(video) != view['video_sha256']:
        raise ValueError('Input source hash changed')
    source_times = np.load(ROOT / view['selected_timestamps_file'], allow_pickle=False)
    count = len(source_times['source_frame_index'])
    stop = count if args.frames == 0 else min(count, args.start + args.frames)
    if not 0 <= args.start < stop:
        raise ValueError('Invalid interval')
    output = args.output
    if output.exists():
        raise FileExistsError(f'Preserving existing attempt: {output}')
    output.mkdir(parents=True)
    (output / 'frames').mkdir()

    # Pin the external DINOv3 architecture implementation without changing V2D.
    # All DINO weights come from the authorized Body checkpoint, no extra model.
    hub_load = torch.hub.load
    def pinned_hub_load(repo_or_dir, *pos, **kw):
        if repo_or_dir == 'facebookresearch/dinov3':
            kw['source'] = 'local'
            return hub_load(str(args.dinov3_root), *pos, **kw)
        return hub_load(repo_or_dir, *pos, **kw)
    torch.hub.load = pinned_hub_load
    torch.set_num_threads(4)
    torch.cuda.reset_peak_memory_stats()
    tick = time.perf_counter()
    model, cfg = load_sam_3d_body(str(args.weights / 'model.ckpt'),
                                mhr_path=str(args.weights / 'assets/mhr_model.pt'))
    estimator = SAM3DBodyEstimator(model, cfg)
    torch.hub.load = hub_load
    weights = FasterRCNN_ResNet50_FPN_Weights.COCO_V1
    detector = fasterrcnn_resnet50_fpn(weights=weights).eval().cuda()
    torch.cuda.synchronize()
    load_time = time.perf_counter() - tick
    faces = np.asarray(estimator.faces, dtype=np.int32)
    np.save(output / 'faces.npy', faces, allow_pickle=False)
    capture = cv2.VideoCapture(str(video))
    capture.set(cv2.CAP_PROP_POS_FRAMES, args.start)
    rows = []
    previous_bbox = None
    for index in range(args.start, stop):
        readable, bgr = capture.read()
        if not readable:
            raise ValueError(f'Unreadable source frame {index}')
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        intrinsics = json.loads((source / 'moge_clip_run01/intrinsics' / f'{index:06d}.json').read_text())
        matrix = np.array([[intrinsics['fx'], 0, intrinsics['cx']],
                           [0, intrinsics['fy'], intrinsics['cy']], [0, 0, 1]], dtype=np.float32)
        frame_tick = time.perf_counter()
        with torch.inference_mode():
            tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().cuda() / 255
            detections = detector([tensor])[0]
            keep = (detections['labels'] == 1) & (detections['scores'] >= 0.7)
            boxes = detections['boxes'][keep].cpu().numpy()
            scores = detections['scores'][keep].cpu().numpy()
            if not len(boxes):
                raise RuntimeError(f'No reliable person detection in frame {index}')
            if previous_bbox is None:
                chosen = np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
            else:
                top = np.maximum(boxes[:, :2], previous_bbox[:2])
                bottom = np.minimum(boxes[:, 2:], previous_bbox[2:])
                intersection = np.maximum(bottom - top, 0).prod(axis=1)
                area = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
                prev_area = np.prod(previous_bbox[2:] - previous_bbox[:2])
                overlaps = intersection / np.maximum(area + prev_area - intersection, 1e-8)
                chosen = np.argmax(overlaps)
                if overlaps[chosen] < .3:
                    raise RuntimeError(f'Person track discontinuity in frame {index}')
            bbox = boxes[chosen]
            predictions = estimator.process_one_image(
                rgb, bboxes=bbox[None], cam_int=torch.from_numpy(matrix)[None],
                inference_type='full', use_mask=False,
            )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - frame_tick
        if len(predictions) != 1:
            raise RuntimeError('Expected exactly the selected subject prediction')
        arrays = {}
        for key, value in predictions[0].items():
            if value is None:
                continue
            if isinstance(value, torch.Tensor):
                value = value.detach().float().cpu().numpy()
            arrays[key] = np.asarray(value)
            if arrays[key].dtype.kind in 'fc' and not np.isfinite(arrays[key]).all():
                raise ValueError(f'Nonfinite prediction {key} at frame {index}')
        if arrays['pred_vertices'].shape != (18439, 3) or arrays['pred_keypoints_3d'].shape != (70, 3):
            raise ValueError('Unexpected complete body/hand geometry shape')
        arrays['camera_intrinsics'] = matrix
        arrays['vertices_camera_m'] = arrays['pred_vertices'] + arrays['pred_cam_t'][None]
        arrays['keypoints_camera_m'] = arrays['pred_keypoints_3d'] + arrays['pred_cam_t'][None]
        arrays.update(timestamp_arrays(source_times, index))
        frame_file = output / 'frames' / f'{index:06d}.npz'
        np.savez_compressed(frame_file, **arrays)
        z = arrays['vertices_camera_m'][:, 2]
        if not (z > 0).all():
            raise ValueError('Body behind camera')
        projected = arrays['vertices_camera_m'] @ matrix.T
        projected = projected[:, :2] / projected[:, 2:]
        p2d = arrays['pred_keypoints_2d']
        analytic = arrays['keypoints_camera_m'] @ matrix.T
        analytic = analytic[:, :2] / analytic[:, 2:]
        projection_error = np.linalg.norm(analytic - p2d, axis=-1)
        if projection_error.max() > .1:
            raise ValueError('Body camera projection inconsistent with predicted keypoints')
        # A mesh overlay visualizes geometry actually reconstructed from RGB.
        overlay = bgr.copy()
        for triangle in projected[faces[::4]]:
            cv2.polylines(overlay, [triangle.round().astype(np.int32)], True, (80, 220, 80), 1, cv2.LINE_AA)
        for number, xy in enumerate(p2d):
            cv2.circle(overlay, tuple(xy.round().astype(int)), 3, (20, 20, 240), -1)
        overlay = cv2.addWeighted(bgr, .3, overlay, .7, 0)
        cv2.putText(overlay, f'SAM3D Body + hands | RGB prediction | frame {index}',
                    (25, 45), cv2.FONT_HERSHEY_SIMPLEX, .9, (255, 255, 255), 2)
        if index == args.start:
            cv2.imwrite(str(output / 'first_frame_overlay.jpg'), overlay)
            cv2.imwrite(str(output / 'first_frame_rgb.png'), bgr)
        # Keep previews compressed and do not explode the source video into RGB files.
        cv2.imwrite(str(output / 'frames' / f'{index:06d}_overlay.jpg'), overlay,
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        previous_bbox = bbox
        row = {'local_frame_zero_based': index,
               'source_frame_zero_based': int(arrays['source_frame_index']),
               **timestamp_row(source_times, index),
               'elapsed_s': elapsed, 'person_bbox_xyxy': bbox.tolist(),
               'person_detection_score': float(scores[chosen]),
               'array_shapes': {k: list(v.shape) for k, v in arrays.items()},
               'max_projection_consistency_error_px': float(projection_error.max()),
               'frame_file': str(frame_file.relative_to(output)), 'sha256': sha256(frame_file)}
        rows.append(row)
        (output / 'progress.json').write_text(json.dumps({'frames': rows}, indent=2) + '\n')
        print(json.dumps({'frame': index, 'elapsed_s': round(elapsed, 3),
                          'projection_error_px': row['max_projection_consistency_error_px']}), flush=True)
    capture.release()
    fps = view['source_probe']['avg_frame_rate']
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-framerate', fps,
                    '-start_number', str(args.start), '-i', str(output / 'frames/%06d_overlay.jpg'),
                    '-frames:v', str(len(rows)), '-c:v', 'libx264', '-crf', '20',
                    '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-n',
                    str(output / 'body_overlay.mp4')], check=True)
    result = {'status': 'PASS_RGB_BODY_HANDS_ONLY', 'created_utc': datetime.now(timezone.utc).isoformat(),
              'source_dataset': provenance.get('source_dataset', 'ActionSense'),
              'timestamp_clock': provenance.get('timestamp_clock', 'unix_epoch'),
              'source_descriptor_sha256': sha256(source / 'selected_cameras_1.json'),
              'sample_id': provenance['sample_id'], 'user_id': provenance['user_id'],
              'action': provenance['action'], 'source_video_sha256': view['video_sha256'],
              'source_video': str(video), 'camera_id': view['camera_id'], 'frames': rows,
              'inference_type': 'full', 'object_reconstructed': False, 'isaac_replay': False,
              'model': {'repo': 'facebook/sam-3d-body-dinov3', 'revision': REVISION,
                        'files': {name: sha256(args.weights / name)
                                  for name in ['model.ckpt', 'model_config.yaml', 'assets/mhr_model.pt']}},
              'v2d_commit': subprocess.check_output(['git', '-C', str(args.v2d_root), 'rev-parse', 'HEAD'], text=True).strip(),
              'dinov3_commit': dinov3_commit,
              'keypoint_names': mhr_names,
              'detector': {'architecture': 'torchvision fasterrcnn_resnet50_fpn', 'weights': weights.url,
                           'torchvision': torchvision.__version__, 'subject_selection': 'largest first detection, then maximum IoU continuity'},
              'runtime': {'torch': torch.__version__, 'cuda_build': torch.version.cuda,
                          'gpu': torch.cuda.get_device_name(), 'compute_capability': list(torch.cuda.get_device_capability()),
                          'load_s': load_time, 'peak_torch_allocated_bytes': torch.cuda.max_memory_allocated()},
              'coordinate_convention': 'OpenCV camera: x right, y down, z forward. vertices_camera_m = pred_vertices + pred_cam_t. MHR intrinsic parameters retain native model convention.',
              'limitations': ['Monocular predicted geometry, not measured ground truth.',
                              'Run rgb_first_body_finalize.py before using joint rotations: upstream pred_global_rots is from before the final hand fusion pass.',
                              'Invisible or occluded fingers are model estimates; signing semantics are not independently validated.',
                              'Per-frame MoGe predicted intrinsics are used, without camera calibration or temporal smoothing.',
                              'No object reconstruction, robotic retarget, or Isaac replay in this stage.']}
    (output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'status': result['status'], 'frames': len(rows), 'output': str(output)}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v2d-root', type=Path, default=ROOT.parent / 'video_to_data')
    parser.add_argument('--dinov3-root', type=Path, default=ROOT.parent / 'dinov3')
    parser.add_argument('--weights', type=Path, default=Path.home() / '.cache/huggingface/hub/models--facebook--sam-3d-body-dinov3/snapshots' / REVISION)
    parser.add_argument('--source', type=Path, default=ROOT / 'data/v2d/rgb_first/S00_split2_label008')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--frames', type=int, default=1, help='0 for remaining full clip')
    main(parser.parse_args())
