#!/usr/bin/env python3
"""Run unmodified external V2D MoGe on exactly the first prepared C01 RGB frame.

Run with the existing V2D Python and an isolated MoGe dependency overlay on
PYTHONPATH. This performs depth/intrinsics inference, not full reconstruction.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
MODEL_REPO = 'Ruicheng/moge-2-vitl-normal'
MODEL_REVISION = 'cb0e8bbd6b1e243589717c78e750b1ba4c093acf'


def prepare_checkpoint() -> dict:
    """Download only V2D's official checkpoint, once, into the shared HF cache."""
    from huggingface_hub import HfApi, hf_hub_download
    info = HfApi().model_info(MODEL_REPO, revision=MODEL_REVISION, files_metadata=True)
    artifact = next(row for row in info.siblings if row.rfilename == 'model.pt')
    cached = hf_hub_download(MODEL_REPO, 'model.pt', revision=MODEL_REVISION)
    metadata = {
        'repo': MODEL_REPO, 'revision': MODEL_REVISION, 'file': 'model.pt',
        'size': artifact.size, 'cached_path': cached,
        'license': 'MoGe code MIT, bundled DINOv2 code Apache-2.0; '
                   'official model repository README has no separate license field',
        'source': 'V2D v2d_moge/lib/download_weights.py default',
    }
    expected_sha = artifact.lfs.sha256 if artifact.lfs is not None else None
    if expected_sha and sha256(Path(cached)) != expected_sha:
        raise ValueError('Downloaded checkpoint does not match official LFS checksum')
    output = ROOT / 'data/v2d/rgb_first/moge_checkpoint.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        if json.loads(output.read_text()) != metadata:
            raise FileExistsError('Existing checkpoint manifest differs; preserved')
    else:
        output.write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps({'checkpoint_manifest': str(output), 'official_sha256': expected_sha,
                      'size': artifact.size}, indent=2))
    return metadata


def sha256(path: Path) -> str:
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def run(v2d_root: Path, output: Path) -> dict:
    import cv2
    import numpy as np
    from PIL import Image
    import torch
    from v2d.common.datatypes import CameraIntrinsics, DepthImage

    if output.exists():
        raise FileExistsError(f'Use a new attempt directory; existing results preserved: {output}')
    checkpoint = json.loads((ROOT / 'data/v2d/rgb_first/moge_checkpoint.json').read_text())
    weights = Path(checkpoint['cached_path'])
    if not weights.is_file() or weights.stat().st_size != checkpoint['size']:
        raise ValueError('Missing or incorrectly sized official MoGe checkpoint')
    source_dir = ROOT / 'data/v2d/rgb_first/S00_split2_label008'
    provenance = json.loads((source_dir / 'selected_cameras_1.json').read_text())
    view = provenance['views'][0]
    video = ROOT / view['video_file']
    if sha256(video) != view['video_sha256']:
        raise ValueError('Prepared source video checksum changed')
    output.mkdir(parents=True)
    image_path = output / 'source_frame000000.png'
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', str(video),
                    '-frames:v', '1', '-n', str(image_path)], check=True)
    module_path = v2d_root / 'reconstruction/modules/v2d_moge/lib/image_to_depth.py'
    spec = importlib.util.spec_from_file_location('external_v2d_moge_image_to_depth', module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    started = datetime.now(timezone.utc).isoformat()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    tick = time.perf_counter()
    module.image_to_depth(
        image_path=str(image_path), depth_path=str(output / 'depth.png'),
        intrinsics_path=str(output / 'intrinsics.json'), weights_path=str(weights),
        points_path=str(output / 'points.npy'), normals_path=str(output / 'normals.npy'),
        mask_path=str(output / 'mask.png'),
    )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - tick
    points = np.load(output / 'points.npy', allow_pickle=False)
    depth = points[..., 2]
    mask = np.asarray(Image.open(output / 'mask.png')) > 0
    normals = np.load(output / 'normals.npy', allow_pickle=False)
    camera = CameraIntrinsics.load(str(output / 'intrinsics.json'))
    decoded_depth = DepthImage.load(str(output / 'depth.png')).depth
    width, height = Image.open(image_path).size
    if points.shape != (height, width, 3) or normals.shape != points.shape:
        raise ValueError('Prediction dimensions do not match input image')
    if mask.shape != (height, width) or mask.sum() == 0:
        raise ValueError('Empty or incorrectly shaped predicted validity mask')
    valid_depth = depth[mask]
    if not np.isfinite(points[mask]).all() or not (valid_depth > 0).all():
        raise ValueError('Nonfinite or nonpositive valid predicted geometry')
    if not np.isfinite(normals[mask]).all():
        raise ValueError('Nonfinite predicted normals')
    if camera.width != width or camera.height != height or min(camera.fx, camera.fy) <= 0:
        raise ValueError('Invalid predicted intrinsics')
    lo, hi = np.percentile(valid_depth, [2, 98])
    if hi <= lo:
        raise ValueError('Degenerate predicted depth distribution')
    display = np.zeros(mask.shape, dtype=np.uint8)
    display[mask] = (255 * np.clip((depth[mask] - lo) / (hi - lo), 0, 1)).astype(np.uint8)
    colored = cv2.applyColorMap(display, cv2.COLORMAP_TURBO)
    colored[~mask] = 0
    cv2.imwrite(str(output / 'depth_preview.png'), colored)
    result = {
        'status': 'PASS_DEPTH_AND_INTRINSICS_ONLY', 'started_at_utc': started,
        'sample_id': provenance['sample_id'], 'user_id': provenance['user_id'],
        'action': provenance['action'], 'camera_id': view['camera_id'],
        'local_frame_zero_based': 0, 'original_source_frame_zero_based': view['source_frame_range_half_open'][0],
        'source_epoch_s': view['selected_first_epoch_s'],
        'source_video_file': str(video), 'source_video_sha256': view['video_sha256'],
        'source_rgb_sha256': sha256(image_path), 'v2d_module': str(module_path),
        'v2d_module_sha256': sha256(module_path),
        'v2d_commit': subprocess.run(['git', '-C', str(v2d_root), 'rev-parse', 'HEAD'],
                                     text=True, capture_output=True, check=True).stdout.strip(),
        'model': checkpoint, 'model_sha256': sha256(weights),
        'moge_code_commit': '925b8ed835a7a9cdb7578ba15c658a0afc969030',
        'utils3d_code_commit': '3fab839f0be9931dac7c8488eb0e1600c236e183',
        'runtime': {'torch': torch.__version__, 'cuda_build': torch.version.cuda,
                    'gpu': torch.cuda.get_device_name(), 'compute_capability': list(torch.cuda.get_device_capability()),
                    'elapsed_model_load_and_inference_s': elapsed,
                    'peak_torch_allocated_bytes': torch.cuda.max_memory_allocated()},
        'validation': {'shape': [height, width], 'valid_pixel_count': int(mask.sum()),
                       'valid_fraction': float(mask.mean()),
                       'predicted_depth_percentiles_m': dict(zip(['p2','p50','p98'],
                           [float(x) for x in np.percentile(valid_depth, [2,50,98])])),
                       'inverse_png_max_abs_quantization_error_m': float(np.max(np.abs(decoded_depth[mask] - valid_depth))),
                       'predicted_intrinsics': camera.to_dict()},
        'preview': {'file': 'depth_preview.png', 'color_mapping': 'OpenCV TURBO, p2 near to p98 far, invalid black'},
        'limitations': ['Monocular predicted geometry, not measured ground truth or calibrated intrinsics',
                        'One frame only; no temporal motion, segmented object mesh, human mesh, retarget, or Isaac replay',
                        'This native module success does not establish other V2D modules support Blackwell'],
        'outputs': {p.name: {'bytes': p.stat().st_size, 'sha256': sha256(p)}
                    for p in sorted(output.iterdir()) if p.is_file()},
    }
    (output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'status': result['status'], 'output': str(output), 'runtime': result['runtime'],
                      'validation': result['validation']}, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v2d-root', type=Path, default=ROOT.parent / 'video_to_data')
    parser.add_argument('--output', type=Path, default=ROOT / 'data/v2d/rgb_first/S00_split2_label008/moge_frame000000_run01')
    parser.add_argument('--download-checkpoint-only', action='store_true')
    args = parser.parse_args()
    if args.download_checkpoint_only:
        prepare_checkpoint()
    else:
        run(args.v2d_root.resolve(), args.output.resolve())
