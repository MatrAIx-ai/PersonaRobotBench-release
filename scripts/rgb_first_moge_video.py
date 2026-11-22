#!/usr/bin/env python3
"""Run MoGe depth/intrinsics for one manifest-prepared RGB clip.

No body/object meshes or robot replay are produced by this stage. Calls the
unmodified external V2D video_to_depth function and reuses its loaded model.
Large pointmaps/normals are intentionally not saved for every video frame.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import subprocess
import time

from rgb_first_moge import ROOT, sha256
from rgb_source import timestamp_row


def run(v2d_root: Path, output: Path, source_dir: Path | None = None) -> dict:
    import numpy as np
    from PIL import Image
    import torch
    from v2d.common.datatypes import CameraIntrinsics, DepthImage

    if output.exists():
        raise FileExistsError(f'Existing output preserved; select a fresh attempt directory: {output}')
    source_dir = source_dir or ROOT / 'data/v2d/rgb_first/S00_split2_label008'
    provenance = json.loads((source_dir / 'selected_cameras_1.json').read_text())
    view = provenance['views'][0]
    video = ROOT / view['video_file']
    if sha256(video) != view['video_sha256']:
        raise ValueError('Prepared source video checksum mismatch')
    count = view['source_frame_range_half_open'][1] - view['source_frame_range_half_open'][0]
    checkpoint = json.loads((ROOT / 'data/v2d/rgb_first/moge_checkpoint.json').read_text())
    weights = Path(checkpoint['cached_path'])
    if not weights.is_file() or weights.stat().st_size != checkpoint['size']:
        raise ValueError('Missing or incorrectly sized official checkpoint')
    module_path = v2d_root / 'reconstruction/modules/v2d_moge/lib/video_to_depth.py'
    spec = importlib.util.spec_from_file_location('external_v2d_moge_video_to_depth', module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    output.mkdir(parents=True)
    started = datetime.now(timezone.utc).isoformat()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    tick = time.perf_counter()
    module.video_to_depth(
        video_path=str(video), depth_folder=str(output / 'depth'),
        intrinsics_folder=str(output / 'intrinsics'), weights_path=str(weights),
        batch_size=1, mask_folder=str(output / 'masks'),
    )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - tick
    expected = {f'{i:06d}' for i in range(count)}
    for directory, suffix in (('depth', '.png'), ('intrinsics', '.json'), ('masks', '.png')):
        actual = {p.stem for p in (output / directory).glob('*' + suffix)}
        if actual != expected:
            raise ValueError(f'Incomplete or unexpected frame coverage in {directory}')
    rows = []
    source_times = np.load(ROOT / view['selected_timestamps_file'], allow_pickle=False)
    for index in range(count):
        name = f'{index:06d}'
        depth = DepthImage.load(str(output / 'depth' / (name + '.png'))).depth
        mask = np.asarray(Image.open(output / 'masks' / (name + '.png'))) > 0
        camera = CameraIntrinsics.load(str(output / 'intrinsics' / (name + '.json')))
        shape = (camera.height, camera.width)
        if depth.shape != shape or mask.shape != shape or min(camera.fx, camera.fy) <= 0:
            raise ValueError(f'Invalid dimensions/intrinsics at frame {index}')
        valid = depth[mask]
        if not len(valid) or not np.isfinite(valid).all() or not (valid > 0).all():
            raise ValueError(f'Invalid positive depth under predicted mask at frame {index}')
        rows.append({
            'local_frame_zero_based': index,
            'original_source_frame_zero_based': int(source_times['source_frame_index'][index]),
            **timestamp_row(source_times, index),
            'predicted_valid_fraction': float(mask.mean()),
            'predicted_depth_p2_p50_p98_m': [float(x) for x in np.percentile(valid, [2, 50, 98])],
            'predicted_intrinsics': camera.to_dict(),
        })
    result = {
        'status': 'PASS_CLIP_DEPTH_AND_INTRINSICS_ONLY', 'started_at_utc': started,
        'source_dataset': provenance.get('source_dataset', 'ActionSense'),
        'timestamp_clock': provenance.get('timestamp_clock', 'unix_epoch'),
        'sample_id': provenance['sample_id'], 'user_id': provenance['user_id'],
        'action': provenance['action'], 'camera_id': view['camera_id'],
        'source_video_sha256': view['video_sha256'], 'source_video_file': str(video),
        'v2d_module': str(module_path), 'v2d_module_sha256': sha256(module_path),
        'v2d_commit': subprocess.run(['git', '-C', str(v2d_root), 'rev-parse', 'HEAD'],
                                     text=True, capture_output=True, check=True).stdout.strip(),
        'model': checkpoint, 'frames': rows,
        'runtime': {'torch': torch.__version__, 'cuda_build': torch.version.cuda,
                    'gpu': torch.cuda.get_device_name(), 'compute_capability': list(torch.cuda.get_device_capability()),
                    'elapsed_model_load_and_inference_s': elapsed,
                    'peak_torch_allocated_bytes': torch.cuda.max_memory_allocated(), 'batch_size': 1},
        'output_bytes': sum(p.stat().st_size for p in output.rglob('*') if p.is_file()),
        'limitations': ['Monocular predicted depth and intrinsics only, not calibrated ground truth',
                        'No body/hand mesh, object mesh/tracking, robot retarget, or Isaac replay',
                        'Per-frame intrinsics are raw predictions; camera-parameter temporal consistency not enforced',
                        'Full reconstruction one-sample gate remains incomplete'],
    }
    (output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'status': result['status'], 'frame_count': len(rows),
                      'output': str(output), 'runtime': result['runtime']}, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v2d-root', type=Path, default=ROOT.parent / 'video_to_data')
    parser.add_argument('--output', type=Path, default=ROOT / 'data/v2d/rgb_first/S00_split2_label008/moge_clip_run01')
    parser.add_argument('--source', type=Path)
    args = parser.parse_args()
    run(args.v2d_root.resolve(), args.output.resolve(), args.source.resolve() if args.source else None)
