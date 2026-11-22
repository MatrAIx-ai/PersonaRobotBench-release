#!/usr/bin/env python3
"""Measure RGB human/robot landmarks against the reconstructed object surface.

This is an unsigned geometric distance audit, not a contact, collision or
manipulation-success metric. It changes no source poses or geometry.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation

from rgb_first_assemble import read_inputs, sha256


def summary(values):
    values = np.asarray(values)
    return {"min": float(values.min()), "median": float(np.median(values)),
            "p95": float(np.quantile(values, .95)), "max": float(values.max())}


def distances(mesh, points):
    """Exact closest triangle distances with bounded query memory."""
    import trimesh
    flat = np.asarray(points).reshape(-1, 3)
    output = []
    for start in range(0, len(flat), 256):
        _, dist, _ = trimesh.proximity.closest_point(mesh, flat[start:start + 256])
        output.append(dist)
    return np.concatenate(output).reshape(points.shape[:-1])


def main(args):
    import trimesh
    from robotic_grounding.retarget.data_logger import ManoSharpaData
    started = time.perf_counter()
    assembled = args.assembled.resolve()
    report_file = assembled / 'result.json'
    provenance_file = assembled / 'provenance.json'
    report = json.loads(report_file.read_text())
    provenance = json.loads(provenance_file.read_text())
    if report['status'] != 'PASS_ASSEMBLED_RGB_KINEMATIC_REPLAY_INPUT':
        raise ValueError('Assembly must have passed before this audit')
    source_hashes = dict(report['source_hashes'])
    source_hashes.update({str(report_file): sha256(report_file),
                          str(provenance_file): sha256(provenance_file)})
    for parquet in report['parquet_files']:
        source_hashes[parquet['path']] = parquet['sha256']
    for path, expected in source_hashes.items():
        if sha256(path) != expected:
            raise ValueError(f'Source artifact changed: {path}')
    inputs = read_inputs(Path(provenance['hand_retarget_report']).parent,
                         Path(provenance['object_tracking_report']).parent,
                         report['output_fps'])
    _, _, hands, poses, camera_rotation, _, output_t, _, _ = inputs
    data = ManoSharpaData.from_parquet(str(assembled / 'processed'))
    mesh_file = Path(data.object_mesh_paths[0])
    mesh = trimesh.load_mesh(mesh_file, process=False)
    source_hashes[str(mesh_file)] = sha256(mesh_file)
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise ValueError('Mesh is empty or nonfinite')
    raw_rotation = camera_rotation @ poses[:, :3, :3]
    raw_translation = poses[:, :3, 3] @ camera_rotation.T
    replay_rotation = Rotation.from_quat(np.asarray(data.object_body_wxyz)[:, 0],
                                        scalar_first=True).as_matrix()
    replay_translation = np.asarray(data.object_body_position)[:, 0]
    if len(replay_translation) != len(output_t):
        raise ValueError('Assembly output frame count changed')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    result = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'kind': 'unsigned_point_to_reconstructed_triangle_surface_distances',
        'status': 'MEASURED_NOT_CONTACT_VALIDATION', 'units': 'meters',
        'mesh_watertight': bool(mesh.is_watertight),
        'human_source_time_grid': 'original variable-rate timestamps',
        'robot_object_time_grid': f"assembled {report['output_fps']} Hz",
        'sample_id': report['sample_id'], 'user_id': report['user_id'],
        'source_video_sha256': report['source_video_sha256'],
        'source_hashes': source_hashes, 'audit_sha256': sha256(__file__),
        'hands': {},
        'limitations': [
            'Distances concern joint centers or fingertip sites, not skin or robot surfaces.',
            'Unsigned distances do not establish penetration, collision or stable contact.',
            'No adjustment was applied to human, robot or object poses to force contact.',
            'Monocular body and object scale/depth can disagree despite consistent camera axes.',
        ],
    }
    for side in ('right', 'left'):
        human = hands[f'{side}_source_keypoints_m']
        # Row-vector inverse rigid transform: (world - translation) @ rotation.
        human_local = np.einsum('tni,tij->tnj', human - raw_translation[:, None], raw_rotation)
        human_dist = distances(mesh, human_local)
        frame_names = getattr(data, f'{side}_robot_frame_names')
        tips = [frame_names.index(f'{side}_{finger}_tip_site')
                for finger in ('thumb', 'index', 'middle', 'ring', 'pinky')]
        robot_tips = np.asarray(getattr(data, f'robot_{side}_frames'))[:, tips, :3]
        robot_local = np.einsum('tni,tij->tnj', robot_tips - replay_translation[:, None], replay_rotation)
        robot_dist = distances(mesh, robot_local)
        if not np.isfinite(human_dist).all() or not np.isfinite(robot_dist).all():
            raise ValueError('Nonfinite triangle distances')
        np.savez_compressed(output / f'{side}_hand_object_distances.npz',
                            human21_distance_m=human_dist, robot5_tip_distance_m=robot_dist,
                            source_epoch_ns=hands['source_epoch_ns'],
                            output_times_seconds=output_t,
                            human_fingertip_indices=[4, 8, 12, 16, 20],
                            robot_fingertip_names=np.array([frame_names[i] for i in tips]))
        result['hands'][side] = {
            'human21_joint_minimum_per_frame': summary(human_dist.min(axis=1)),
            'human5_fingertip_minimum_per_frame': summary(human_dist[:, [4, 8, 12, 16, 20]].min(axis=1)),
            'robot5_fingertip_minimum_per_frame': summary(robot_dist.min(axis=1)),
            'human_wrist_per_frame': summary(human_dist[:, 0]),
        }
    for path, expected in source_hashes.items():
        if sha256(path) != expected:
            raise ValueError(f'Source changed during audit: {path}')
    result['elapsed_seconds'] = time.perf_counter() - started
    (output / 'hand_object_alignment.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: result[key] for key in ('status', 'hands', 'elapsed_seconds')}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assembled', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    main(parser.parse_args())
