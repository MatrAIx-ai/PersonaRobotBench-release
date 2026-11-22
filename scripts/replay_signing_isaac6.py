#!/usr/bin/env python3
"""Validate and replay a real hand-only RGB reconstruction in Isaac Sim 6.

The absence of manipulated objects is explicit. This does not serialize fake
MANO data, object meshes, object poses or contact/task-success annotations.
"""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from rgb_first_body import sha256
from rgb_source import fixed_rate_timing
from replay_v2d_isaac6 import replay_prepared


def prepare(args):
    source = args.motion.resolve()
    report_file = source / 'result.json'
    source_report = json.loads(report_file.read_text())
    if source_report['status'] != 'PASS_POSITION_IK_AND_URDF_FK':
        raise ValueError('Source retargeting did not pass')
    if (source / 'superseded.json').exists():
        raise ValueError('Rejected/superseded reconstruction')
    npz_file = source / source_report['output_file']
    if sha256(npz_file) != source_report['output_sha256']:
        raise ValueError('Robot motion hash mismatch')
    body = Path(source_report['body_source']) / 'result.json'
    if sha256(body) != source_report['source_result_sha256']:
        raise ValueError('Body reconstruction provenance hash mismatch')
    body_report = json.loads(body.read_text())
    motion = np.load(npz_file, allow_pickle=False)
    times = motion['timestamps_seconds']
    count = len(times)
    if count < 2 or not np.isfinite(times).all() or (np.diff(times) <= 0).any():
        raise ValueError('Invalid source presentation times')
    video = Path(body_report['source_video'])
    if sha256(video) != body_report['source_video_sha256']:
        raise ValueError('Original source video changed')
    probe = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=r_frame_rate,time_base', '-of', 'json', str(video)]))['streams'][0]
    # A CFR source can have alternating integer PTS increments. Permit only
    # the original container clock's quantization, not genuine VFR variation.
    fps, timing = fixed_rate_timing(times, probe['r_frame_rate'], probe['time_base'])
    if (np.diff(motion['source_frame_indices']) != 1).any():
        raise ValueError('Frame skipping requires an explicit resampling adapter')
    assets = args.v2d.resolve() / 'robotic_grounding/source/robotic_grounding/robotic_grounding/assets'
    arrays, urdfs = {}, {}
    for side in ('left', 'right'):
        urdf = assets / f'urdfs/sharpawave/{side}_sharpa_wave.urdf'
        if sha256(urdf) != source_report['hands'][side]['urdf_sha256']:
            raise ValueError('Original retargeting robot URDF changed')
        q = motion[f'{side}_qpos_xyzw']
        names = motion[f'{side}_finger_joint_names'].tolist()
        if q.shape != (count, 29) or not np.isfinite(q).all() or len(names) != 22:
            raise ValueError('Expected complete finite 22-joint robot hand')
        if not np.allclose(np.linalg.norm(q[:, 3:7], axis=1), 1, atol=1e-6):
            raise ValueError('Nonunit wrist orientations')
        link_names = source_report['hands'][side]['compared_urdf_links']
        frame_names = motion[f'{side}_frame_names'].tolist()
        frame_indices = [frame_names.index(name) for name in link_names]
        link_frames = motion[f'{side}_frames_wxyz'][:, frame_indices]
        arrays[side] = {'position': q[:, :3].astype(np.float32),
                        'quaternion': q[:, [6, 3, 4, 5]].astype(np.float32),
                        'joints': q[:, 7:].astype(np.float32), 'joint_names': names,
                        'link_names': link_names,
                        'link_positions': link_frames[:, :, :3],
                        'link_wxyz': link_frames[:, :, 3:]}
        urdfs[side] = urdf
    end = min(args.end_frame or count, count)
    report = {'status': 'RUNNING', 'engine': 'Isaac Sim 6',
              'replay_kind': 'kinematic_state_replay',
              'robot_embodiment': 'dual Sharpa Wave floating hands',
              'source_dataset': source_report['source_dataset'],
              'sample_id': source_report['sample_id'], 'user_id': source_report['user_id'],
              'semantic_action': source_report['semantic_action'],
              'timestamp_clock': source_report['timestamp_clock'],
              'resampling_applied': False,
              'timing_validation': timing,
              'objects': None, 'object_name': None,
              'object_stage': 'NOT_APPLICABLE_SIGNING', 'articulated_object': False,
              'physics_feasibility_evaluated': False, 'reconstruction_evaluated': False,
              'semantic_sign_correctness_evaluated': False,
              'source_files': [{'path': str(p), 'sha256': sha256(p)}
                               for p in (npz_file, report_file, body)],
              'urdfs': {k: {'path': str(p), 'sha256': sha256(p)} for k, p in urdfs.items()},
              'source_frames': count, 'requested_frames': end,
              'source_fps': fps, 'frames_written': 0,
              'limitations': ['RGB hand predictions and robot morphology differ from the original signer.',
                              'Lower body outside the source image is unobserved; no full-body robot replay.',
                              'No signing-recognition or personalized goal-state success evaluation has been run.',
                              'Camera depth, body size and per-frame intrinsics are estimated.']}
    return arrays, urdfs, report, assets


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--motion', type=Path, required=True)
    parser.add_argument('--v2d', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--end-frame', type=int)
    parser.add_argument('--scene-environment', type=Path,
                        help='Optional verified authored test environment; no physical signing success claim')
    parser.add_argument('--width', type=int, default=960)
    parser.add_argument('--height', type=int, default=720)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Use a fresh output directory')
    if min(args.width, args.height) < 16 or args.width % 2 or args.height % 2:
        parser.error('Video dimensions must be even and >= 16')
    if args.end_frame is not None and args.end_frame < 2:
        parser.error('At least two frames required')
    replay_prepared(args, *prepare(args))
