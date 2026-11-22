"""Body-normalized motion features from released recordings: AUTSL, WLASL, NTU RGB+D and Gait3D.

Signing reads final MHR joints from data/v2d/signing100 (monocular RGB predictions with video
timestamps); NTU reads the released 25-joint Kinect skeletons; Gait3D reads released per-frame SMPL
joints. Wrist positions are expressed in a per-frame body frame (origin: shoulder midpoint; x: subject
left, y: subject forward, z: up) and scaled by the recording's median shoulder width, the unit the
robot task uses. Depth is the weakest monocular axis, so wrist amplitude uses the frontal (x, z) plane
only. MHR reference joints come from the fixed skeleton order verified against the released wrist
keypoints in hand/robot_hands.npz. Gait uses leg length and has no timing: Gait3D has no source clock.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
JOINT = dict(pelvis=1, right_shoulder=39, right_elbow=40, right_wrist=41, left_shoulder=75, left_elbow=76, left_wrist=77)
RESAMPLE_HZ = 15.0
SMOOTH_FRAMES = 3
ACTIVE_SPEED = 0.25  # shoulder widths per second; declared stillness floor for the frontal plane


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def body_frame(joints):
    """Rotation rows (x left, y forward, z up) and origin per frame from measured joints."""
    right, left, pelvis = joints[:, JOINT['right_shoulder']], joints[:, JOINT['left_shoulder']], joints[:, JOINT['pelvis']]
    origin = 0.5 * (right + left)
    x = left - right
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    up = origin - pelvis
    up -= np.sum(up * x, axis=1, keepdims=True) * x
    z = up / np.linalg.norm(up, axis=1, keepdims=True)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1), origin


def to_body(points, rotation, origin, scale):
    return np.einsum('fij,fj->fi', rotation, points - origin) / scale


def resample(times, points, hz=RESAMPLE_HZ):
    grid = np.arange(times[0], times[-1] + 1e-9, 1.0 / hz)
    return grid, np.stack([np.interp(grid, times, points[:, k]) for k in range(points.shape[1])], axis=1)


def smooth(points, width=SMOOTH_FRAMES):
    if len(points) < width:
        return points
    kernel = np.ones(width) / width
    pad = width // 2
    padded = np.pad(points, ((pad, pad), (0, 0)), mode='edge')
    return np.stack([np.convolve(padded[:, k], kernel, mode='valid') for k in range(points.shape[1])], axis=1)


def wrist_features(times, wrist):
    """Features of one wrist track given in body frame, shoulder-width units, with times in seconds."""
    grid, track = resample(times, wrist)
    track = smooth(track)
    frontal = track[:, [0, 2]]
    steps = np.linalg.norm(np.diff(frontal, axis=0), axis=1)
    speed = steps * RESAMPLE_HZ
    active = speed > ACTIVE_SPEED
    return dict(frontal_path=float(steps.sum()), vertical_range=float(np.ptp(track[:, 2])), lateral_range=float(np.ptp(track[:, 0])),
                peak_height=float(track[:, 2].max()), active_seconds=float(active.sum() / RESAMPLE_HZ),
                peak_speed=float(np.percentile(speed, 95)) if len(speed) else 0.0, duration_s=float(grid[-1] - grid[0]))


def recording_features(path):
    data = np.load(path, allow_pickle=True)
    joints = data['final_mhr_joint_coords_replay_m'].astype(float)
    times = data['timestamps_seconds'].astype(float)
    if len(joints) < 8 or not np.isfinite(joints).all():
        raise ValueError('Too few finite frames')
    width = float(np.median(np.linalg.norm(joints[:, JOINT['right_shoulder']] - joints[:, JOINT['left_shoulder']], axis=1)))
    rotation, origin = body_frame(joints)
    out = dict(shoulder_width_m=width, frames=len(joints))
    for side in ('right', 'left'):
        out[side] = wrist_features(times, to_body(joints[:, JOINT[side + '_wrist']], rotation, origin, width))
    return out


NTU = dict(spine_base=0, neck=2, left_shoulder=4, left_wrist=6, right_shoulder=8, right_wrist=10)
NTU_HZ = 30.0  # Nominal Kinect rate: spatial features only depend on it through resampling
SMPL = dict(pelvis=0, left_hip=1, right_hip=2, left_knee=4, right_knee=5, left_ankle=7, right_ankle=8, neck=12, left_wrist=20, right_wrist=21)


def skeleton_features(positions):
    """Wrist features for one NTU recording; the released skeleton is metric in camera axes."""
    joints = np.asarray(positions, float)
    right, left = joints[:, NTU['right_shoulder']], joints[:, NTU['left_shoulder']]
    width = float(np.median(np.linalg.norm(right - left, axis=1)))
    origin = 0.5 * (right + left)
    x = left - right
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    up = origin - joints[:, NTU['spine_base']]
    up -= np.sum(up * x, axis=1, keepdims=True) * x
    z = up / np.linalg.norm(up, axis=1, keepdims=True)
    rotation = np.stack([x, np.cross(z, x), z], axis=1)
    times = np.arange(len(joints)) / NTU_HZ
    out = dict(shoulder_width_m=width, frames=len(joints))
    for side in ('right', 'left'):
        out[side] = wrist_features(times, to_body(joints[:, NTU[side + '_wrist']], rotation, origin, width))
    return out


def gait_features(joints):
    """Ankle excursion per leg in leg lengths from SMPL joints, in a pelvis-heading frame.

    A cycle count needs no clock. Vertical lift is measured against the pelvis, so camera tilt and
    route do not enter. Peak values use the 95th percentile because SMPL frames can be missing.
    """
    j = np.asarray(joints, float)
    leg = float(np.median(np.concatenate([np.linalg.norm(j[:, SMPL[f'{s}_hip']] - j[:, SMPL[f'{s}_knee']], axis=1) + np.linalg.norm(j[:, SMPL[f'{s}_knee']] - j[:, SMPL[f'{s}_ankle']], axis=1) for s in ('left', 'right')])))
    x = j[:, SMPL['left_hip']] - j[:, SMPL['right_hip']]
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    up = j[:, SMPL['neck']] - j[:, SMPL['pelvis']]
    up -= np.sum(up * x, axis=1, keepdims=True) * x
    z = up / np.linalg.norm(up, axis=1, keepdims=True)
    rotation = np.stack([x, np.cross(z, x), z], axis=1)
    out = dict(leg_length=leg, frames=len(j))
    for side in ('left', 'right'):
        ankle = np.einsum('fij,fj->fi', rotation, j[:, SMPL[f'{side}_ankle']] - j[:, SMPL['pelvis']]) / leg
        wrist = np.einsum('fij,fj->fi', rotation, j[:, SMPL[f'{side}_wrist']] - j[:, SMPL['pelvis']]) / leg
        thigh, shin = j[:, SMPL[f'{side}_hip']] - j[:, SMPL[f'{side}_knee']], j[:, SMPL[f'{side}_ankle']] - j[:, SMPL[f'{side}_knee']]
        knee = np.degrees(np.arccos(np.clip(np.sum(thigh * shin, axis=1) / np.linalg.norm(thigh, axis=1) / np.linalg.norm(shin, axis=1), -1, 1)))
        spread = lambda v: float(np.percentile(v, 95) - np.percentile(v, 5))
        out[side] = dict(forward_excursion=spread(ankle[:, 1]), vertical_excursion=spread(ankle[:, 2]), arm_excursion=spread(wrist[:, 1]), knee_range_deg=spread(knee))
    return out


def ntu_rows(gaps):
    sys.path.insert(0, str(ROOT))
    from persona_robot_bench.datasets.ntu120 import NTU120Dataset
    for s in json.loads((ROOT / 'manifests/ntu120.json').read_text())['samples']:
        path = ROOT / s['source_file']
        if not path.is_file():
            gaps.append(dict(dataset='ntu120', sample_id=s['sample_id'], missing=s['source_file']))
            continue
        try:
            parsed = NTU120Dataset.read_skeleton(path)
            positions = parsed['positions'] if isinstance(parsed, dict) else parsed[0]
            yield dict(dataset='ntu120', sample_id=s['sample_id'], user_id=str(s['user_id']), action=s['action'], source_sha256=sha(path), **skeleton_features(positions))
        except ValueError as e:
            gaps.append(dict(dataset='ntu120', sample_id=s['sample_id'], error=str(e)))


def gait_rows(gaps):
    for s in json.loads((ROOT / 'manifests/gait3d.json').read_text())['samples']:
        folder = (ROOT / s['source_file']).parent
        index = json.loads((folder / 'sequence_index.json').read_text())
        joints = []
        for f in index['frames']:
            path = folder / f['file']
            if path.is_file():
                # Authorized numpy records written by the dataset owner; only the 24 SMPL joints are read.
                joints.append(np.load(path, allow_pickle=True)['results'][0]['j3d_smpl24'])
        if len(joints) < 12:
            gaps.append(dict(dataset='gait3d', sample_id=s['sample_id'], usable_frames=len(joints)))
            continue
        yield dict(dataset='gait3d', sample_id=s['sample_id'], user_id=str(s['user_id']), action=s['action'], source_sha256=sha(folder / 'sequence_index.json'), camera=index['camera_video_id'], **gait_features(joints))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    rows, gaps = [], []
    for dataset in ('autsl', 'wlasl'):
        manifest = json.loads((ROOT / 'manifests' / f'{dataset}.json').read_text())
        for s in manifest['samples']:
            path = ROOT / 'data/v2d/signing100' / dataset / s['sample_id'] / 'attempt01/hand/robot_hands.npz'
            if not path.is_file():
                gaps.append(dict(dataset=dataset, sample_id=s['sample_id'], missing=str(path.relative_to(ROOT))))
                continue
            try:
                rows.append(dict(dataset=dataset, sample_id=s['sample_id'], user_id=str(s['user_id']), action=s['action'], source_sha256=sha(path), **recording_features(path)))
            except ValueError as e:
                gaps.append(dict(dataset=dataset, sample_id=s['sample_id'], error=str(e)))
    rows += list(ntu_rows(gaps)) + list(gait_rows(gaps))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(schema='v2d_source_motion_features.v1', extractor_sha256=sha(__file__), resample_hz=RESAMPLE_HZ,
                                     smooth_frames=SMOOTH_FRAMES, active_speed=ACTIVE_SPEED, units='shoulder widths, seconds',
                                     frame='body: x left, y forward, z up; origin shoulder midpoint', rows=rows, gaps=gaps), indent=1))
    print(len(rows), 'recordings;', len(gaps), 'gaps')


if __name__ == '__main__':
    main()
