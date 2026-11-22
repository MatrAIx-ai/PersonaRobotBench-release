#!/usr/bin/env python3
"""Source-bound, object-free Xsens/Manus -> estimated C01 -> Sharpa diagnostic.

Raw observations stay immutable. Native clocks are interpolated to the exact
released camera epochs, never a nominal playback clock. Registration is an
estimated SE(3) with held-out checks, not released camera calibration. No object,
scene, contact, occlusion confidence, or human fingertip endpoint is invented.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from actionsense_repair_motion import (artifact, verified, hand_fk, native_finger_fit,
    smooth_bounded, smooth_rotations, continuity, DEFAULT_GATES)
from rgb_source import timestamp_ns

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT.parent / 'video_to_data/robotic_grounding/source/robotic_grounding/robotic_grounding/assets'
# Same approximate segment-origin/anatomical-landmark correspondences as the
# earlier single-sample estimate. Their morphology mismatch remains in residuals.
PAIRS = [('Right Upper Arm', 'right_shoulder'), ('Right Forearm', 'right_elbow'),
         ('Right Hand', 'right_wrist'), ('Left Upper Arm', 'left_shoulder'),
         ('Left Forearm', 'left_elbow'), ('Left Hand', 'left_wrist'),
         ('Right Upper Leg', 'right_hip'), ('Left Upper Leg', 'left_hip')]
REGISTRATION_GATES = {'minimum_correspondences_per_frame': 6,
    'minimum_covered_frame_fraction': .9, 'minimum_heldout_points': 20,
    'heldout_median_m': .10, 'heldout_p95_m': .20, 'heldout_reprojection_p95_px': 80.,
    'scope': 'Predeclared engineering consistency limits for estimated registration; not calibration or task success.'}


def strictly_increasing(t):
    t = np.asarray(t, float)
    if t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError('Invalid strictly increasing clock')
    return t


def resample_native(native, camera_ns):
    camera_ns = np.asarray(camera_ns, np.int64)
    origin = int(camera_ns[0] // 10**9)
    target = strictly_increasing((camera_ns - origin * 10**9) / 1e9)
    output = {}
    for key in ('segment_positions_cm', 'segment_orientations_wxyz'):
        source = strictly_increasing(native[key + '_epoch_s'] - origin)
        value = np.asarray(native[key], float)
        if len(value) != len(source) or not np.isfinite(value).all():
            raise ValueError('Malformed native values')
        if target[0] < source[0] or target[-1] > source[-1]:
            raise ValueError('Camera epochs exceed native observations; extrapolation prohibited')
        if key == 'segment_positions_cm':
            if value.shape[1:] != (63, 3): raise ValueError('Expected original 63 positions')
            out = np.column_stack([np.interp(target, source, v) for v in value.reshape(len(value), -1).T])
            output['positions_m'] = out.reshape(len(target), 63, 3) / 100.
        else:
            if value.shape[1:] != (63, 4) or not np.allclose(np.linalg.norm(value, axis=-1), 1, atol=1e-4):
                raise ValueError('Expected unit native wxyz orientations')
            output['orientations_wxyz'] = np.stack([
                Slerp(source, Rotation.from_quat(value[:, i], scalar_first=True))(target).as_quat(scalar_first=True)
                for i in range(63)], axis=1)
    return output


def rigid_fit(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3 or len(a) < 3:
        raise ValueError('Invalid registration point pairs')
    singular = np.linalg.svd(a - a.mean(0), compute_uv=False)
    if singular[1] < 1e-6: raise ValueError('Collinear/degenerate registration source')
    r, _ = Rotation.align_vectors(b - b.mean(0), a - a.mean(0))
    return r, b.mean(0) - r.apply(a.mean(0))


def estimate_registration(points, targets, image_points, intrinsics, eligible):
    n = len(points)
    eligible = np.asarray(eligible, bool)
    if eligible.shape != points.shape[:2] or points.shape != targets.shape:
        raise ValueError('Malformed registration eligibility')
    usable = eligible.sum(1) >= REGISTRATION_GATES['minimum_correspondences_per_frame']
    valid = eligible & usable[:, None]
    heldout = np.arange(n) % 5 == 0
    train = valid & ~heldout[:, None]
    test = valid & heldout[:, None]
    if train.sum() < 3 or test.sum() < 3:
        raise ValueError('Insufficient separate training/held-out observations')
    r, t = rigid_fit(points[train], targets[train])
    fitted = (points.reshape(-1, 3) @ r.as_matrix().T + t).reshape(points.shape)
    error = np.linalg.norm(fitted - targets, axis=-1)
    projected = np.einsum('fij,fkj->fki', intrinsics, fitted)
    positive = projected[..., 2] > 0
    uv = projected[..., :2] / np.where(positive, projected[..., 2], np.nan)[..., None]
    reprojection = np.linalg.norm(uv - image_points, axis=-1)
    metrics = {'heldout_median_m': float(np.median(error[test])),
        'heldout_p95_m': float(np.percentile(error[test], 95)),
        'heldout_reprojection_p95_px': float(np.percentile(reprojection[test], 95)) if positive[test].all() else None,
        'covered_frame_fraction': float(usable.mean()), 'heldout_points': int(test.sum()),
        'train_points': int(train.sum()), 'all_eligible_max_m': float(error[valid].max())}
    passed = (metrics['covered_frame_fraction'] >= REGISTRATION_GATES['minimum_covered_frame_fraction']
        and metrics['heldout_points'] >= REGISTRATION_GATES['minimum_heldout_points']
        and metrics['heldout_median_m'] <= REGISTRATION_GATES['heldout_median_m']
        and metrics['heldout_p95_m'] <= REGISTRATION_GATES['heldout_p95_m']
        and metrics['heldout_reprojection_p95_px'] is not None
        and metrics['heldout_reprojection_p95_px'] <= REGISTRATION_GATES['heldout_reprojection_p95_px'])
    report = {'status': 'PASS_ESTIMATED_REGISTRATION_DIAGNOSTIC' if passed else 'FAIL_ESTIMATED_REGISTRATION_GATE',
        'rotation_native_to_camera': r.as_matrix().tolist(), 'translation_native_to_camera_m': t.tolist(),
        'scale': 1., 'calibrated': False, 'time_offset_fitted': False,
        'fit_frames': np.flatnonzero(~heldout & usable).tolist(), 'heldout_frames': np.flatnonzero(heldout & usable).tolist(),
        'gates': REGISTRATION_GATES, 'metrics': metrics,
        'eligibility_note': 'Positive predicted depth and image bounds only; occlusion is unknown, not an observed visibility label.',
        'correspondence_note': 'Xsens segment origins approximate MHR anatomical landmarks; morphology/model error remains in residuals.'}
    return r, t, report, error, reprojection


def native_chains(names, side):
    cap = side.title()
    chains = [[f'{cap} First Metacarpal', f'{cap} First Proximal Phalange', f'{cap} First Distal Phalange']]
    for finger in ('Second', 'Third', 'Fourth', 'Fifth'):
        chains.append([f'{cap} {finger} Proximal Phalange', f'{cap} {finger} Middle Phalange', f'{cap} {finger} Distal Phalange'])
    if len(names) != 63 or len(set(names)) != 63: raise ValueError('Need actual unique native segment labels')
    return [[names.index(x) for x in chain] for chain in chains]


def axis_diagnostics(positions, rotations, chains, side):
    errors = []
    axis = [0., 1. if side == 'left' else -1., 0.]
    for chain in chains:
        for i, j in zip(chain[:-1], chain[1:]):
            delta = positions[:, j] - positions[:, i]
            norm = np.linalg.norm(delta, axis=-1)
            if np.any(norm < 1e-8): raise ValueError('Collapsed native phalanx segment')
            observed = delta / norm[:, None]
            predicted = rotations[i].apply(axis)
            errors.append(np.degrees(np.arccos(np.clip(np.sum(observed * predicted, axis=-1), -1., 1.))))
    errors = np.stack(errors, axis=1)
    return {'maximum_axis_error_deg': float(errors.max()), 'p95_axis_error_deg': float(np.percentile(errors, 95)),
        'axis': axis, 'terminal_endpoint_available': False,
        'terminal_direction_scope': 'Same local axis as verified proximal segment convention; estimated distal direction, not measured fingertip position.'}


def fit_hand(side, names, positions, rotations, times, urdf):
    tree = ET.parse(urdf).getroot()
    joints = [j for j in tree.findall('joint') if j.attrib['type'] == 'revolute']
    joint_names = [j.attrib['name'] for j in joints]
    lower = np.array([float(j.find('limit').attrib['lower']) for j in joints])
    upper = np.array([float(j.find('limit').attrib['upper']) for j in joints])
    q0 = np.clip(np.zeros(len(joints)), lower + 1e-8, upper - 1e-8)
    neutral = np.r_[np.zeros(3), [0., 0., 0., 1.], q0][None]
    links, neutral_p, _ = hand_fk(urdf, neutral, joint_names)
    sid = names.index(side.title() + ' Hand')
    chains = native_chains(names, side)
    axis = axis_diagnostics(positions, rotations, chains, side)
    if axis['maximum_axis_error_deg'] > 2.:
        raise ValueError('Native local phalanx axis fails fixed 2-degree convention check')
    # Explicit morphology convention, freshly estimated from this clip's four
    # proximal finger bases. Anchor palm position at the actual native hand origin.
    # No prior video/robot pose, fingertip, or unobserved translation is supplied.
    native_local = np.stack([rotations[sid].inv().apply(positions[:, c[0]] - positions[:, sid])
                             for c in chains[1:]], axis=1)
    target = np.median(native_local, axis=0)
    robot = np.stack([neutral_p[0, links.index(side + '_' + finger + '_PP')]
                       for finger in ('index', 'middle', 'ring', 'pinky')])
    source_direction = robot / np.linalg.norm(robot, axis=-1, keepdims=True)
    target_direction = target / np.linalg.norm(target, axis=-1, keepdims=True)
    offset, _ = Rotation.align_vectors(target_direction, source_direction)
    raw_root_rotation = rotations[sid] * offset
    root_quat, rotation_diag = smooth_rotations(raw_root_rotation.as_quat(),
        np.deg2rad(DEFAULT_GATES['palm_step_deg']), acceleration_weight=1., jerk_weight=.5)
    raw_fingers, lower, upper, fits = native_finger_fit(urdf, joint_names, positions, rotations,
        raw_root_rotation, chains, q0)
    # Tighten numerical solver bounds rather than weakening the exact original
    # URDF check or clipping solved frames. ADMM tolerance is 1e-7 radians.
    fingers, finger_diag = smooth_bounded(raw_fingers, lower + 1e-6, upper - 1e-6,
        np.deg2rad(DEFAULT_GATES['finger_step_deg']))
    finger_diag['numerical_interior_margin_rad'] = 1e-6
    # Root translation is an exact registered/interpolated sensor hand origin;
    # do not smooth away source action displacement or fit to RGB wrist positions.
    q = np.column_stack([positions[:, sid], root_quat, fingers])
    links, p, quat = hand_fk(urdf, q, joint_names)
    original_q = np.column_stack([positions[:, sid], raw_root_rotation.as_quat(), raw_fingers])
    checked_continuity = continuity(q, times)
    if (checked_continuity['palm_step_deg_max'] > DEFAULT_GATES['palm_step_deg'] + 1e-4
            or checked_continuity['finger_step_deg_max'] > DEFAULT_GATES['finger_step_deg'] + 1e-4):
        raise ValueError('Original continuity gates failed')
    arrays = {side + '_qpos_xyzw': q, side + '_raw_native_fit_qpos_xyzw': original_q,
        side + '_finger_joint_names': np.asarray(joint_names), side + '_link_names': np.asarray(links),
        side + '_positions_m': p, side + '_quaternions_wxyz': quat,
        side + '_native_direction_fit_joints_rad': raw_fingers}
    diagnostic = {'status': 'DERIVED_ROBOT_DIAGNOSTIC', 'axis_check': axis,
        'sensor_to_robot_rotation_xyzw': offset.as_quat().tolist(), 'sensor_to_robot_translation_m': [0., 0., 0.],
        'palm_convention': 'Per-clip constant direction alignment of original URDF neutral finger bases to native hand-frame proximal origins; native hand origin anchored exactly. Not factory calibration.',
        'root_position_deviation_from_registered_sensor_m': float(np.max(np.linalg.norm(p[:, 0] - positions[:, sid], axis=-1))),
        'raw_fit_continuity': continuity(original_q, times), 'derived_continuity': checked_continuity,
        'palm_regularization': rotation_diag, 'finger_regularization': finger_diag, 'native_direction_ik': fits,
        'finger_direction_median_error_deg': float(np.median([x['median_direction_error_deg'] for x in fits])),
        'finger_direction_max_error_deg': float(max(x['max_direction_error_deg'] for x in fits))}
    return arrays, diagnostic


def run(source, native_evidence, body_result, output, assets=ASSETS):
    tick = time.monotonic()
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists(): raise FileExistsError('Use a new output directory; originals remain frozen')
    descriptor_path = source / 'selected_cameras_1.json'
    descriptor = json.loads(descriptor_path.read_text())
    native_report = json.loads(Path(native_evidence).read_text())
    body = json.loads(Path(body_result).read_text())
    if descriptor.get('status') != 'PASS_PREPARED_EXACT_RELEASED_C01_INTERVAL' or descriptor.get('timestamp_clock') != 'unix_epoch':
        raise ValueError('Need verified exact ActionSense camera interval')
    if native_report.get('status') != 'ACQUIRED_NATIVE_INTERVAL_RELIABILITY_UNVERIFIED' or body.get('status') != 'PASS_RGB_BODY_HANDS_ONLY':
        raise ValueError('Native extraction/body stage did not pass')
    for key in ('sample_id', 'user_id', 'action'):
        if not descriptor[key] == native_report[key] == body[key]: raise ValueError('Cross-source identity/action mismatch: ' + key)
    view = descriptor['views'][0]
    if len(descriptor['views']) != 1 or view['camera_id'] != 'C01' or body['camera_id'] != 'C01':
        raise ValueError('Expected one exact C01 source')
    video = verified({'path': view['video_file'], 'sha256': view['video_sha256']})
    if body['source_video_sha256'] != view['video_sha256'] or Path(body['source_video']).resolve() != video:
        raise ValueError('Body result bound to a different source video')
    if body['source_descriptor_sha256'] != artifact(descriptor_path)['sha256']:
        raise ValueError('Body descriptor binding differs')
    timestamp_file = verified({'path': view['selected_timestamps_file'], 'sha256': view['selected_timestamps_sha256']})
    with np.load(timestamp_file, allow_pickle=False) as z:
        camera_ns = z['source_epoch_seconds'].astype(np.int64) * 10**9 + z['source_nanoseconds'].astype(np.int64)
        frame_ids = z['source_frame_index'].copy()
    if len(body['frames']) != len(camera_ns): raise ValueError('Need complete one-to-one body frame coverage')
    frames, points, uv, K = [], [], [], []
    for i, row in enumerate(body['frames']):
        p = Path(body_result).resolve().parent / row['frame_file']
        if p.resolve().parent != Path(body_result).resolve().parent / 'frames': raise ValueError('Unexpected body frame path')
        verified({'path': str(p), 'sha256': row['sha256']})
        with np.load(p, allow_pickle=False) as z:
            if row['local_frame_zero_based'] != i or timestamp_ns(z) != camera_ns[i] or int(z['source_frame_index']) != frame_ids[i]:
                raise ValueError('Body frame identity/time differs')
            points.append(z['keypoints_camera_m'].copy()); uv.append(z['pred_keypoints_2d'].copy()); K.append(z['camera_intrinsics'].copy())
        frames.append(artifact(p))
    points, uv, K = np.asarray(points), np.asarray(uv), np.asarray(K)
    if points.shape != (len(camera_ns), 70, 3) or uv.shape != (len(camera_ns), 70, 2) or K.shape != (len(camera_ns), 3, 3):
        raise ValueError('Malformed camera prediction shapes')
    if not all(np.isfinite(x).all() for x in (points, uv, K)): raise ValueError('Nonfinite prediction')
    native_file = verified(native_report['output'])
    with np.load(native_file, allow_pickle=False) as z:
        native = {k: z[k].copy() for k in z.files}
    names = native['segment_names'].tolist()
    sampled = resample_native(native, camera_ns)
    mhr_names = [x.replace('-', '_') for x in body['keypoint_names']]
    source_indices = [names.index(a) for a, _ in PAIRS]
    image_indices = [mhr_names.index(b) for _, b in PAIRS]
    width, height = view['video_probe']['width'], view['video_probe']['height']
    in_image = (uv[..., 0] >= 0) & (uv[..., 0] < width) & (uv[..., 1] >= 0) & (uv[..., 1] < height) & (points[..., 2] > 0)
    r, t, registration, errors, reprojection = estimate_registration(sampled['positions_m'][:, source_indices],
        points[:, image_indices], uv[:, image_indices], K, in_image[:, image_indices])
    transformed = (sampled['positions_m'].reshape(-1, 3) @ r.as_matrix().T + t).reshape(-1, 63, 3)
    rotations = [r * Rotation.from_quat(sampled['orientations_wxyz'][:, i], scalar_first=True) for i in range(63)]
    times = (camera_ns - camera_ns[0]) / 1e9
    arrays = {'source_camera_epoch_ns': camera_ns, 'source_frame_indices': frame_ids, 'timestamps_seconds': times,
        'nominal_playback_times_seconds': np.arange(len(times)) / 22., 'segment_names': np.asarray(names),
        'native_sampled_positions_m': sampled['positions_m'], 'native_sampled_orientations_wxyz': sampled['orientations_wxyz'],
        'native_segment_positions_camera_m': transformed,
        'native_segment_orientations_camera_wxyz': np.stack([x.as_quat(scalar_first=True) for x in rotations], axis=1),
        'source_keypoints_camera_m': points, 'source_keypoints_image_px': uv, 'target_inside_image': in_image,
        'predicted_intrinsics': K, 'registration_point_error_m': errors, 'registration_point_reprojection_error_px': reprojection}
    hands, urdfs = {}, {}
    for side in ('left', 'right'):
        urdf = assets / 'urdfs/sharpawave' / (side + '_sharpa_wave.urdf')
        urdfs[side] = artifact(urdf)
        try:
            out, diag = fit_hand(side, names, transformed, rotations, times, urdf)
            arrays.update(out); hands[side] = diag
        except (ValueError, RuntimeError) as exc:
            hands[side] = {'status': 'FAIL_HAND_DIAGNOSTIC', 'reason': str(exc)}
    output.mkdir(parents=True)
    motion = output / 'native_camera_hands.npz'
    np.savez_compressed(motion, **arrays)
    snapshot = output / 'adapter_snapshot.py'; snapshot.write_bytes(Path(__file__).read_bytes())
    refs = [artifact(descriptor_path), artifact(native_evidence), artifact(native_file), artifact(timestamp_file),
            artifact(video), artifact(body_result), artifact(snapshot), artifact(Path(__file__).with_name('actionsense_repair_motion.py'))]
    report = {'schema_version': 1, 'status': 'PARTIAL_ESTIMATED_CAMERA_AND_OBJECT_FREE_HANDS',
        'dataset': 'ActionSense', **{k: descriptor[k] for k in ('sample_id', 'user_id', 'action')},
        'created_utc': datetime.now(timezone.utc).isoformat(), 'frames': len(times), 'source_artifacts': refs,
        'body_prediction_frames': frames, 'motion': artifact(motion), 'urdfs': urdfs,
        'native_registration': registration, 'registration_correspondences': PAIRS, 'hands': hands,
        'explicit_persona': native_report['explicit_persona'], 'persona_evidence': native_report['persona_evidence'],
        'temporary_condition': native_report['temporary_condition'],
        'raw_native_hand_diagnostics': native_report['hand_numerical_diagnostics'],
        'raw_native_observations': artifact(native_file), 'native_observation_values_modified': False,
        'resampling': {'method': 'linear native positions and quaternion SLERP on each stream own clock, at exact released C01 epochs',
            'sensor_extrapolation': False, 'frame_count_unchanged': True, 'time_offset_fitted': False,
            'source_clock': 'Unix epoch', 'nominal_clock_used_for_sensor_queries': False,
            'maximum_source_vs_nominal_playback_error_s': float(np.max(abs(times - arrays['nominal_playback_times_seconds'])))},
        'continuity_gates': DEFAULT_GATES, 'occlusion_visibility': 'UNKNOWN', 'physical_interaction_success': 'NOT_EVALUATED',
        'task_object': 'NOT_RECONSTRUCTED', 'source_scene': 'NOT_PROCESSED', 'humanoid': 'NOT_RETARGETED',
        'elapsed_seconds': time.monotonic() - tick,
        'limitations': ['Estimated native-to-camera registration is independently fitted for this clip; not released calibration.',
            'The held-out interleaved frames belong to the same correlated clip; this is an engineering consistency check, not generalization performance.',
            'Image-bound eligibility is not occlusion confidence; SAM3D camera landmarks and MoGe intrinsics are predictions.',
            'All raw 63 native segments remain hash-bound, including constant/jumping hand channels; no distal fingertip endpoints are invented.',
            'Native orientations drive palm motion through an explicitly estimated robot morphology convention; no prior sample pose is reused.',
            'Robot finger fitting and bounded regularization are derived estimates; deviation and original sensor anomalies remain reported.',
            'No object, mask, knife anchor, object attachment, environment, grasp or physical task success is supplied.']}
    for ref in refs[:-2]: verified(ref)
    evidence = output / 'registration_evidence.json'; evidence.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--native-evidence', type=Path, required=True)
    parser.add_argument('--body-result', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.source, args.native_evidence, args.body_result, args.output)
    print(json.dumps({'status': result['status'], 'registration': result['native_registration'],
        'hand_status': {s: d['status'] for s, d in result['hands'].items()}, 'elapsed_seconds': result['elapsed_seconds']}, indent=2))
