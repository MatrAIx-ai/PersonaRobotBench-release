#!/usr/bin/env python3
"""Assemble verified RGB hand retarget and real object tracking for Isaac replay.

The output is kinematic replay data. Actual source times are resampled explicitly;
MHR predictions are never mislabeled as MANO parameters, and no object fallback
is generated if reconstruction/tracking is absent or fails its own validation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def checked_file(directory, report, field):
    path = (directory / report[f'{field}_file']).resolve()
    expected = report[f'{field}_sha256']
    if not isinstance(expected, str) or len(expected) != 64 or sha256(path) != expected:
        raise ValueError(f'{field} content hash does not match its validated report')
    return path


def array(value, shape, name):
    result = np.asarray(value, dtype=np.float64)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f'{name} must have finite shape {shape}, got {result.shape}')
    return result


def check_rotations(rotations):
    error = float(np.abs(np.swapaxes(rotations, -1, -2) @ rotations - np.eye(3)).max())
    det_error = float(np.abs(np.linalg.det(rotations) - 1).max())
    if not np.isfinite([error, det_error]).all() or error > 1e-4 or det_error > 1e-4:
        raise ValueError('Input object/camera transform is not a proper rotation')


def time_grid(epoch_ns, fps):
    timestamps = np.asarray(epoch_ns)
    if timestamps.dtype.kind not in 'iu' or timestamps.ndim != 1 or len(timestamps) < 2:
        raise ValueError('Need at least two original integer source nanosecond timestamps')
    if (np.diff(timestamps) <= 0).any() or not np.isfinite(fps) or fps <= 0:
        raise ValueError('Strictly increasing source timestamps and positive FPS required')
    source_t = (timestamps - timestamps[0]).astype(np.float64) / 1e9
    output_t = np.arange(int(np.floor(source_t[-1] * fps + 1e-9)) + 1) / fps
    if len(output_t) < 2 or output_t[-1] > source_t[-1] + 1e-10:
        raise ValueError('Requested grid has insufficient frames or extrapolates source time')
    return source_t, output_t


def interp(values, source_t, target_t):
    values = np.asarray(values, dtype=np.float64)
    flat = values.reshape(len(source_t), -1)
    result = np.column_stack([np.interp(target_t, source_t, column) for column in flat.T])
    return result.reshape((len(target_t), *values.shape[1:]))


def read_inputs(hands_dir, object_dir, fps):
    hands_report_file = hands_dir / 'result.json'
    object_report_file = object_dir / 'tracking_result.json'
    hands = json.loads(hands_report_file.read_text())
    obj = json.loads(object_report_file.read_text())
    if hands.get('status') != 'PASS_POSITION_IK_AND_URDF_FK' or (hands_dir / 'superseded.json').exists():
        raise ValueError('Hand retarget is incomplete, failed, or superseded')
    if not hands.get('position_objective', '').startswith('Cartesian'):
        raise ValueError('Require the validated Cartesian-position adapter')
    if obj.get('status') != 'PASS_OBJECT_POSE_TRACKING':
        raise ValueError('Object tracking has not passed; no placeholder is permitted')
    if obj.get('pose_convention') != 'object_to_camera' or obj.get('mesh_units') != 'm':
        raise ValueError('Require metric object geometry and explicit object-to-camera poses')
    if obj.get('source_video_sha256') != hands['source_video_sha256']:
        raise ValueError('Human and object predictions do not refer to the same RGB video')
    hand_file = (hands_dir / hands['output_file']).resolve()
    if sha256(hand_file) != hands['output_sha256']:
        raise ValueError('Retargeted hand file changed after validation')
    paths = {key: checked_file(object_dir, obj, key) for key in ('mesh', 'poses', 'timestamps')}
    with np.load(hand_file, allow_pickle=False) as loaded:
        hand_arrays = {key: loaded[key] for key in loaded.files}
    with np.load(paths['timestamps'], allow_pickle=False) as times:
        for key in ('source_epoch_ns', 'local_frame_indices', 'source_frame_indices'):
            if times[key].dtype.kind not in 'iu' or not np.array_equal(times[key], hand_arrays[key]):
                raise ValueError(f'Body and object source correspondence mismatch: {key}')
    n = len(hand_arrays['source_epoch_ns'])
    if n != hands['frame_count']:
        raise ValueError('Hand frame count does not match source report')
    poses_loaded = np.load(paths['poses'], allow_pickle=False)
    if isinstance(poses_loaded, np.lib.npyio.NpzFile):
        with poses_loaded:
            object_poses = poses_loaded['Object_to_camera'].copy()
    else:
        object_poses = poses_loaded
    object_poses = array(object_poses, (n, 4, 4), 'Object_to_camera')
    if not np.allclose(object_poses[:, 3], [0, 0, 0, 1], atol=1e-6, rtol=0):
        raise ValueError('Invalid homogeneous object transform bottom row')
    check_rotations(object_poses[:, :3, :3])
    transform = array(hand_arrays['camera_to_replay_rotation'], (3, 3), 'camera rotation')
    check_rotations(transform[None])
    if not np.allclose(transform, hands['camera_to_replay_rotation'], atol=1e-12, rtol=0):
        raise ValueError('Camera rotation differs from hand provenance')
    source_t, target_t = time_grid(hand_arrays['source_epoch_ns'], fps)
    for side in ('right', 'left'):
        q = array(hand_arrays[f'{side}_qpos_xyzw'], (n, 29), side)
        if not np.allclose(np.linalg.norm(q[:, 3:7], axis=1), 1, atol=1e-5, rtol=0):
            raise ValueError('Hand wrist quaternions are not unit xyzw')
        if len(hand_arrays[f'{side}_finger_joint_names']) != 22:
            raise ValueError('Need 22 explicit Sharpa finger joint names')
    sources = {str(hands_report_file.resolve()): sha256(hands_report_file),
               str(object_report_file.resolve()): sha256(object_report_file),
               str(hand_file): sha256(hand_file), **{str(path): sha256(path) for path in paths.values()}}
    return hands, obj, hand_arrays, object_poses, transform, source_t, target_t, paths, sources


def export_object(mesh_path, asset_dir):
    import trimesh
    scene = trimesh.load_scene(mesh_path, process=False)
    mesh = scene.to_mesh()
    if not len(mesh.vertices) or not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise ValueError('Empty or nonfinite reconstructed object mesh')
    asset_dir.mkdir()
    obj_path = asset_dir / 'knife_metric.obj'
    mesh.export(obj_path, file_type='obj', digits=17, include_normals=False)
    reread = trimesh.load_mesh(obj_path, process=False)
    if len(reread.faces) != len(mesh.faces) or len(reread.vertices) != len(mesh.vertices):
        raise ValueError('Geometry counts changed when exporting OBJ')
    # OBJ preserves vertex/face order here; reject a changed topology or scale.
    if not np.array_equal(reread.faces, mesh.faces) or not np.allclose(reread.vertices, mesh.vertices, atol=1e-10, rtol=0):
        raise ValueError('Object geometry changed when exporting OBJ')
    robot = ET.Element('robot', name='rgb_reconstructed_knife')
    link = ET.SubElement(robot, 'link', name='knife')
    visual = ET.SubElement(link, 'visual')
    geometry = ET.SubElement(visual, 'geometry')
    ET.SubElement(geometry, 'mesh', filename=obj_path.name, scale='1 1 1')
    urdf = asset_dir / 'knife_metric_rigid.urdf'
    ET.ElementTree(robot).write(urdf, encoding='utf-8', xml_declaration=True)
    return obj_path, urdf, {
        'vertices': len(mesh.vertices), 'triangles': len(mesh.faces),
        'bounds_m': mesh.bounds.tolist(), 'geometry_unchanged_verified': True,
        'radius_about_object_origin_m': float(np.linalg.norm(mesh.vertices, axis=1).max()),
        'collision_or_inertia_model': 'not supplied; visual-only kinematic replay asset',
    }


def recompute_robot_frames(side, q, joint_names, frame_names, v2d_root):
    import pinocchio as pin
    assets = v2d_root / 'robotic_grounding/source/robotic_grounding/robotic_grounding/assets'
    mjcf = assets / f'xmls/sharpawave/{side}_sharpawave.xml'
    robot = pin.RobotWrapper.BuildFromMJCF(str(mjcf), pin.JointModelFreeFlyer())
    model, data = robot.model, robot.data
    if len(set(joint_names)) != 22 or any(not model.existJointName(name) for name in joint_names):
        raise ValueError('Joint name mismatch in hand resampling')
    if any(not model.existFrame(name) for name in frame_names):
        raise ValueError('Frame name mismatch in hand resampling')
    frames = []
    for row in q:
        robot_q = pin.neutral(model)
        robot_q[:7] = row[:7]
        for i, name in enumerate(joint_names):
            robot_q[model.joints[model.getJointId(name)].idx_q] = row[7 + i]
        if ((robot_q[7:] < model.lowerPositionLimit[7:] - 1e-5)
                | (robot_q[7:] > model.upperPositionLimit[7:] + 1e-5)).any():
            raise ValueError('Resampled robot joint exceeds its limit')
        pin.forwardKinematics(model, data, robot_q)
        pin.updateFramePlacements(model, data)
        poses = []
        for name in frame_names:
            transform = data.oMf[model.getFrameId(name)]
            poses.append(np.r_[transform.translation,
                               Rotation.from_matrix(transform.rotation).as_quat(scalar_first=True)])
        frames.append(poses)
    return np.asarray(frames)


def main(args):
    from robotic_grounding.retarget.data_logger import ManoSharpaData
    started = time.perf_counter()
    hands_dir, object_dir = args.hands.resolve(), args.objects.resolve()
    inputs = read_inputs(hands_dir, object_dir, args.fps)
    hands, obj, h, poses, transform, source_t, target_t, paths, source_hashes = inputs
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {
        'status': 'RUNNING', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'sample_id': hands['sample_id'], 'user_id': hands['user_id'],
        'semantic_action': hands['semantic_action'], 'source_video_sha256': hands['source_video_sha256'],
        'source_hashes': source_hashes, 'adapter_sha256': sha256(__file__),
        'source_frames': len(source_t), 'output_frames': len(target_t), 'output_fps': args.fps,
        'source_duration_seconds': float(source_t[-1]), 'output_last_sample_seconds': float(target_t[-1]),
        'resampling': 'linear root translation/finger angles, quaternion Slerp; no extrapolation',
        'robot_frame_poses': 'recomputed forward kinematics from resampled robot joints, not independently interpolated',
        'camera_to_replay_rotation': transform.tolist(), 'world_translation_m': [0., 0., 0.],
        'body_source': hands['body_source'], 'body_source_result_sha256': hands['source_result_sha256'],
        'body_geometry': 'original full human meshes retained at source; no fabricated robot-body mapping',
        'mano_source_fields': 'all absent; source human representation is MHR, not MANO',
        'isaac_replay': 'NOT_RUN', 'physical_contact_success': 'NOT_EVALUATED',
    }
    (output / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
    mesh, urdf, mesh_audit = export_object(paths['mesh'], output / 'object_assets')
    # Set every MANO field to None/empty rather than inventing parameters.
    values = {name: [] if is_timeseries else None
              for name, _, _, is_timeseries in ManoSharpaData._field_specs}
    values.update(sequence_id=hands['sample_id'] + '_rgb_reconstruction',
                  raw_motion_file=str(output / 'provenance.json'), robot_name='sharpa_wave', fps=args.fps,
                  object_name='knife', safe_object_name='knife', object_body_names=['knife'],
                  safe_object_body_names=['knife'], object_mesh_paths=[str(mesh)], object_urdf_paths=[str(urdf)],
                  object_mesh_radius=[mesh_audit['radius_about_object_origin_m']])
    for side in ('right', 'left'):
        source_q = h[f'{side}_qpos_xyzw']
        positions = interp(source_q[:, :3], source_t, target_t)
        quats = Slerp(source_t, Rotation.from_quat(source_q[:, 3:7]))(target_t).as_quat()
        finger_angles = interp(source_q[:, 7:], source_t, target_t)
        resampled_q = np.column_stack([positions, quats, finger_angles])
        joint_names = h[f'{side}_finger_joint_names'].tolist()
        frame_names = h[f'{side}_frame_names'].tolist()
        frame_poses = recompute_robot_frames(side, resampled_q, joint_names, frame_names, args.v2d_root)
        values[f'{side}_robot_finger_joint_names'] = joint_names
        values[f'{side}_robot_frame_names'] = frame_names
        values[f'{side}_robot_frame_task_names'] = []
        values[f'robot_{side}_wrist_position'] = positions.tolist()
        values[f'robot_{side}_wrist_wxyz'] = quats[:, [3, 0, 1, 2]].tolist()
        values[f'robot_{side}_finger_joints'] = finger_angles.tolist()
        values[f'robot_{side}_frames'] = frame_poses.tolist()
    object_position = interp(poses[:, :3, 3], source_t, target_t) @ transform.T
    object_rotation_camera = Slerp(source_t, Rotation.from_matrix(poses[:, :3, :3]))(target_t)
    object_rotation = Rotation.from_matrix(transform) * object_rotation_camera
    values.update(object_root_position=object_position.tolist(),
                  object_root_axis_angle=object_rotation.as_rotvec().tolist(),
                  object_body_position=object_position[:, None].tolist(),
                  object_body_wxyz=object_rotation.as_quat(scalar_first=True)[:, None].tolist(),
                  object_articulation=[])  # rigid knife: no invented articulated state
    right = np.clip(np.searchsorted(source_t, target_t, side='right'), 1, len(source_t) - 1)
    left = right - 1
    alpha = (target_t - source_t[left]) / (source_t[right] - source_t[left])
    np.savez_compressed(output / 'resampling.npz', output_times_seconds=target_t,
                        source_epoch_ns=h['source_epoch_ns'], source_frame_indices=h['source_frame_indices'],
                        local_frame_indices=h['local_frame_indices'], source_left_index=left,
                        source_right_index=right, fraction_toward_right=alpha)
    provenance = {**report, 'object_tracking_report': str(object_dir / 'tracking_result.json'),
                  'hand_retarget_report': str(hands_dir / 'result.json'), 'mesh_export': mesh_audit}
    (output / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    ManoSharpaData(**values).save_to_parquet(str(output / 'processed'), partition_cols=['sequence_id', 'robot_name'])
    reread = ManoSharpaData.from_parquet(str(output / 'processed'))
    for name, _, _, is_ts in ManoSharpaData._field_specs:
        actual = getattr(reread, name)
        if name.startswith('mano_') and actual not in (None, []):
            raise ValueError(f'MHR mislabeled as MANO: {name}')
        if is_ts and values[name]:
            original = np.asarray(values[name]); restored = np.asarray(actual)
            if restored.shape != original.shape or not np.allclose(restored, original, atol=1e-6, rtol=1e-6):
                raise ValueError(f'Parquet round-trip changed data: {name}')
    # Reuse the independent original-URDF-vs-MJCF validator on resampled data.
    from direct3d_validate_urdf_fk import validate
    fk = validate(output, args.v2d_root)
    (output / 'urdf_fk_validation.json').write_text(json.dumps(fk, indent=2) + '\n')
    if fk['status'] != 'PASS':
        raise ValueError('Assembled trajectory failed independent robot FK')
    for path, expected in source_hashes.items():
        if sha256(path) != expected:
            raise ValueError(f'Input changed during assembly: {path}')
    report.update(status='PASS_ASSEMBLED_RGB_KINEMATIC_REPLAY_INPUT',
                  mesh_export=mesh_audit, independent_urdf_fk='PASS', mano_fields_absent_verified=True,
                  output_partition=str(output / 'processed' / ('sequence_id=' + values['sequence_id']) / 'robot_name=sharpa_wave'),
                  parquet_files=[{'path': str(p), 'sha256': sha256(p)} for p in sorted((output / 'processed').rglob('*.parquet'))],
                  elapsed_seconds=time.perf_counter() - started,
                  limitations=['Reconstruction scale/contact accuracy is not certified by assembly or successful replay.',
                               'Display axes are camera-derived, not calibrated gravity or floor coordinates.',
                               'Robot embodiment is two floating hands; full human geometry remains referenced separately.',
                               'Object is a rigid reconstructed knife, not simulated cutting/deformation of the cucumber.',
                               'Visual-only URDF has no certified collision, inertia, or manipulation dynamics.'])
    # This provenance file is the Parquet's raw_motion_file pointer. Keep it
    # truthful after completion instead of leaving a stale RUNNING state.
    (output / 'provenance.json').write_text(json.dumps({
        **provenance, 'status': report['status'],
        'independent_urdf_fk': report['independent_urdf_fk'],
        'limitations': report['limitations'],
    }, indent=2) + '\n')
    (output / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: report[key] for key in ('status', 'output_frames', 'output_fps', 'output_partition', 'elapsed_seconds')}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    base = ROOT / 'data/v2d/rgb_first/S00_split2_label008'
    parser.add_argument('--hands', type=Path, default=base / 'retarget_clip_run02')
    parser.add_argument('--objects', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--fps', type=float, default=22.)
    parser.add_argument('--v2d-root', type=Path, default=ROOT.parent / 'video_to_data')
    args = parser.parse_args()
    if not np.isfinite(args.fps) or args.fps <= 0:
        parser.error('fps must be finite and positive')
    main(args)
