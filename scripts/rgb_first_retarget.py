#!/usr/bin/env python3
"""CPU position-based MHR hand -> Sharpa IK, with original-URDF FK checks.

Consumes real SAM3D Body predictions, preserves their provenance and timestamps,
and writes hand-only robot arrays. No synthetic object fields, MANO rotations,
personas, calibrated gravity, or physical task success are supplied.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import time
import xml.etree.ElementTree as ET

import numpy as np
from rgb_source import timestamp_ns
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
FINGERS = ('thumb', 'index', 'middle', 'ring', 'pinky')
# MHR metadata lists each finger tip, distal, intermediate, proximal; V2D's
# position interface expects wrist then proximal -> distal -> tip per finger.
MHR_INDICES = {
    'right': [41] + [i for start in range(21, 41, 4) for i in range(start + 3, start - 1, -1)],
    'left': [62] + [i for start in range(42, 62, 4) for i in range(start + 3, start - 1, -1)],
}
HAND_NAMES = ['wrist'] + [f'{finger}{j}' for finger in FINGERS for j in range(1, 5)]
CAMERA_TO_DISPLAY = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def finite_array(value, shape, name):
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f'Invalid {name}: expected finite {shape}, got {array.shape}')
    return array


def hand_points(prediction, side: str, camera_to_replay: np.ndarray):
    local = finite_array(prediction['pred_keypoints_3d'], (70, 3), 'MHR70')
    translation = finite_array(prediction['pred_cam_t'], (3,), 'camera translation')
    camera = finite_array(prediction['keypoints_camera_m'], (70, 3), 'camera MHR70')
    if not np.allclose(local + translation, camera, atol=1e-6, rtol=0):
        raise ValueError('Camera keypoints have a mismatched or doubled translation')
    return camera[MHR_INDICES[side]] @ camera_to_replay.T


def rigid_alignment(source: np.ndarray, target: np.ndarray):
    """Least-squares proper rigid fit from real robot/human palm landmarks."""
    a, b = source.mean(0), target.mean(0)
    u, singular, vt = np.linalg.svd((source - a).T @ (target - b))
    if singular[1] < 1e-10:
        raise ValueError('Degenerate palm landmarks; cannot initialize a hand pose')
    parity = np.diag([1., 1., np.linalg.det(vt.T @ u.T)])
    rotation = vt.T @ parity @ u.T
    return rotation, b - rotation @ a


def build_solver(side, max_iter):
    from robotic_grounding.retarget import SHARPA_WAVE_XMLS_DIR
    from robotic_grounding.retarget.hand_kinematics import SharpaHandKinematics
    from pink.tasks import FrameTask

    class CartesianPositionTask(FrameTask):
        # FrameTask's default SE(3) logarithm couples translation to orientation
        # even with zero rotational cost. Use true Cartesian position residuals
        # so a fixed camera-frame rotation cannot change the optimization.
        def compute_error(self, configuration):
            current = configuration.get_transform_frame_to_world(self.frame)
            return np.r_[current.translation - self.transform_target_to_world.translation, np.zeros(3)]

        def compute_jacobian(self, configuration):
            current = configuration.get_transform_frame_to_world(self.frame)
            local = np.asarray(configuration.get_frame_jacobian(self.frame))
            return np.vstack((current.rotation @ local[:3], np.zeros_like(local[:3])))

    class MHRPositionIK(SharpaHandKinematics):
        # MHR local joint frames are not MANO frames. Supplying them to the
        # MANO rotation offsets would be incorrect. This explicitly changes
        # orientation costs to zero and does not create source quaternions.
        def get_target_to_source_mapping(self):
            return {name: (source, position_cost, 0.)
                    for name, (source, position_cost, _) in super().get_target_to_source_mapping().items()}

        def setup_frame_tasks(self):
            tasks = {}
            for name, (_, position_cost, _) in self.target_to_source.items():
                task = CartesianPositionTask(name, position_cost=position_cost,
                                             orientation_cost=0., lm_damping=1.)
                task.set_target_from_configuration(self.configuration)
                tasks[name] = task
            return tasks

        def set_frame_tasks_target(self, source_joints, source_joints_wxyz=None,
                                   source_to_robot_scale=1.):
            if source_joints_wxyz is not None:
                raise ValueError('Position-only MHR adapter does not accept MANO orientation targets')
            for frame_name, (source_name, _, _) in self.target_to_source.items():
                index = self.source_joint_order.index(source_name)
                point = source_joints[0] + source_to_robot_scale * (source_joints[index] - source_joints[0])
                self.frame_tasks[frame_name].transform_target_to_world.translation = point.copy()

    return MHRPositionIK(side=side,
                         robot_asset_path=str(SHARPA_WAVE_XMLS_DIR / f'{side}_sharpawave.xml'),
                         source_model='mano', use_relative_frames=False,
                         max_iter=max_iter, frequency=200.)


def initial_q(solver, points, scale):
    # Fit to wrist and non-tip palm landmarks, not an assumed MHR/MANO axis
    # equivalence. Robot pose here is an estimate used only to initialize IK.
    robot_points, observed_points = [], []
    for frame, (source_name, _, _) in solver.target_to_source.items():
        if source_name.endswith('4'):
            continue
        index = solver.source_joint_order.index(source_name)
        robot_points.append(solver.configuration.get_transform_frame_to_world(frame).translation.copy())
        observed_points.append(points[0] + scale * (points[index] - points[0]))
    rotation, translation = rigid_alignment(np.asarray(robot_points), np.asarray(observed_points))
    q = solver.robot.q0.copy()
    q[:3] = translation
    q[3:7] = Rotation.from_matrix(rotation).as_quat()  # Pinocchio xyzw
    return q


def fk_checker(side, solver, assets):
    import pinocchio as pin
    urdf = assets / f'urdfs/sharpawave/{side}_sharpa_wave.urdf'
    model = pin.buildModelFromUrdf(str(urdf), pin.JointModelFreeFlyer())
    data = model.createData()
    recorded_names = list(solver.robot_frame_names.values())
    links = [node.attrib['name'] for node in ET.parse(urdf).getroot().findall('link')
             if node.attrib['name'] in recorded_names]
    if len(links) != 23:
        raise ValueError(f'Expected palm plus 22 articulated URDF links, got {len(links)}')
    return {'model': model, 'data': data, 'links': links, 'urdf': urdf,
            'recorded_names': recorded_names, 'max_position_m': 0., 'max_rotation_rad': 0.}


def compare_fk(checker, solver, q, frame_poses):
    import pinocchio as pin
    model, data = checker['model'], checker['data']
    urdf_q = pin.neutral(model)
    urdf_q[:7] = q[:7]
    for index, name in solver.robot_finger_joint_names.items():
        if not model.existJointName(name):
            raise ValueError(f'Unknown URDF joint: {name}')
        urdf_q[model.joints[model.getJointId(name)].idx_q] = q[7 + index]
    pin.forwardKinematics(model, data, urdf_q)
    pin.updateFramePlacements(model, data)
    for name in checker['links']:
        actual = data.oMf[model.getFrameId(name)]
        expected = frame_poses[checker['recorded_names'].index(name)]
        pos = float(np.linalg.norm(actual.translation - expected[:3]))
        rot = float((Rotation.from_matrix(actual.rotation).inv()
                     * Rotation.from_quat(expected[3:], scalar_first=True)).magnitude())
        if not np.isfinite([pos, rot]).all() or pos > 1e-5 or rot > 1e-4:
            raise ValueError(f'URDF vs MJCF FK mismatch: {name}, {pos} m, {rot} rad')
        checker['max_position_m'] = max(checker['max_position_m'], pos)
        checker['max_rotation_rad'] = max(checker['max_rotation_rad'], rot)


def run(args):
    source = args.body.resolve()
    body_report = source / 'result.json'
    source_report_hash = sha256(body_report)
    body = json.loads(body_report.read_text())
    if body.get('status') != 'PASS_RGB_BODY_HANDS_ONLY':
        raise ValueError('Source body prediction run has not passed its own validation')
    rows = body['frames'][:args.frames or None]
    if not rows:
        raise ValueError('No validated source frames')
    transform = np.eye(3) if args.coordinates == 'camera' else CAMERA_TO_DISPLAY.copy()
    if not np.allclose(transform.T @ transform, np.eye(3)) or np.linalg.det(transform) < .999:
        raise ValueError('Camera transform must be a proper rotation')
    assets = args.v2d_root.resolve() / 'robotic_grounding/source/robotic_grounding/robotic_grounding/assets'
    final_dir = source / 'final_mhr'
    final_result = final_dir / 'result.json'
    final_rows = {}
    if final_result.exists():
        final_report = json.loads(final_result.read_text())
        if final_report.get('status') != 'PASS_EXACT_FINAL_MHR_JOINT_FRAMES':
            raise ValueError('Corrected final MHR FK did not pass')
        if final_report['source_result_sha256'] != source_report_hash:
            raise ValueError('Final MHR FK belongs to a different body run')
        final_rows = {row['local_frame_zero_based']: row for row in final_report['frames']}
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    report = {
        'status': 'RUNNING', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'source_dataset': body.get('source_dataset', 'ActionSense'),
        'timestamp_clock': body.get('timestamp_clock', 'unix_epoch'), 'sample_id': body['sample_id'], 'user_id': body['user_id'],
        'semantic_action': body['action'], 'body_source': str(source), 'source_result_sha256': source_report_hash,
        'source_video_sha256': body['source_video_sha256'],
        'v2d_commit': subprocess.check_output(['git', '-C', str(args.v2d_root), 'rev-parse', 'HEAD'], text=True).strip(),
        'adapter_sha256': sha256(Path(__file__)), 'robot_embodiment': 'dual floating Sharpa Wave hands',
        'source_representation': 'RGB-predicted SAM3D-Body MHR70, not MANO-fitted motion',
        'joint_position_mapping': MHR_INDICES, 'canonical_hand_position_names': HAND_NAMES,
        'source_orientation_targets': None, 'orientation_cost': 0,
        'position_objective': 'Cartesian world-frame translation residual and exact local-to-world linear Jacobian',
        'orientation_initialization': 'proper rigid Procrustes fit of robot neutral wrist/palm landmarks to predicted landmarks',
        'hand_to_robot_scale': args.scale, 'scaling_origin': 'each predicted wrist independently',
        'camera_to_replay_rotation': transform.tolist(), 'camera_to_replay_translation_m': [0., 0., 0.],
        'source_camera_convention': 'OpenCV x right, y down, z forward',
        'replay_coordinates': args.coordinates, 'calibrated_gravity_or_floor': False,
        'objects': 'NOT_PRESENT_IN_THIS_HAND_ONLY_ARTIFACT', 'isaac_replay': 'NOT_RUN',
        'frames': [], 'hands': {},
    }
    (output / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
    solvers = {side: build_solver(side, args.max_iter) for side in ('right', 'left')}
    checkers = {side: fk_checker(side, solver, assets) for side, solver in solvers.items()}
    previous = {side: None for side in solvers}
    arrays = {f'{side}_{field}': [] for side in solvers
              for field in ('qpos_xyzw', 'frames_wxyz', 'source_keypoints_m', 'task_position_errors_m', 'iterations')}
    exact_rotations, exact_joint_coords = [], []
    epochs_ns, local_indices, source_indices = [], [], []
    for row in rows:
        source_file = source / row['frame_file']
        before = sha256(source_file)
        if before != row['sha256']:
            raise ValueError(f'Prediction source changed: {source_file}')
        with np.load(source_file, allow_pickle=False) as prediction:
            epoch_ns = timestamp_ns(prediction)
            epochs_ns.append(epoch_ns)
            source_indices.append(int(prediction['source_frame_index']))
            local_indices.append(row['local_frame_zero_based'])
            for side, solver in solvers.items():
                points = hand_points(prediction, side, transform)
                q_init = initial_q(solver, points, args.scale) if previous[side] is None else previous[side]
                result = solver.compute(points, None, source_to_robot_scale=args.scale, qpos=q_init)
                q = finite_array(result['q'], (29,), f'{side} robot q')
                if not np.isclose(np.linalg.norm(q[3:7]), 1., atol=1e-6):
                    raise ValueError('Nonunit robot wrist rotation')
                low, high = solver.robot.model.lowerPositionLimit[7:], solver.robot.model.upperPositionLimit[7:]
                if ((q[7:] < low - 1e-5) | (q[7:] > high + 1e-5)).any():
                    raise ValueError('Robot finger joint limit exceeded')
                poses = np.asarray(result['frame_pose'])
                compare_fk(checkers[side], solver, q, poses)
                errors = []
                for frame, (joint, _, _) in solver.target_to_source.items():
                    joint_i = solver.source_joint_order.index(joint)
                    target = points[0] + args.scale * (points[joint_i] - points[0])
                    actual = solver.configuration.get_transform_frame_to_world(frame).translation
                    errors.append(float(np.linalg.norm(actual - target)))
                previous[side] = q.copy()
                for field, value in [('qpos_xyzw', q), ('frames_wxyz', poses),
                                     ('source_keypoints_m', points), ('task_position_errors_m', errors),
                                     ('iterations', result['num_optimization_iterations'])]:
                    arrays[f'{side}_{field}'].append(value)
            if final_rows:
                final_row = final_rows[row['local_frame_zero_based']]
                final_file = final_dir / final_row['final_frame_file']
                if sha256(final_file) != final_row['sha256'] or final_row['source_prediction_sha256'] != before:
                    raise ValueError('Corrected final MHR FK source mismatch')
                with np.load(final_file, allow_pickle=False) as final:
                    rotations = finite_array(final['final_joint_global_rots_camera'], (127, 3, 3), 'final rotations')
                    coords = finite_array(final['final_joint_coords_camera_m'], (127, 3), 'final joint coordinates')
                    exact_rotations.append(transform @ rotations)
                    exact_joint_coords.append(coords @ transform.T)
            if sha256(source_file) != before:
                raise ValueError('Source file modified during retargeting')
            report['frames'].append({'local_frame_zero_based': row['local_frame_zero_based'],
                                     'source_frame_zero_based': source_indices[-1],
                                     'prediction_sha256': before})
        if len(report['frames']) % 20 == 0 or len(report['frames']) == len(rows):
            print(json.dumps({'retargeted_frames': len(report['frames']), 'total': len(rows)}), flush=True)
    epochs_ns = np.asarray(epochs_ns, dtype=np.int64)
    if len(epochs_ns) > 1 and (np.diff(epochs_ns) <= 0).any():
        raise ValueError('Non-increasing source times')
    arrays = {key: np.asarray(value) for key, value in arrays.items()}
    clock_key = 'source_epoch_ns' if body.get('timestamp_clock', 'unix_epoch') == 'unix_epoch' else 'source_timestamp_ns'
    arrays[clock_key] = epochs_ns
    arrays.update(timestamps_seconds=(epochs_ns - epochs_ns[0]) / 1e9,
                  local_frame_indices=np.asarray(local_indices), source_frame_indices=np.asarray(source_indices),
                  camera_to_replay_rotation=transform)
    if exact_rotations:
        arrays['final_mhr_global_rotations_replay'] = np.asarray(exact_rotations)
        arrays['final_mhr_joint_coords_replay_m'] = np.asarray(exact_joint_coords)
    for side, solver in solvers.items():
        arrays[f'{side}_finger_joint_names'] = np.asarray(list(solver.robot_finger_joint_names.values()))
        arrays[f'{side}_frame_names'] = np.asarray(list(solver.robot_frame_names.values()))
        errors = arrays[f'{side}_task_position_errors_m']
        names = list(solver.frame_tasks)
        tip_errors = errors[:, [i for i, name in enumerate(names) if 'tip_site' in name]]
        report['hands'][side] = {
            'frames': len(rows), 'robot_joint_count': 22, 'finite_and_within_joint_limits': True,
            'task_names': names, 'tip_position_error_median_m': float(np.median(tip_errors)),
            'tip_position_error_p95_m': float(np.percentile(tip_errors, 95)),
            'tip_position_error_max_m': float(tip_errors.max()),
            'max_ik_iterations': int(arrays[f'{side}_iterations'].max()),
            'frames_at_iteration_limit': int((arrays[f'{side}_iterations'] == args.max_iter).sum()),
            'urdf_fk': {key: checkers[side][key] for key in ('max_position_m', 'max_rotation_rad')},
            'compared_urdf_links': checkers[side]['links'],
            'urdf_sha256': sha256(checkers[side]['urdf']),
        }
    np.savez_compressed(output / 'robot_hands.npz', **arrays)
    report.update(status='PASS_POSITION_IK_AND_URDF_FK', frame_count=len(rows),
                  duration_from_source_timestamps_s=float(arrays['timestamps_seconds'][-1]),
                  actual_source_timestamps_preserved=True, resampling_applied=False,
                  final_mhr_rotations_preserved=bool(exact_rotations),
                  output_file='robot_hands.npz', output_sha256=sha256(output / 'robot_hands.npz'),
                  elapsed_seconds=time.perf_counter() - started,
                  limitations=[
                      'Position-only IK; robot orientations are solver outputs, not decoded MHR/MANO orientations.',
                      'Original predicted body meshes remain in source; no full-body robot retarget is claimed.',
                      'Monocular body size and camera depth are estimates, not calibrated metric ground truth.',
                      'Display-z-up rotates the camera for replay; its vertical axis is not calibrated gravity.',
                      'The fixed morphology scale changes wrist-relative human keypoints, not the object or camera.',
                      'Hand-only artifact: no object placeholders, contact guarantees, or Isaac replay claim.',
                      'Timing remains variable-rate; any fixed-FPS replay requires explicit resampling.',
                  ])
    if sha256(body_report) != source_report_hash:
        raise ValueError('Body report changed during retargeting')
    (output / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: report[key] for key in ('status', 'frame_count', 'elapsed_seconds', 'hands')}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--body', type=Path, default=ROOT / 'data/v2d/rgb_first/S00_split2_label008/body_clip_run01')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--v2d-root', type=Path, default=ROOT.parent / 'video_to_data')
    parser.add_argument('--frames', type=int, default=0, help='0 selects every validated frame')
    parser.add_argument('--max-iter', type=int, default=100)
    parser.add_argument('--scale', type=float, default=1.2)
    parser.add_argument('--coordinates', choices=['camera', 'display_z_up'], default='display_z_up')
    arguments = parser.parse_args()
    if arguments.frames < 0 or arguments.max_iter < 1 or not np.isfinite(arguments.scale) or arguments.scale <= 0:
        parser.error('frames >= 0, max-iter >= 1, finite scale > 0 required')
    run(arguments)
