#!/usr/bin/env python3
"""Derive robot hands directly from released ActionSense fused sensor segments.

C01 timestamps select the existing exact pilot interval. RGB pixels, camera
intrinsics, body reconstruction and camera registration are not used for poses.
Original observations remain immutable; fitted hands are explicit estimates.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation

from actionsense_native_camera import ASSETS, resample_native, fit_hand
from actionsense_repair_motion import artifact, verified, DEFAULT_GATES
from actionsense_exo_batch100 import validate_acquisition

SCHEMA = 'actionsense_direct_native_hands_v1'
STATUS = 'PARTIAL_NATIVE_SENSOR_DERIVED_ROBOT_HANDS'


def validate_identity(descriptor, native, sample):
    if native.get('status') != 'ACQUIRED_NATIVE_INTERVAL_RELIABILITY_UNVERIFIED':
        raise ValueError('Require original native interval, with reliability limitations')
    for key in ('sample_id', 'user_id', 'action'):
        if not descriptor[key] == native[key] == sample[key]:
            raise ValueError('Native/C01/manifest identity mismatch: ' + key)
    aligned = descriptor['native_clock_alignment']['native_npz']
    if (Path(aligned['path']).resolve() != Path(native['output']['path']).resolve()
            or aligned['sha256'] != native['output']['sha256']):
        raise ValueError('Clock alignment references a different native observation file')
    for key, sample_key in [('explicit_persona', 'explicit_persona'), ('temporary_condition', 'condition')]:
        if native[key] != sample.get(sample_key, {}):
            raise ValueError('Released persona or temporary condition changed: ' + key)


def run(source, native_evidence, output, assets=ASSETS):
    started = time.monotonic()
    source, native_evidence, output = map(lambda p: Path(p).resolve(), (source, native_evidence, output))
    if output.exists():
        raise FileExistsError('Use a new output; source and prior attempts are immutable')
    descriptor_path = source / 'selected_cameras_1.json'
    descriptor = json.loads(descriptor_path.read_text())
    manifest = verified({'path': descriptor['source_manifest'], 'sha256': descriptor['source_manifest_sha256']})
    rows = [r for r in json.loads(manifest.read_text())['samples'] if r['sample_id'] == descriptor['sample_id']]
    if len(rows) != 1 or rows[0] != descriptor['source_sample']:
        raise ValueError('Require the unchanged unique released manifest row')
    descriptor = validate_acquisition(source / 'input_evidence.json', manifest, rows[0])
    native = json.loads(native_evidence.read_text())
    validate_identity(descriptor, native, rows[0])
    if descriptor['native_clock_alignment']['native_extraction'] != artifact(native_evidence):
        raise ValueError('Native extraction report differs from clock-bound source')
    view = descriptor['views'][0]
    clock = verified({'path': view['selected_timestamps_file'], 'sha256': view['selected_timestamps_sha256']})
    with np.load(clock, allow_pickle=False) as z:
        ns = z['source_epoch_seconds'].astype(np.int64) * 10**9 + z['source_nanoseconds'].astype(np.int64)
        indices = z['source_frame_index'].copy()
    raw_path = verified(native['output'])
    with np.load(raw_path, allow_pickle=False) as z:
        raw = {k: z[k].copy() for k in z.files}
    sampled = resample_native(raw, ns)
    names = raw['segment_names'].tolist()
    times = (ns - ns[0]) / 1e9
    rotations = [Rotation.from_quat(sampled['orientations_wxyz'][:, i], scalar_first=True) for i in range(63)]
    arrays = {'source_camera_epoch_ns': ns, 'source_frame_indices': indices, 'timestamps_seconds': times,
        'nominal_playback_times_seconds': np.arange(len(ns)) / 22., 'segment_names': np.asarray(names),
        'native_sampled_positions_m': sampled['positions_m'],
        'native_sampled_orientations_wxyz': sampled['orientations_wxyz']}
    hands, urdfs = {}, {}
    for side in ('left', 'right'):
        urdf = Path(assets) / 'urdfs/sharpawave' / (side + '_sharpa_wave.urdf')
        urdfs[side] = artifact(urdf)
        try:
            values, diagnostic = fit_hand(side, names, sampled['positions_m'], rotations, times, urdf)
            # This shared fitter also serves the camera route. Clarify its field
            # name without implying registration occurred in this direct route.
            diagnostic['root_position_deviation_from_native_sensor_m'] = diagnostic.pop('root_position_deviation_from_registered_sensor_m')
            arrays.update(values)
            hands[side] = diagnostic
        except (ValueError, RuntimeError) as exc:
            hands[side] = {'status': 'FAIL_HAND_DIAGNOSTIC', 'reason': str(exc)}
    output.mkdir(parents=True)
    motion = output / 'native_world_hands.npz'
    np.savez_compressed(motion, **arrays)
    refs = [artifact(descriptor_path), artifact(source / 'input_evidence.json'), artifact(manifest),
            artifact(native_evidence), artifact(raw_path), artifact(clock),
            {'path': view['video_file'], 'sha256': view['video_sha256']}]
    for name in ('actionsense_direct_native.py', 'actionsense_native_camera.py', 'actionsense_repair_motion.py'):
        snapshot = output / ('snapshot_' + name)
        snapshot.write_bytes(Path(__file__).with_name(name).read_bytes())
        refs.append(artifact(snapshot))
    report = {'schema': SCHEMA, 'status': STATUS if all(r['status'] == 'DERIVED_ROBOT_DIAGNOSTIC' for r in hands.values()) else 'FAIL_NATIVE_HAND_DIAGNOSTIC',
        'dataset': 'ActionSense', **{k: descriptor[k] for k in ('sample_id', 'user_id', 'action')},
        'created_utc': datetime.now(timezone.utc).isoformat(), 'frames': len(times), 'fps': 22.,
        'coordinate_frame': 'released_native_sensor_world', 'units': 'metres',
        'axis_convention': 'Released Xsens Z-up right-handed world; not a measured floor or balance constraint',
        'source_artifacts': refs, 'motion': artifact(motion), 'urdfs': urdfs, 'hands': hands,
        'source_manifest': artifact(manifest), 'native_extraction': artifact(native_evidence),
        'raw_native_observations': artifact(raw_path), 'native_observation_values_modified': False,
        'explicit_persona': native['explicit_persona'], 'persona_evidence': native['persona_evidence'],
        'temporary_condition': native['temporary_condition'],
        'raw_native_hand_diagnostics': native['hand_numerical_diagnostics'],
        'camera_registration': None, 'camera_registration_performed': False,
        'source_rgb_inference_performed': False, 'world_coordinates_changed': False, 'world_scale': 1.,
        'resampling': {'method': 'Linear original positions and quaternion SLERP on each native stream clock at exact C01 epochs',
            'sensor_extrapolation': False, 'source_clock': 'Unix epoch', 'time_offset_fitted': False,
            'nominal_clock_used_for_sensor_queries': False, 'frame_count_unchanged': True,
            'maximum_source_vs_nominal_playback_error_s': float(np.max(abs(times-arrays['nominal_playback_times_seconds'])))},
        'continuity_gates': DEFAULT_GATES, 'occlusion_visibility': 'NOT_MEASURED',
        'task_object': 'NOT_RECONSTRUCTED', 'source_scene': 'NOT_PROCESSED',
        'personalized_goal_state_task_success': 'NOT_EVALUATED', 'physical_interaction_success': 'NOT_EVALUATED',
        'elapsed_seconds': time.monotonic()-started,
        'limitations': [
            'Released fused-sensor segment origins/orientations are not anatomical joint ground truth; sensor fusion errors and constant/jumping finger channels remain bound and disclosed.',
            'C01 frame epochs provide the unchanged synchronized query grid only; no RGB body/depth model or camera calibration is used for motion.',
            'The original native Z-up convention supplies coordinates only; no floor/support surface, gravity calibration or dynamic balance was validated.',
            'Per-clip native hand-frame direction alignment is a robot morphology convention, not factory hand calibration; no source positions are scaled.',
            'Palm/finger bounded regularization and robot direction IK are derived estimates. Their continuity gates do not certify anatomical fidelity or semantics.',
            'Original native terminal fingertip endpoints are unavailable; distal axis directions are estimated from the verified segment convention.',
            'No task object, source environment, grasp, physical interaction or personalized task success is supplied.']}
    for ref in refs:
        verified(ref)
    evidence = output / 'native_evidence.json'
    evidence.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--native-evidence', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    r = run(a.source, a.native_evidence, a.output)
    print(json.dumps({'status': r['status'], 'frames': r['frames'], 'hands': {s:d['status'] for s,d in r['hands'].items()}, 'seconds': r['elapsed_seconds']}))
    raise SystemExit(0 if r['status'] == STATUS else 2)
