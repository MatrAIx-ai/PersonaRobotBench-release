#!/usr/bin/env python3
"""Run exactly the selected ARCTIC pilot through external V2D and optional Isaac.

Raw source files are immutable. Each sequence gets a separate attempt directory;
resume reuses only successful, hash-matching work. Kinematic replay is not a
claim of collision-free physical manipulation. Run with .venv-direct3d Python.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation
from robotic_grounding.retarget.data_logger import ManoSharpaData

from direct3d_validate_urdf_fk import validate as validate_hands

REPO = Path(__file__).resolve().parents[1]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def snapshot(path: Path, payload: bytes) -> str:
    digest = hashlib.sha256(payload).hexdigest()
    if path.exists():
        assert sha(path) == digest, 'Refusing to overwrite a different manifest snapshot'
    else:
        with path.open('xb') as stream:
            stream.write(payload)
        path.chmod(0o444)
    return digest


def verify_manifest_sources(source: dict, row: dict) -> dict:
    declared = row.get('provenance', {}).get('source_files', [])
    if not declared:
        return {'status': 'NOT_AVAILABLE_INITIAL_CATALOG_ONLY', 'source_files_checked': []}
    assert source['sample_id'] == row['sample_id']
    assert source['source_subject_id'] == row['user_id']
    checks = []
    for item in source['source_files']:
        matches = [entry for entry in declared if entry.get('local_path') and
                   (REPO / entry['local_path']).resolve() == Path(item['path']).resolve()]
        assert len(matches) == 1, f'Manifest source path missing or ambiguous: {item["path"]}'
        assert matches[0]['sha256'] == item['sha256']
        checks.append({'path': matches[0]['local_path'], 'sha256': item['sha256'],
                       'resolved_path_matches_loader_input': True})
    return {'status': 'PASS', 'source_files_checked': checks}


def command(argv: list[str], log: Path, cwd: Path) -> dict:
    started = time.monotonic()
    env = os.environ.copy()
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        env[key] = '2'
    env['OMNI_KIT_ACCEPT_EULA'] = 'YES'
    with log.open('w') as output:
        output.write('command_json=' + json.dumps(argv) + '\n')
        output.flush()
        proc = subprocess.run(argv, stdout=output, stderr=subprocess.STDOUT, cwd=cwd, env=env)
    return {'command': argv, 'returncode': proc.returncode,
            'elapsed_seconds': time.monotonic() - started, 'log': str(log)}


def inspect_source(hmd: Path, sample_id: str) -> dict:
    prefix = hmd / 'arctic/dataset' / sample_id
    hand_path = prefix.with_suffix('.mano.npy')
    object_path = prefix.with_suffix('.object.npy')
    # Authorized official ARCTIC uses a trusted nested dictionary NumPy format.
    hands = np.load(hand_path, allow_pickle=True).item()
    obj = np.load(object_path, allow_pickle=False)
    n = len(obj)
    assert n > 1 and obj.shape == (n, 7) and np.isfinite(obj).all()
    for side in ('left', 'right'):
        for field, shape in (('rot', (n, 3)), ('pose', (n, 45)), ('trans', (n, 3)), ('shape', (10,))):
            array = np.asarray(hands[side][field])
            assert array.shape == shape and np.isfinite(array).all(), (side, field, array.shape)
        assert len(hands[side]['fitting_err']) == n
        assert np.isfinite(hands[side]['fitting_err']).all()
    object_name = prefix.name.split('_')[0]
    urdf = hmd / 'arctic/object_assets/urdfs/arctic' / (object_name + '.urdf')
    assert urdf.is_file()
    return {'sample_id': sample_id, 'source_subject_id': sample_id.split('/')[0],
            'frames': n, 'object_name': object_name, 'object_urdf': str(urdf),
            'source_files': [{'path': str(p), 'sha256': sha(p)} for p in (hand_path, object_path)],
            'source_status': 'PASS', 'native_sequence_id': 'dataset_' + sample_id.replace('/', '_'),
            'source_motion_units': {'MANO_trans': 'meters', 'object_translation': 'millimeters'},
            'fps': 30.0, 'timing_basis': 'External V2D ARCTIC loader ARCTIC_FPS=30.0; no per-frame timestamps inferred'}


def verify_source_preservation(before: ManoSharpaData, after: ManoSharpaData, source: dict) -> dict:
    values_before, values_after = before.to_dict(), after.to_dict()
    fields = [key for key in values_before if (key.startswith('mano_') and key != 'mano_to_robot_scale')
              or key.startswith('object_')]
    for key in fields:
        assert values_before[key] == values_after[key], f'Changed source-derived field: {key}'
    n = source['frames']
    for side in ('left', 'right'):
        for field, shape in (('wrist_position', (n, 3)), ('wrist_wxyz', (n, 4)), ('finger_joints', (n, 22))):
            array = np.asarray(getattr(after, f'robot_{side}_{field}'))
            assert array.shape == shape and np.isfinite(array).all(), (side, field)
        quat = np.asarray(getattr(after, f'robot_{side}_wrist_wxyz'))
        assert np.allclose(np.linalg.norm(quat, axis=1), 1, atol=1e-5)
        iterations = np.asarray(getattr(after, f'robot_{side}_num_optimization_iterations'))
        assert iterations.shape == (n,) and (iterations > 0).all()
    for entry in source['source_files']:
        assert sha(Path(entry['path'])) == entry['sha256'], 'Raw file changed'
    return {'status': 'PASS', 'source_fields_unchanged': fields, 'raw_source_hashes_unchanged': True,
            'finite_robot_arrays_and_normalized_quaternions': True, 'full_frame_count': n}


def verify_loaded_source(loaded: ManoSharpaData, source: dict) -> dict:
    hands = np.load(source['source_files'][0]['path'], allow_pickle=True).item()
    objects = np.load(source['source_files'][1]['path'], allow_pickle=False)
    checked = []
    for side in ('left', 'right'):
        for raw_field, loaded_field in (('rot', 'global_orient'), ('pose', 'finger_pose'),
                                        ('trans', 'trans'), ('shape', 'betas'), ('fitting_err', 'fitting_err')):
            name = f'mano_{side}_{loaded_field}'
            original, imported = np.asarray(hands[side][raw_field]), np.asarray(getattr(loaded, name))
            assert original.shape == imported.shape and np.allclose(original, imported, atol=1e-7, rtol=0), name
            checked.append(name)
    for name, original in (('object_articulation', objects[:, 0]),
                           ('object_root_axis_angle', objects[:, 1:4]),
                           ('object_root_position', objects[:, 4:] / 1000.0)):
        imported = np.asarray(getattr(loaded, name))
        assert original.shape == imported.shape and np.allclose(original, imported, atol=1e-7, rtol=0), name
        checked.append(name)
    return {'status': 'PASS', 'compared_source_fields': checked,
            'object_translation_conversion': 'millimeters / 1000 to meters',
            'absolute_numeric_tolerance': 1e-7}


def verify_objects(motion: ManoSharpaData, urdf: Path) -> dict:
    model = pin.buildModelFromUrdf(str(urdf), pin.JointModelFreeFlyer())
    data = model.createData()
    assert model.existJointName('rotation')
    jid = model.getJointId('rotation')
    root_position = np.asarray(motion.object_root_position)
    root_quat = Rotation.from_rotvec(motion.object_root_axis_angle).as_quat()
    angles = np.asarray(motion.object_articulation).reshape(-1)
    expected_position = np.asarray(motion.object_body_position)
    expected_quat = np.asarray(motion.object_body_wxyz)
    max_position = max_rotation = 0.0
    assert motion.object_body_names == ['bottom', 'top']
    for i in range(len(root_position)):
        q = pin.neutral(model)
        q[:3], q[3:7] = root_position[i], root_quat[i]
        q[model.joints[jid].idx_q] = angles[i]
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)
        for j, name in enumerate(motion.object_body_names):
            pose = data.oMf[model.getFrameId(name)]
            ep = float(np.linalg.norm(pose.translation - expected_position[i, j]))
            er = float((Rotation.from_matrix(pose.rotation).inv() *
                        Rotation.from_quat(expected_quat[i, j], scalar_first=True)).magnitude())
            assert np.isfinite([ep, er]).all()
            max_position, max_rotation = max(max_position, ep), max(max_rotation, er)
    assert max_position <= 1e-5 and max_rotation <= 1e-4
    return {'status': 'PASS', 'frames': len(angles), 'object_body_names': motion.object_body_names,
            'max_position_error_m': max_position, 'max_rotation_error_rad': max_rotation,
            'articulation_range_radians': [float(angles.min()), float(angles.max())],
            'urdf_sha256': sha(urdf),
            'validation': 'Independent original URDF Pinocchio FK versus loader MuJoCo object link poses, every frame'}


def reuse_original(source: dict) -> dict:
    attempt = REPO / 'data/v2d/direct3d_first/attempts/mano_granted_run02'
    previous = json.loads((attempt / 'result.json').read_text())
    assert [x['sha256'] for x in source['source_files']] == [x['sha256'] for x in previous['source_files']]
    assert previous['retarget'] == 'PASS_ARRAY_SCHEMA_AND_SOURCE_PRESERVATION'
    for name in ('urdf_fk_validation.json', 'object_urdf_fk_validation.json'):
        assert json.loads((attempt / name).read_text())['status'] == 'PASS'
    replay = REPO / 'data/isaac/arctic_box_native6_full'
    evidence = json.loads((replay / 'replay_evidence.json').read_text())
    review = json.loads((replay / 'visual_review.json').read_text())
    assert evidence['status'] == review['status'] == 'PASS'
    assert sha(replay / 'replay.mp4') == evidence['video_sha256'] == review['video_sha256']
    for row in evidence['source_files']:
        assert sha(Path(row['path'])) == row['sha256']
    for row in evidence['urdfs'].values():
        assert sha(Path(row['path'])) == row['sha256']
    return {**source, 'status': 'PASS', 'retarget': 'PASS', 'reused_verified_result': True,
            'attempt': str(attempt.resolve()), 'processed': str((attempt / 'processed').resolve()),
            'quality': json.loads((attempt / 'quality.json').read_text()),
            'isaac': {'status': 'PASS', 'output': str(replay.resolve()),
                      'full_sequence_replayed': True, 'frames': evidence['frames_written'],
                      'visual_review': 'PASS', 'video': evidence['video'], 'video_sha256': evidence['video_sha256']}}


def process(source: dict, args: argparse.Namespace, attempt: Path) -> dict:
    attempt.mkdir(parents=True, exist_ok=False)
    result = {**source, 'status': 'RUNNING', 'attempt': str(attempt), 'retarget': 'NOT_RUN',
              'isaac': {'status': 'NOT_RUN'}, 'commands': []}
    write(attempt / 'result.json', result)
    hmd = args.hmd
    load_cmd = [sys.executable, '-m', 'v2d.task_library_loader.lib.arctic_loader',
                '--dataset_root', str(hmd / 'arctic/dataset'),
                '--object_model_root', str(hmd / 'arctic/object_assets/urdfs/arctic'),
                '--mesh_dir', str(hmd / 'arctic/object_assets/meshes/arctic'),
                '--mano_model_dir', str(hmd / 'mano'), '--output_dir', str(attempt / 'arctic_loaded'),
                '--sequence_id', source['native_sequence_id'], '--max_sequences', '1',
                '--device', args.loader_device, '--save']
    try:
        result['commands'].append(command(load_cmd, attempt / 'loader.log', args.v2d_root / 'reconstruction'))
        assert result['commands'][-1]['returncode'] == 0, 'Native loader failed'
        loaded = ManoSharpaData.from_parquet(str(attempt / 'arctic_loaded'))
        assert loaded.sequence_id == source['native_sequence_id']
        assert len(loaded.mano_right_trans) == source['frames']
        result['source_to_loaded'] = verify_loaded_source(loaded, source)
        retarget_cmd = [sys.executable, str(args.v2d_root / 'robotic_grounding/scripts/retarget/arctic_to_sharpa.py'),
                        '--input_dir', str(attempt / 'arctic_loaded'), '--output_dir', str(attempt / 'processed'),
                        '--sequence_id', source['native_sequence_id'], '--max_sequences', '1',
                        '--device', 'cpu', '--save']
        result['commands'].append(command(retarget_cmd, attempt / 'retarget.log', args.v2d_root / 'robotic_grounding'))
        assert result['commands'][-1]['returncode'] == 0, 'Native retarget failed'
        processed = ManoSharpaData.from_parquet(str(attempt / 'processed'))
        result['preservation'] = verify_source_preservation(loaded, processed, source)
        hand_audit = validate_hands(attempt, args.v2d_root)
        write(attempt / 'urdf_fk_validation.json', hand_audit)
        assert hand_audit['status'] == 'PASS', 'Original robot URDF FK mismatch'
        write(attempt / 'object_urdf_fk_validation.json', verify_objects(processed, Path(source['object_urdf'])))
        quality_cmd = [sys.executable, str(REPO / 'scripts/direct3d_inspect_retarget.py'), str(attempt)]
        result['commands'].append(command(quality_cmd, attempt / 'quality.log', REPO))
        assert result['commands'][-1]['returncode'] == 0, 'Joint/IK quality inspection failed'
        result['quality'] = json.loads((attempt / 'quality.json').read_text())
        for side in ('right', 'left'):
            assert result['quality']['hands'][side]['joint_limit_violating_frames_over_1e_5_radians'] == 0
        result.update(status='PASS', retarget='PASS', processed=str(attempt / 'processed'))
        result['processed_files'] = [{'path': str(p), 'sha256': sha(p)} for p in (attempt / 'processed').rglob('*.parquet')]
    except Exception as error:
        result.update(status='FAIL', reason=f'{type(error).__name__}: {error}')
    write(attempt / 'result.json', result)
    return result


def replay(result: dict, args: argparse.Namespace) -> None:
    if result.get('retarget') != 'PASS' or result['isaac']['status'] == 'PASS':
        return
    output = args.isaac_output / result['sample_id'].replace('/', '__')
    argv = [sys.executable, str(REPO / 'scripts/run_isaac_eval.py'), '--v2d-root', str(args.v2d_root),
            '--motion', result['processed'], '--object-urdf', result['object_urdf'],
            '--python', str(args.isaac_python), '--output', str(output)]
    output.parent.mkdir(parents=True, exist_ok=True)
    run = command(argv, output.parent / (output.name + '.wrapper.log'), REPO)
    result['isaac'] = {'status': 'FAIL', 'output': str(output), 'command': run}
    evidence_file = output / 'replay_evidence.json'
    if evidence_file.is_file():
        evidence = json.loads(evidence_file.read_text())
        if run['returncode'] == 0 and evidence['status'] == 'PASS' and evidence['full_sequence_replayed']:
            result['isaac'].update(status='PASS', full_sequence_replayed=True, frames=evidence['frames_written'],
                                   video=evidence['video'], video_sha256=evidence['video_sha256'],
                                   visual_review='PENDING', maximum_state_errors=evidence['maximum_state_errors'])
    write(Path(result['attempt']) / 'result.json', result)


def write_reports(summary: dict, summary_path: Path) -> None:
    samples = []
    for sample_id in summary['selected_ids']:
        source = summary['samples'].get(sample_id, {})
        row = {key: source[key] for key in ('frames', 'source_subject_id', 'object_name', 'source_files',
               'source_to_loaded', 'preservation', 'attempt', 'processed', 'processed_files',
               'quality', 'isaac', 'reused_verified_result', 'reason') if key in source}
        row.update(sample_id=sample_id, retarget=source.get('retarget', 'NOT_RUN'))
        if row.get('isaac', {}).get('status') == 'PASS':
            review_path = Path(row['isaac']['output']) / 'visual_review.json'
            if review_path.is_file():
                review = json.loads(review_path.read_text())
                if review.get('video_sha256') == row['isaac'].get('video_sha256'):
                    row['isaac'] = {**row['isaac'], 'visual_review': review['status']}
                    row['visual_review_evidence'] = {
                        'path': str(review_path), 'video_sha256': review['video_sha256'],
                        'inspected_frames': review.get('inspected_frames', []),
                        'actor_visibility': review.get('actor_visibility', review.get('rendered_actor_visibility', {})),
                        'limitations': review.get('limitations', [])}
        row['runtime_seconds'] = {Path(command_row['log']).stem: command_row['elapsed_seconds']
                                  for command_row in source.get('commands', [])}
        samples.append(row)
    report = {'status': summary.get('status', 'PARTIAL'), 'scope': summary['scope'],
              'v2d_revision': summary['v2d_revision'], 'summary_file': str(summary_path),
              'initial_manifest_sha256': summary['manifest_sha256'],
              'initial_manifest_snapshot': summary.get('manifest_initial_snapshot'),
              'resume_manifest': summary.get('resume_manifest'),
              'manifest_source_reconciliation': summary.get('manifest_source_reconciliation', {}),
              'retarget_pass_count': summary.get('retarget_pass_count', 0),
              'isaac_pass_count': summary.get('isaac_pass_count', 0),
              'samples': samples, 'limitations': summary['limitations']}
    recovery = summary_path.parent / 'manifest_snapshot_recovery.json'
    if recovery.is_file():
        report['initial_manifest_snapshot_recovery'] = json.loads(recovery.read_text())
    final_audit = summary_path.parent / 'manifest_current_source_audit.json'
    if final_audit.is_file():
        audit = json.loads(final_audit.read_text())
        assert audit['initial_manifest_sha256_preserved'] == summary['manifest_sha256']
        assert audit['current_manifest_sha256'] == summary.get('resume_manifest', {}).get('sha256')
        report['final_manifest_source_audit'] = {'path': str(final_audit), 'sha256': sha(final_audit),
                                               'status': audit['status'], 'original_hash_rewritten': False}
    write(REPO / 'reports/arctic_pilot10_grounding.json', report)
    lines = ['# ARCTIC authorized ten-sequence grounding pilot', '',
             f"Retarget: **{report['retarget_pass_count']}/10 PASS**. Full Isaac kinematic replay: "
             f"**{report['isaac_pass_count']}/10 PASS**.", '',
             'The nine newly authorized official sequences retain `s01`/`s02`. The previously verified '
             'author-distributed `s7/box_grab_01` is reused only after raw, Parquet, and video hashes match; '
             '`s7` is not silently normalized to `s07`. Raw motion and licensed models are not redistributed.', '',
             'Access, exact selective-download provenance, released metadata, and the independent mesh '
             'axis/unit audit are documented in [the acquisition report](arctic_authorized_acquisition.md).', '',
             'The original manifest hash is preserved separately from later acquisition metadata. Immutable '
             'manifest snapshots and per-sample resolved raw-file SHA reconciliation are recorded in the JSON '
             'report; a changed manifest is never silently relabeled with the old hash.', '',
             '| Sample | Frames | Native retarget | Isaac | Visual review |',
             '| --- | ---: | --- | --- | --- |']
    for row in samples:
        isaac = row.get('isaac', {})
        lines.append(f"| {row['sample_id']} | {row.get('frames', '—')} | {row['retarget']} | "
                     f"{isaac.get('status', 'NOT_RUN')} | {isaac.get('visual_review', 'NOT_RUN')} |")
    lines.extend(['', '## Checks and interpretation', '',
                  'Each new sequence uses the pinned external V2D native ARCTIC loader and CPU '
                  '`arctic_to_sharpa.py`, then checks all source MANO/object parameters, unchanged raw hashes, '
                  'finite robot arrays and normalized quaternions, frame counts, named joint limits, and '
                  'independent original-URDF forward kinematics for 23 physical links per hand and both object links. '
                  'Per-frame IK errors and iteration-limit hits are reported as measured, not hidden by PASS.', '',
                  'The loader computes MANO joint FK and mesh-surface contact estimates from the released '
                  'parameters. These derived contact fields are not new ground-truth contact annotations.', '',
                  'Isaac Sim 6 replays the complete source frame count with both floating Sharpa hands and the '
                  'original one-DOF object URDF; actual root, finger, and object-link simulator states are checked. '
                  'The external loader supplies nominal 30 Hz, not measured per-frame source timestamps.', '',
                  'Visual review checks the listed representative frames; full videos are decoded and every '
                  'recorded simulator frame is checked. Object occlusion can hide a hand completely in some frames; '
                  'per-actor pixel counts and limitations remain in each hash-bound visual review.', '',
                  'This verifies data conversion and kinematic playback. It does not certify physical contact, '
                  'collision avoidance, actuator velocities, or successful manipulation. The nine official '
                  'sequences also have released SMPL-X parameters; this hand/object route does not decode '
                  'those parameters or retarget a humanoid.', '',
                  '## Measured retarget quality', '',
                  '| Sample | Right tip median / p95 (mm) | Left tip median / p95 (mm) | Right / left frames at 100 iterations |',
                  '| --- | ---: | ---: | ---: |'])
    for row in samples:
        if 'quality' not in row:
            continue
        hands = row['quality']['hands']
        right, left = [hands[side]['fingertip_task_position_error_meters'] for side in ('right', 'left')]
        lines.append(f"| {row['sample_id']} | {right['median']*1000:.2f} / {right['p95']*1000:.2f} | "
                     f"{left['median']*1000:.2f} / {left['p95']*1000:.2f} | "
                     f"{hands['right']['frames_at_max_ik_iterations_100']} / {hands['left']['frames_at_max_ik_iterations_100']} |")
    lines.extend(['', 'The error is the upstream Pink SE(3) task-error translation norm; its convergence rule '
                  'tests change in error, not zero absolute error. Full metrics and artifact paths are in '
                  '[the JSON report](arctic_pilot10_grounding.json).', '',
                  '## Reproduction', '', '```bash',
                  '.venv-direct3d/bin/python scripts/arctic_pilot10.py \\',
                  '  --output data/v2d/arctic_authorized_pilot/grounding_run01 \\',
                  '  --only s01/box_grab_01',
                  '.venv-direct3d/bin/python scripts/arctic_pilot10.py \\',
                  '  --output data/v2d/arctic_authorized_pilot/grounding_run01 --resume --replay',
                  '.venv-direct3d/bin/python scripts/arctic_pilot10_qc.py \\',
                  '  data/isaac/arctic_authorized_pilot10/s01__box_grab_01',
                  '```', '', 'Use a fresh output directory for a new run. The optional `--replay` launches '
                  'one Isaac process at a time. Existing successful results are hash-verified on resume. '
                  'The QC command decodes video and extracts inspection frames; it never auto-approves '
                  'visual quality. A separate inspection writes the hash-bound visual review.', ''])
    (REPO / 'reports/arctic_pilot10_grounding.md').write_text('\n'.join(lines))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=REPO / 'manifests/arctic.json')
    parser.add_argument('--hmd', type=Path, default=REPO / 'data/v2d/arctic_authorized_pilot/human_motion_data')
    parser.add_argument('--v2d-root', type=Path, default=REPO.parent / 'video_to_data')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--only', action='append', help='Process selected ID(s) first; manifest must still have exactly 10')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--loader-device', default='cpu')
    parser.add_argument('--replay', action='store_true')
    parser.add_argument('--isaac-python', type=Path, default=REPO / '.venv-isaac6-v2d/bin/python')
    parser.add_argument('--isaac-output', type=Path, default=REPO / 'data/isaac/arctic_authorized_pilot10')
    args = parser.parse_args()
    for name in ('manifest', 'hmd', 'v2d_root', 'output', 'isaac_python', 'isaac_output'):
        setattr(args, name, getattr(args, name).absolute())
    manifest_payload = args.manifest.read_bytes()
    manifest = json.loads(manifest_payload)
    manifest_sha = hashlib.sha256(manifest_payload).hexdigest()
    ids = [row['sample_id'] for row in manifest['samples']]
    assert len(ids) == len(set(ids)) == 10, 'Pilot must contain exactly 10 distinct samples'
    assert not args.only or set(args.only) <= set(ids)
    if args.output.exists() and not args.resume:
        parser.error('Output exists; use --resume to verify and reuse successful results')
    args.output.mkdir(parents=True, exist_ok=True)
    summary_path = args.output / 'summary.json'
    summary = {'dataset': 'ARCTIC', 'selected_ids': ids, 'manifest_sha256': manifest_sha,
               'v2d_revision': subprocess.check_output(['git', '-C', str(args.v2d_root), 'rev-parse', 'HEAD'], text=True).strip(),
               'timestamp_utc': datetime.now(timezone.utc).isoformat(), 'samples': {},
               'scope': 'Existing released hand/object 3D -> native V2D dual floating Sharpa IK -> optional kinematic Isaac replay',
               'limitations': ['No RGB reconstruction or whole-body SMPL-X robot retarget performed.',
                               'Finite IK and faithful kinematic replay do not establish physical grasp success.',
                               'Source IDs s7 and s07 are not asserted equivalent.',
                               'Source frame rate uses upstream loader nominal 30 Hz; no timestamps fabricated.']}
    if args.resume and summary_path.is_file():
        summary = json.loads(summary_path.read_text())
        assert summary['selected_ids'] == ids, 'Manifest selection changed; choose a new run directory'
        resumed_snapshot = args.output / ('manifest_resume_' + manifest_sha[:16] + '.json')
        snapshot(resumed_snapshot, manifest_payload)
        summary['resume_manifest'] = {'sha256': manifest_sha, 'snapshot': str(resumed_snapshot)}
        initial_snapshot = args.output / 'manifest_initial_snapshot.json'
        if initial_snapshot.is_file():
            assert sha(initial_snapshot) == summary['manifest_sha256']
            summary['manifest_initial_snapshot'] = str(initial_snapshot)
    else:
        initial_snapshot = args.output / 'manifest_initial_snapshot.json'
        snapshot(initial_snapshot, manifest_payload)
        summary['manifest_initial_snapshot'] = str(initial_snapshot)
    summary.setdefault('manifest_source_reconciliation', {})
    for sample_id in ids:
        if args.only and sample_id not in args.only:
            continue
        source = inspect_source(args.hmd, sample_id)
        manifest_row = next(row for row in manifest['samples'] if row['sample_id'] == sample_id)
        summary['manifest_source_reconciliation'][sample_id] = {
            'manifest_sha256': manifest_sha, **verify_manifest_sources(source, manifest_row)}
        existing = summary['samples'].get(sample_id)
        if existing:
            assert existing['status'] == 'PASS', 'Failed attempts are preserved; use a fresh run directory'
            assert [r['sha256'] for r in source['source_files']] == [r['sha256'] for r in existing['source_files']]
            for row in existing.get('processed_files', []):
                assert sha(Path(row['path'])) == row['sha256']
            if existing['isaac']['status'] == 'PASS':
                replay_dir = Path(existing['isaac']['output'])
                replay_evidence = json.loads((replay_dir / 'replay_evidence.json').read_text())
                assert replay_evidence['status'] == 'PASS' and replay_evidence['full_sequence_replayed']
                assert sha(replay_dir / 'replay.mp4') == existing['isaac']['video_sha256'] == replay_evidence['video_sha256']
                for row in [*replay_evidence['source_files'], *replay_evidence['urdfs'].values()]:
                    assert sha(Path(row['path'])) == row['sha256']
                visual_review = replay_dir / 'visual_review.json'
                if visual_review.is_file():
                    review = json.loads(visual_review.read_text())
                    assert review['video_sha256'] == replay_evidence['video_sha256']
                    existing['isaac']['visual_review'] = review['status']
                    if not existing.get('reused_verified_result'):
                        write(Path(existing['attempt']) / 'result.json', existing)
            result = existing
        elif sample_id == 's7/box_grab_01':
            result = reuse_original(source)
        else:
            print(json.dumps({'sample_id': sample_id, 'frames': source['frames'], 'status': 'STARTED'}), flush=True)
            result = process(source, args, args.output / sample_id.replace('/', '__'))
        if args.replay:
            replay(result, args)
        summary['samples'][sample_id] = result
        summary['retarget_pass_count'] = sum(row.get('retarget') == 'PASS' for row in summary['samples'].values())
        summary['isaac_pass_count'] = sum(row['isaac']['status'] == 'PASS' for row in summary['samples'].values())
        summary['status'] = 'PASS' if summary['retarget_pass_count'] == 10 else 'PARTIAL'
        final_audit = args.output / 'manifest_current_source_audit.json'
        if final_audit.is_file():
            audit = json.loads(final_audit.read_text())
            assert audit['initial_manifest_sha256_preserved'] == summary['manifest_sha256']
            assert audit['current_manifest_sha256'] == manifest_sha
            summary['final_manifest_source_audit'] = {'path': str(final_audit), 'sha256': sha(final_audit),
                                                      'status': audit['status'], 'original_hash_rewritten': False}
        write(summary_path, summary)
        write_reports(summary, summary_path)
        print(json.dumps({'sample_id': sample_id, 'retarget': result.get('retarget'),
                          'status': result['status'], 'isaac': result['isaac']['status']}), flush=True)
        if result['status'] != 'PASS':
            return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
