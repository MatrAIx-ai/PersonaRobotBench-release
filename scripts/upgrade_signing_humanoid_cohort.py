#!/usr/bin/env python3
"""CPU-only humanoid upgrades of the frozen, previously replayed signing pilot.

The old ten-sample reports are the cohort allowlist. Current manifests supply
released identity/semantics and are copied into each new attempt. This does not
rerun video models, alter source hands, authorize inferred offscreen targets, or
launch Isaac. A valid connected FK artifact can still fail the target-fit gate.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shlex
import sys
import traceback

import numpy as np

from humanoid_source_retarget import artifact, load_humanoid_tracks, load_inputs, retarget, verified
from scene_motion_tracks import sha256
from scene_pilot_attach import canonical_dataset

ROOT = Path(__file__).resolve().parents[1]
COHORTS = {
    'autsl': ('reports/autsl_pilot10.json', 'signer0_sample431'),
    'wlasl': ('reports/wlasl_pilot10_isaac.json', '07069'),
}


def read(path):
    return json.loads(Path(path).read_text())


def fresh_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(payload, stream, indent=2)
        stream.write('\n')


def select(dataset, sample_id, *, root=ROOT):
    if dataset not in COHORTS or not re.fullmatch(r'[A-Za-z0-9_-]+', sample_id):
        raise ValueError('Unsupported dataset or unsafe sample ID')
    cohort_path = root / COHORTS[dataset][0]
    cohort = read(cohort_path)
    rows = cohort['samples']
    if len(rows) != 10 or len({s['sample_id'] for s in rows}) != 10:
        raise ValueError('Require the original unique ten-sample cohort')
    matches = [s for s in rows if s['sample_id'] == sample_id]
    if len(matches) != 1:
        raise ValueError('Sample outside the original accepted pilot cohort')
    manifest_path = root / 'manifests' / (dataset + '.json')
    manifest = read(manifest_path)
    if canonical_dataset(manifest['dataset']) != dataset:
        raise ValueError('Manifest dataset differs')
    matches_m = [s for s in manifest['samples'] if s['sample_id'] == sample_id]
    if len(matches_m) != 1:
        raise ValueError('Released manifest has missing/duplicate sample')
    row, sample = matches[0], matches_m[0]
    if (sample['user_id'] != row['user_id'] or sample['action'] != row['action']
            or not sample['user_id'] or not sample['action']):
        raise ValueError('Cohort/manifest identity or gloss differs')
    return cohort_path, manifest_path, row, sample


def checked_source_chain(dataset, sample_id, *, root=ROOT):
    cohort, manifest, row, sample = select(dataset, sample_id, root=root)
    replay_path = Path(row['isaac_output']) / 'replay_evidence.json'
    body_path = Path(row['body_output']) / 'result.json'
    hand_path = Path(row['retarget_output']) / 'result.json'
    replay, body, hand = (read(p) for p in (replay_path, body_path, hand_path))
    for report in (replay, body, hand):
        if (canonical_dataset(report['source_dataset']) != dataset
                or report['sample_id'] != sample_id or report['user_id'] != sample['user_id']
                or report.get('action', report.get('semantic_action')) != sample['action']):
            raise ValueError('Source report identity/gloss differs from cohort')
    n = row['frame_count']
    if (replay['status'] != 'PASS' or replay.get('full_sequence_replayed') is not True
            or any(replay[k] != n for k in ('source_frames', 'requested_frames', 'frames_written'))
            or replay.get('expected_actors') != ['left', 'right']):
        raise ValueError('Require complete previously passing two-hand replay')
    if (body['status'] != 'PASS_RGB_BODY_HANDS_ONLY'
            or hand['status'] != 'PASS_POSITION_IK_AND_URDF_FK'
            or hand['source_result_sha256'] != sha256(body_path)
            or Path(hand['body_source']).resolve() != body_path.resolve().parent
            or len(body['frames']) != n or hand['frame_count'] != n):
        raise ValueError('Body/hand source chain mismatch')
    expected_source = sample['provenance'].get('sha256', sample['provenance'].get('video_sha256'))
    source = verified({'path': body['source_video'], 'sha256': body['source_video_sha256']})
    if not expected_source or expected_source != sha256(source) or hand['source_video_sha256'] != expected_source:
        raise ValueError('Manifest/body/hand original video differs')
    motion = verified({'path': str(hand_path.parent / hand['output_file']), 'sha256': hand['output_sha256']})
    refs = [artifact(p) for p in (cohort, manifest, replay_path, body_path, hand_path, source, motion)]
    replay_sources = {str(verified(a)): a['sha256'] for a in replay['source_files']}
    for path in (body_path, hand_path, motion):
        if replay_sources.get(str(path.resolve())) != sha256(path):
            raise ValueError('Accepted replay does not bind the exact cached body/hand')
    refs += replay['source_files'] + list(replay['urdfs'].values())
    refs += [artifact(p) for p in replay['converted_assets'].values()]
    for ref in refs:
        verified(ref)
    with np.load(motion, allow_pickle=False) as z:
        indices = z['source_frame_indices'].copy()
        times = z['timestamps_seconds'].copy()
        if indices.shape != (n,) or indices.dtype.kind not in 'iu' or np.any(np.diff(indices) <= 0):
            raise ValueError('Invalid source frame order')
        if times.shape != (n,) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            raise ValueError('Invalid original presentation timestamps')
    source_ns = []
    for i, frame in enumerate(body['frames']):
        path = body_path.parent / frame['frame_file']
        if (path.resolve().parent != (body_path.parent / 'frames').resolve()
                or frame['local_frame_zero_based'] != i
                or frame['source_frame_zero_based'] != int(indices[i])):
            raise ValueError('Missing, reordered, or escaped cached source body frame')
        verified({'path': str(path), 'sha256': frame['sha256']})
        with np.load(path, allow_pickle=False) as z:
            if int(z['source_frame_index']) != int(indices[i]):
                raise ValueError('Cached source frame index differs')
            points, uv = z['keypoints_camera_m'], z['pred_keypoints_2d']
            if points.shape != (70, 3) or uv.shape != (70, 2) or not np.isfinite(points).all() or not np.isfinite(uv).all():
                raise ValueError('Malformed cached MHR70 body arrays')
            ns = int(z['source_timestamp_ns']) if 'source_timestamp_ns' in z else int(z['source_epoch_seconds'])*10**9+int(z['source_nanoseconds'])
            source_ns.append(ns)
        refs.append(artifact(path))
    source_times = (np.asarray(source_ns, np.int64) - source_ns[0]) / 1e9
    if not np.allclose(source_times, times, atol=1e-9, rtol=0):
        raise ValueError('Body and accepted hand clocks differ')
    fps = float(replay['source_fps'])
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('Invalid accepted playback clock')
    return {'dataset': dataset, 'sample_id': sample_id, 'user_id': sample['user_id'],
            'semantic_action': sample['action'], 'frames': n, 'fps': fps,
            'explicit_persona': sample.get('explicit_persona', {}), 'condition': sample.get('condition', {}),
            'replay': artifact(replay_path), 'body': artifact(body_path), 'hand': artifact(hand_path),
            'manifest': artifact(manifest), 'cohort': artifact(cohort),
            'source_artifacts': list({a['path']: a for a in refs}.values()),
            'existing_humanoid': str(root / 'data/processed/humanoid_source_pilot' /
                                      f'{dataset}_{sample_id}_attempt01/retarget_evidence.json')
                                    if sample_id == COHORTS[dataset][1] else None}


def inventory(output):
    rows = []
    for dataset, (path, _) in COHORTS.items():
        for row in read(ROOT/path)['samples']:
            try:
                chain = checked_source_chain(dataset, row['sample_id'])
                existing = chain['existing_humanoid']
                if existing:
                    loaded = load_humanoid_tracks(existing)
                    if loaded.frame_count != chain['frames'] or loaded.metadata['user_id'] != chain['user_id']:
                        raise ValueError('Existing humanoid differs from cached cohort')
                rows.append({k: v for k, v in chain.items() if k != 'source_artifacts'} |
                            {'status': 'REUSED_VERIFIED_HUMANOID' if existing else 'READY_CACHED_CPU_INPUTS',
                             'verified_source_artifact_count': len(chain['source_artifacts'])})
            except Exception as exc:
                rows.append({'dataset': dataset, 'sample_id': row['sample_id'], 'status': 'FAIL_SOURCE_CHECK',
                             'error': str(exc)})
    report = {'created_utc': datetime.now(timezone.utc).isoformat(), 'scope': 'original pilot10 per dataset only',
              'status': 'PASS_INPUT_INVENTORY' if all(x['status'] != 'FAIL_SOURCE_CHECK' for x in rows) else 'PARTIAL_INPUT_INVENTORY',
              'samples': rows, 'script': artifact(__file__), 'gpu_used': False,
              'new_model_inference': False, 'primary_metric': 'NOT_EVALUATED'}
    fresh_json(output, report)
    print(json.dumps({k: v for k, v in report.items() if k != 'samples'}, indent=2))
    return report


def fit(dataset, sample_id, attempt, offscreen_policy='reject'):
    if not re.fullmatch(r'attempt[0-9]{2,}', attempt):
        raise ValueError('Use an explicit fresh attemptNN')
    if offscreen_policy not in ('reject', 'explicit_model_inference'):
        raise ValueError('Unknown target visibility policy')
    if offscreen_policy == 'explicit_model_inference' and dataset != 'wlasl':
        raise ValueError('Explicit offscreen completion is currently scoped to WLASL only')
    chain = checked_source_chain(dataset, sample_id)
    if chain['existing_humanoid']:
        load_humanoid_tracks(chain['existing_humanoid'])
        raise ValueError('Existing first humanoid verified: reuse it instead of replacing it')
    base = ROOT/'data/processed/signing_humanoid_pilot10'/dataset/sample_id/attempt
    if base.exists():
        raise FileExistsError('Existing attempt is immutable; choose a new attempt number')
    base.mkdir(parents=True)
    driver_snapshot = base/'cohort_driver_snapshot.py'
    driver_snapshot.write_bytes(Path(__file__).read_bytes())
    manifest = base/'source_manifest.json'
    manifest.write_bytes(verified(chain['manifest']).read_bytes())
    source_record = base/'input_chain.json'
    fresh_json(source_record, chain)
    binding_path = base/'accepted_replay_binding.json'
    # Explicit provenance-only adapter, never a new replay or an invented scene.
    binding = {'schema': 'legacy_signing_replay_binding', 'accepted_replay': chain['replay'],
               'sample_manifest': artifact(manifest)}
    fresh_json(binding_path, binding)
    template = read(ROOT/'outputs/humanoid_source_pilot/wlasl_config.json')
    config = {k: template[k] for k in ('g1_asset_report', 'g1_converted_usd', 'mhr70_metadata', 'velocity_limit_urdf')}
    for ref in config.values():
        verified(ref)
    config.update(accepted_replay=artifact(binding_path), body_result=chain['body'],
                  hand_retarget_result=chain['hand'], camera_coordinates=chain['hand'],
                  max_nfev=120, wrist_position_gate_m=.02, wrist_rotation_gate_rad=.2,
                  source_cohort=chain['cohort'], input_chain=artifact(source_record),
                  offscreen_upper_target_policy=offscreen_policy,
                  visibility_scope='in-image eligibility only, not occlusion confidence; unobserved legs remain authored neutral')
    config_path = base/'humanoid_config.json'
    fresh_json(config_path, config)
    result = {'dataset': dataset, 'sample_id': sample_id, 'user_id': chain['user_id'],
              'semantic_action': chain['semantic_action'], 'frames': chain['frames'], 'fps': chain['fps'],
              'config': artifact(config_path), 'input_chain': artifact(source_record),
              'gpu_used': False, 'new_model_inference': False, 'scene_reconstruction': False,
              'primary_metric': {'name': 'personalized_goal_state_task_success', 'status': 'NOT_EVALUATED', 'value': None},
              'script': artifact(driver_snapshot)}
    try:
        before_tracks, _, eligible, _ = load_inputs(config)
        upper_ids = np.array([5, 6, 7, 8, 41, 62])
        inferred = np.any(~eligible[:, upper_ids], axis=1)
        visibility_path = base/'target_visibility.npz'
        np.savez_compressed(visibility_path, target_inside_image=eligible,
                            source_frame_indices=before_tracks.source_frame_indices,
                            upper_landmark_ids=upper_ids,
                            upper_target_inferred_outside_image=~eligible[:, upper_ids],
                            frames_with_inferred_upper_targets=inferred)
        result['target_visibility'] = {
            'artifact': artifact(visibility_path), 'policy': offscreen_policy,
            'meaning': 'Inside-image eligibility only, not occlusion confidence or measured anatomy',
            'upper_landmark_order': ['left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow', 'right_wrist', 'left_wrist'],
            'offscreen_frame_count': int(inferred.sum()),
            'offscreen_source_frame_ids': before_tracks.source_frame_indices[inferred].tolist(),
            'inferred_targets_not_source_observations': True,
            'lower_body_policy': 'If a leg is not eligible in every frame, its robot DOFs remain authored neutral; not reconstructed anatomy',
        }
        report = retarget(config_path, base/'humanoid')
        evidence = base/'humanoid/retarget_evidence.json'
        tracks = load_humanoid_tracks(evidence)
        if tracks.frame_count != chain['frames'] or tracks.fps != chain['fps']:
            raise ValueError('New humanoid changed source frame count or playback clock')
        for ref in chain['source_artifacts']:
            verified(ref)
        rendered = ROOT/'data/isaac/signing_humanoid_pilot10'/dataset/sample_id/attempt/'neutral_full'
        argv = [str(ROOT/'.venv-isaac6-v2d/bin/python'), str(ROOT/'scripts/render_humanoid_motion_only.py'),
                '--humanoid-evidence', str(evidence.resolve()), '--output', str(rendered)]
        overall = ('PARTIAL_MODEL_INFERRED_COMPLETION' if inferred.any()
                   else report['status'])
        result.update(status=overall, kinematic_fit_status=report['status'], evidence=artifact(evidence),
                      all_frame_fk_readback='PASS', original_inputs_unchanged=True,
                      target_fit_gate=report['target_fit_gate'],
                      diagnostics={k: v for k, v in report['diagnostics'].items() if k != 'fits'},
                      gpu_render_command=shlex.join(argv), gpu_render_started=False)
    except Exception as exc:
        result.update(status='FAIL_CPU_UPGRADE', error=str(exc), traceback=traceback.format_exc(),
                      gpu_render_started=False)
    fresh_json(base/'upgrade_evidence.json', result)
    print(json.dumps(result, indent=2))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='operation', required=True)
    inv = sub.add_parser('inventory'); inv.add_argument('--output', type=Path, required=True)
    run = sub.add_parser('fit'); run.add_argument('--dataset', choices=COHORTS, required=True)
    run.add_argument('--sample', required=True); run.add_argument('--attempt', required=True)
    run.add_argument('--offscreen-upper-target-policy', default='reject',
                     choices=('reject', 'explicit_model_inference'))
    args = p.parse_args()
    result = inventory(args.output) if args.operation == 'inventory' else fit(args.dataset, args.sample, args.attempt, args.offscreen_upper_target_policy)
    return 1 if str(result['status']).startswith('FAIL') else 0


if __name__ == '__main__':
    sys.exit(main())
