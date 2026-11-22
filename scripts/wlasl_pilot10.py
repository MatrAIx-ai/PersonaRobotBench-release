#!/usr/bin/env python3
"""Run the exact ten selected WLASL clips through the existing signing route.

One reviewed first sample, then two more reviewed samples, precede expansion.
Source IDs, gloss/variation, split and original presentation clocks are retained.
Visual review is supplied separately; this runner never fabricates a review.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from autsl_pilot10 import run_command, require_complete_replay
from rgb_first_body import ROOT, sha256
from signing_artifacts import verify_signing_source_chain, require_exact_replay_dependencies

BASE = ROOT / 'data/v2d/signing_first/wlasl'
INITIAL = '07069'
NEXT_TWO = {'07068', '24946'}


def paths(sample_id):
    source = BASE / sample_id
    return (source, source / 'body_clip_run01', source / 'retarget_clip_run01',
            ROOT / 'data/isaac' / f'wlasl_{sample_id}_native6_full')


def verify_retained(sample, source, body, retarget, isaac):
    """Verify immutable source metadata, then the shared full artifact chain."""
    descriptor = source / 'selected_cameras_1.json'
    if not descriptor.exists():
        return None
    prepared = json.loads(descriptor.read_text())
    manifest = ROOT / 'manifests/wlasl.json'
    if (prepared['source_sample'] != sample
            or prepared['source_manifest_sha256'] != sha256(manifest)):
        raise ValueError('Prepared source record/manifest changed')
    view = prepared['views'][0]
    expected = sample['provenance']['video_sha256']
    if sha256(view['video_file']) != expected or view['video_sha256'] != expected:
        raise ValueError('Original source video changed')
    if sha256(view['selected_timestamps_file']) != view['selected_timestamps_sha256']:
        raise ValueError('Original source timestamp sidecar changed')
    body_file = body / 'result.json'
    if body_file.exists():
        result = json.loads(body_file.read_text())
        if (result['source_descriptor_sha256'] != sha256(descriptor)
                or result['source_video_sha256'] != expected):
            raise ValueError('Body reconstruction source changed')
        for frame in result['frames']:
            if sha256(body / frame['frame_file']) != frame['sha256']:
                raise ValueError('Body prediction frame changed')
    retarget_file = retarget / 'result.json'
    if not retarget_file.exists():
        return None
    chain = verify_signing_source_chain(sample, source, body, retarget)
    replay_file = isaac / 'replay_evidence.json'
    if replay_file.exists():
        replay = json.loads(replay_file.read_text())
        require_exact_replay_dependencies(replay, chain['replay_dependencies'])
        require_complete_replay(replay, sample, len(chain['body_report']['frames']),
                                chain['original_frame_count'])
        for item in replay.get('urdfs', {}).values():
            if sha256(item['path']) != item['sha256']:
                raise ValueError('Replay robot URDF changed')
    return chain['original_frame_count']


def refresh():
    manifest = ROOT / 'manifests/wlasl.json'
    samples = json.loads(manifest.read_text())['samples']
    if len(samples) != 10 or len({s['sample_id'] for s in samples}) != 10:
        raise ValueError('Require exactly ten unique selected WLASL manifest records')
    rows = []
    for sample in samples:
        source, body, retarget, isaac = paths(sample['sample_id'])
        source_count = verify_retained(sample, source, body, retarget, isaac)
        row = {key: sample[key] for key in ('sample_id', 'user_id', 'action')}
        row.update(condition=sample['condition'],
                   released_split=sample['provenance']['source_record']['split'],
                   body_output=str(body), retarget_output=str(retarget), isaac_output=str(isaac),
                   source_video_sha256=sample['provenance']['video_sha256'], status='NOT_ATTEMPTED')
        for label, directory, filename in [('body', body, 'result.json'),
                                            ('retarget', retarget, 'result.json'),
                                            ('isaac', isaac, 'replay_evidence.json')]:
            report = directory / filename
            if report.exists():
                evidence = json.loads(report.read_text())
                if (evidence.get('sample_id') != row['sample_id']
                        or evidence.get('user_id') != row['user_id']
                        or evidence.get('action', evidence.get('semantic_action')) != row['action']):
                    raise ValueError(f'Mismatched source identity in {report}')
                row[label + '_status'] = evidence['status']
                row[label + '_report_sha256'] = sha256(report)
                row['status'] = 'PARTIAL'
        if row.get('isaac_status') == 'PASS':
            replay = json.loads((isaac / 'replay_evidence.json').read_text())
            video_hash = sha256(isaac / 'replay.mp4')
            if (replay['video_sha256'] != video_hash or not replay['full_sequence_replayed']
                    or not replay['frames_written'] == replay['requested_frames']
                    == replay['source_frames'] == source_count):
                raise ValueError('Replay is changed or incomplete')
            row.update(frame_count=replay['source_frames'], source_fps=replay['source_fps'],
                       video_sha256=video_hash, status='PENDING_VISUAL_REVIEW')
            review = isaac / 'visual_review.json'
            if review.exists():
                reviewed = json.loads(review.read_text())
                row['visual_review_status'] = reviewed['status']
                if (reviewed['status'] == 'PASS' and reviewed['video_sha256'] == video_hash
                        and reviewed.get('decoded_frames') == source_count):
                    row['status'] = 'PASS_TECHNICAL_REPLAY_ONLY'
        rows.append(row)
    result = {'created_utc': datetime.now(timezone.utc).isoformat(), 'dataset': 'WLASL',
              'source_manifest_sha256': sha256(manifest),
              'selected_samples': 10, 'samples': rows,
              'passing_replays': sum(r['status'] == 'PASS_TECHNICAL_REPLAY_ONLY' for r in rows),
              'semantic_sign_correctness_evaluated': False,
              'personalized_goal_state_success_evaluated': False,
              'object_stage': 'NOT_APPLICABLE_SIGNING'}
    BASE.mkdir(parents=True, exist_ok=True)
    (BASE / 'pilot10_summary.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def run(args):
    initial = refresh()
    if args.refresh:
        print(json.dumps(initial, indent=2)); return
    selected = {row['sample_id'] for row in initial['samples']}
    if args.sample not in selected:
        raise ValueError('Sample must be one of the exact ten selected manifest IDs')
    passed = {row['sample_id'] for row in initial['samples']
              if row['status'] == 'PASS_TECHNICAL_REPLAY_ONLY'}
    if args.sample in NEXT_TWO and INITIAL not in passed:
        raise ValueError('The first sample must pass full replay and visual review before the next two')
    if args.sample not in NEXT_TWO | {INITIAL} and not (NEXT_TWO | {INITIAL}) <= passed:
        raise ValueError('First plus two additional samples must pass before expansion')
    source, body, retarget, isaac = paths(args.sample)
    if not source.exists():
        run_command('.venv-v2d/bin/python', 'signing_first_prepare.py',
                    ['--dataset', 'wlasl', '--sample', args.sample, '--output', source],
                    f'wlasl_{args.sample}_prepare.log')
    stages = [
        (source / 'moge_clip_run01', '.venv-v2d/bin/python', 'rgb_first_moge_video.py',
         ['--source', source, '--output', source / 'moge_clip_run01'], 'moge',
         '.venv-rgb-moge-overlay', 'PASS_CLIP_DEPTH_AND_INTRINSICS_ONLY'),
        (body, '.venv-v2d/bin/python', 'rgb_first_body.py',
         ['--source', source, '--frames', '0', '--output', body], 'body',
         '.venv-rgb-body-overlay', 'PASS_RGB_BODY_HANDS_ONLY'),
        (body / 'final_mhr', '.venv-v2d/bin/python', 'rgb_first_body_finalize.py',
         ['--source', body, '--output', body / 'final_mhr'], 'final_mhr',
         '.venv-rgb-body-overlay', 'PASS_EXACT_FINAL_MHR_JOINT_FRAMES'),
        (retarget, '.venv-direct3d/bin/python', 'rgb_first_retarget.py',
         ['--body', body, '--output', retarget], 'retarget', None, 'PASS_POSITION_IK_AND_URDF_FK'),
    ]
    for directory, python, script, parameters, label, overlay, expected in stages:
        if not directory.exists():
            run_command(python, script, parameters, f'wlasl_{args.sample}_{label}.log', overlay)
        result = directory / 'result.json'
        if not result.exists() or json.loads(result.read_text())['status'] != expected:
            raise ValueError(f'Existing failed/incomplete {label} attempt preserved: {directory}')
        refresh()
    if args.through == 'replay' and not isaac.exists():
        run_command('.venv-isaac6-v2d/bin/python', 'replay_signing_isaac6.py',
                    ['--v2d', ROOT.parent / 'video_to_data', '--motion', retarget, '--output', isaac],
                    f'wlasl_{args.sample}_isaac_full.log')
    final = refresh()
    print(json.dumps(next(row for row in final['samples'] if row['sample_id'] == args.sample), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample')
    parser.add_argument('--through', choices=['retarget', 'replay'], default='retarget')
    parser.add_argument('--refresh', action='store_true')
    arguments = parser.parse_args()
    if not arguments.refresh and not arguments.sample:
        parser.error('--sample is required unless refreshing evidence')
    run(arguments)
