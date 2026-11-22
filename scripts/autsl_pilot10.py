#!/usr/bin/env python3
"""Bounded, resumable AUTSL hand reconstruction/replay for the selected ten.

Every invocation names one existing manifest sample. Explicit visual review is
required separately; executable checks never fabricate a visual-review PASS.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess

from rgb_first_body import ROOT, sha256
from signing_artifacts import verify_signing_source_chain, require_exact_replay_dependencies

BASE = ROOT / 'data/v2d/signing_first/autsl'


def require_complete_replay(replay, sample, body_frame_count, original_frame_count):
    if (replay.get('full_sequence_replayed') is not True
            or not replay['frames_written'] == replay['requested_frames']
               == replay['source_frames'] == body_frame_count == original_frame_count
            or replay.get('sample_id') != sample['sample_id']
            or replay.get('user_id') != sample['user_id']
            or replay.get('semantic_action') != sample['action']
            or replay.get('expected_actors') != ['left', 'right']
            or replay.get('object_name') is not None):
        raise ValueError('Replay is partial, has a mismatched identity/action, or fabricates an object')


def paths(sample_id):
    source = BASE / sample_id
    isaac = ROOT / 'data/isaac' / f'autsl_{sample_id}_native6_full'
    if sample_id == 'signer0_sample431':
        isaac = isaac.with_name(isaac.name + '_v2')
    return source, source / 'body_clip_run01', source / 'retarget_clip_run01', isaac


def refresh():
    manifest = ROOT / 'manifests/autsl.json'
    samples = json.loads(manifest.read_text())['samples']
    if len(samples) != 10:
        raise ValueError('Only the exact ten selected pilot entries are supported')
    rows = []
    for sample in samples:
        source, body, retarget, isaac = paths(sample['sample_id'])
        row = {key: sample[key] for key in ('sample_id', 'user_id', 'action')}
        row.update(body_output=str(body), retarget_output=str(retarget), isaac_output=str(isaac),
                   status='NOT_ATTEMPTED', source_video_sha256=sample['provenance']['sha256'])
        for name, directory, report in [('body', body, 'result.json'),
                                         ('retarget', retarget, 'result.json'),
                                         ('isaac', isaac, 'replay_evidence.json')]:
            path = directory / report
            if path.exists():
                evidence = json.loads(path.read_text())
                row[name + '_status'] = evidence['status']
                row[name + '_report_sha256'] = sha256(path)
                row['status'] = 'PARTIAL'
        if row.get('isaac_status') == 'PASS':
            chain = verify_signing_source_chain(sample, source, body, retarget)
            reconstructed = json.loads((body / 'result.json').read_text())
            retargeted = json.loads((retarget / 'result.json').read_text())
            if (reconstructed['sample_id'] != sample['sample_id']
                    or reconstructed['user_id'] != sample['user_id']
                    or reconstructed['source_video_sha256'] != row['source_video_sha256']
                    or reconstructed['action'] != sample['action']
                    or retargeted['source_result_sha256'] != sha256(body / 'result.json')
                    or retargeted['output_sha256'] != sha256(retarget / retargeted['output_file'])):
                raise ValueError('Reused body/hand outputs have mismatched source identity or hashes')
            video = isaac / 'replay.mp4'
            replay = json.loads((isaac / 'replay_evidence.json').read_text())
            original_count = chain['original_frame_count']
            require_complete_replay(replay, sample, len(reconstructed['frames']), original_count)
            require_exact_replay_dependencies(replay, chain['replay_dependencies'])
            review = isaac / 'visual_review.json'
            digest = sha256(video)
            if replay['video_sha256'] != digest:
                raise ValueError('Replay video changed after simulation checks')
            row.update(frame_count=replay['source_frames'], video_sha256=digest,
                       status='PENDING_VISUAL_REVIEW')
            if review.exists():
                reviewed = json.loads(review.read_text())
                row['visual_review_status'] = reviewed['status']
                if (reviewed['status'] == 'PASS' and reviewed['video_sha256'] == digest
                        and reviewed.get('decoded_frames') == replay['source_frames']):
                    row['status'] = 'PASS_TECHNICAL_REPLAY_ONLY'
        rows.append(row)
    result = {'created_utc': datetime.now(timezone.utc).isoformat(), 'dataset': 'AUTSL',
              'source_manifest': str(manifest), 'source_manifest_sha256': sha256(manifest),
              'selected_samples': 10, 'samples': rows,
              'passing_replays': sum(r['status'] == 'PASS_TECHNICAL_REPLAY_ONLY' for r in rows),
              'semantic_sign_correctness_evaluated': False,
              'personalized_goal_state_success_evaluated': False,
              'object_stage': 'NOT_APPLICABLE_SIGNING'}
    BASE.mkdir(parents=True, exist_ok=True)
    (BASE / 'pilot10_summary.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def run_command(python, script, arguments, log, overlay=None):
    env = os.environ.copy()
    env['OMNI_KIT_ACCEPT_EULA'] = 'YES'
    if overlay:
        env['PYTHONPATH'] = str(ROOT / overlay)
    with (ROOT / 'reports/logs' / log).open('x') as output:
        subprocess.run([str(ROOT / python), str(ROOT / 'scripts' / script), *map(str, arguments)],
                       cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT, check=True)


def run(args):
    initial = refresh()
    if args.refresh:
        print(json.dumps(initial, indent=2)); return
    sample = next(row for row in initial['samples'] if row['sample_id'] == args.sample)
    first = next(row for row in initial['samples'] if row['sample_id'] == 'signer0_sample431')
    if args.sample != first['sample_id'] and first['status'] != 'PASS_TECHNICAL_REPLAY_ONLY':
        raise ValueError('First selected sequence must pass before two additional samples')
    first_three = {'signer0_sample431', 'signer2_sample116', 'signer0_sample25'}
    if args.sample not in first_three and initial['passing_replays'] < 3:
        raise ValueError('One initial plus two additional distinct samples must pass visual review before expansion')
    source, body, retarget, isaac = paths(args.sample)
    if not source.exists():
        run_command('.venv-v2d/bin/python', 'signing_first_prepare.py',
                    ['--sample', args.sample, '--output', source], f'autsl_{args.sample}_prepare.log')
    stages = [
        (source / 'moge_clip_run01', '.venv-v2d/bin/python', 'rgb_first_moge_video.py',
         ['--source', source, '--output', source / 'moge_clip_run01'], 'moge', '.venv-rgb-moge-overlay'),
        (body, '.venv-v2d/bin/python', 'rgb_first_body.py',
         ['--source', source, '--frames', '0', '--output', body], 'body', '.venv-rgb-body-overlay'),
        (body / 'final_mhr', '.venv-v2d/bin/python', 'rgb_first_body_finalize.py',
         ['--source', body, '--output', body / 'final_mhr'], 'final_mhr', '.venv-rgb-body-overlay'),
        (retarget, '.venv-direct3d/bin/python', 'rgb_first_retarget.py',
         ['--body', body, '--output', retarget], 'retarget', None),
    ]
    for directory, python, script, parameters, label, overlay in stages:
        if not directory.exists():
            run_command(python, script, parameters, f'autsl_{args.sample}_{label}.log', overlay)
        result = directory / 'result.json'
        if not result.exists() or not json.loads(result.read_text())['status'].startswith('PASS'):
            raise ValueError(f'Existing failed/incomplete {label} attempt preserved: {directory}')
        refresh()
    if args.through == 'replay' and not isaac.exists():
        run_command('.venv-isaac6-v2d/bin/python', 'replay_signing_isaac6.py',
                    ['--v2d', ROOT.parent / 'video_to_data', '--motion', retarget, '--output', isaac],
                    f'autsl_{args.sample}_isaac_full.log')
    final = refresh()
    print(json.dumps(next(r for r in final['samples'] if r['sample_id'] == args.sample), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample')
    parser.add_argument('--through', choices=['retarget', 'replay'], default='retarget')
    parser.add_argument('--refresh', action='store_true')
    arguments = parser.parse_args()
    if not arguments.refresh and not arguments.sample:
        parser.error('--sample is required unless refreshing evidence')
    run(arguments)
