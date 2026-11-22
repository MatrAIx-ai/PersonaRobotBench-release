#!/usr/bin/env python3
"""Run a bounded, resumable NTU/Gait Isaac queue from verified CPU results.

The default is a plan. Actual execution holds the shared GPU lock per sample,
preserves failed attempts, verifies every source/frame/hash and fully decodes
the video. Numeric/render completion never implies visual or task success.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import subprocess
import time

from batch100_direct_motion import ROOT, read, ref, sha, validate_rows, verify_fit, write
from scale100_grounding import qc


def verify_render(row, fit_path, fit, directory):
    evidence = read(directory / 'replay_evidence.json')
    if any(evidence.get(k) != row[k] for k in ('sample_id', 'user_id', 'action')):
        raise ValueError('Replay identity/action differs from original sample')
    if (evidence.get('status') != 'PASS' or evidence.get('full_sequence_replayed') is not True
            or evidence.get('frames_written') != row['num_frames']
            or evidence.get('source_frames') != row['num_frames']
            or evidence.get('motion_sha256') != fit['motion_sha256']
            or evidence.get('retarget_result_sha256') != sha(fit_path)):
        raise ValueError('Incomplete or unbound replay')
    if sha(directory / 'replay.mp4') != evidence['video_sha256']:
        raise ValueError('Replay video hash mismatch')
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--queue', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--max-new', type=int, default=2)
    parser.add_argument('--timeout-seconds', type=int, default=600)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.max_new <= 90 or not 30 <= args.timeout_seconds <= 3600:
        parser.error('Require max-new 0..90 and timeout 30..3600 seconds')
    plan = read(args.queue)
    dataset = plan['dataset']
    if dataset not in ('ntu120', 'gait3d'):
        raise ValueError('Only source-verified NTU/Gait queues are supported')
    manifest = Path(plan['manifest']['path'])
    if sha(manifest) != plan['manifest']['sha256']:
        raise ValueError('Frozen source manifest changed')
    rows = {r['sample_id']: r for r in validate_rows(dataset, read(manifest)['samples'])}
    state = {'dataset': dataset, 'queue': ref(args.queue), 'manifest': plan['manifest'],
             'started_utc': datetime.now(timezone.utc).isoformat(), 'new_gpu_executions': 0,
             'samples': [], 'status': 'RUNNING' if args.execute else 'PLAN',
             'primary_metric': {'name': 'personalized_goal_state_task_success',
                                'status': 'NOT_EVALUATED', 'value': None},
             'source_environment_reconstructed': False, 'physics_evaluated': False}
    jobs = plan['gpu_jobs']
    if len({j['sample_id'] for j in jobs}) != len(jobs):
        raise ValueError('Duplicate jobs')
    for job in jobs:
        sid = job['sample_id']
        row = rows[sid]
        item = {'sample_id': sid, 'user_id': row['user_id'], 'frames': row['num_frames'],
                'status': 'NOT_ATTEMPTED'}
        state['samples'].append(item)
        try:
            fit_path = Path(job['retarget']['path'])
            if sha(fit_path) != job['retarget']['sha256']:
                raise ValueError('Retarget result changed after queue construction')
            fit = verify_fit(dataset, row, fit_path)
            output = Path(job['output']).resolve()
            expected_parent = (ROOT / f'data/isaac/{dataset}_scale100/{sid}').resolve()
            if output.parent != expected_parent:
                raise ValueError('Unexpected output directory')
            command = [str(ROOT / '.venv-isaac6-v2d/bin/python'), str(ROOT / 'scripts' /
                       ('replay_ntu_g1_isaac6.py' if dataset == 'ntu120' else 'replay_gait3d_g1_isaac6.py')),
                       '--retarget-result', str(fit_path), '--output', str(output)]
            if not output.exists() and args.execute and state['new_gpu_executions'] < args.max_new:
                output.parent.mkdir(parents=True, exist_ok=True)
                lockpath = ROOT / 'outputs/scale100/isaac_queue.lock'
                lockpath.parent.mkdir(parents=True, exist_ok=True)
                with lockpath.open('a') as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    if output.exists():
                        raise FileExistsError('Another worker created this attempt')
                    env = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                               OPENBLAS_NUM_THREADS='2', OMNI_KIT_ACCEPT_EULA='YES')
                    log = output.parent / (output.name + '_queue_replay.log')
                    started = time.monotonic()
                    state['new_gpu_executions'] += 1
                    item.update(status='RUNNING', log=str(log))
                    write(args.report, state)
                    with log.open('x') as stream:
                        process = subprocess.run(command, cwd=ROOT, env=env, stdout=stream,
                                                 stderr=subprocess.STDOUT, timeout=args.timeout_seconds)
                    item.update(returncode=process.returncode, wall_seconds=time.monotonic()-started)
                    if process.returncode:
                        raise RuntimeError('Isaac process failed; see retained log')
            if output.exists():
                evidence = verify_render(row, fit_path, fit, output)
                media = qc(output, row['num_frames'])
                item.update(status='PASS_REPLAY_VISUAL_PENDING', replay=ref(output/'replay_evidence.json'),
                            video_sha256=evidence['video_sha256'], media=media)
                review_path = output / 'visual_review.json'
                if review_path.exists():
                    review = read(review_path)
                    if review.get('status') == 'PASS' and review.get('video_sha256') == evidence['video_sha256']:
                        item.update(status='PASS_REPLAY_WITH_SCOPED_VISUAL_REVIEW', visual_review=ref(review_path))
            else:
                item['command'] = command
        except Exception as exc:
            item.update(status='FAIL_RETAINED', error_type=type(exc).__name__, error=str(exc))
            state['status'] = 'STOPPED_AFTER_FAILURE'
            write(args.report, state)
            print(f'{dataset} {sid}: FAIL_RETAINED', flush=True)
            return 1
        write(args.report, state)
        print(f'{dataset} {sid}: {item["status"]}', flush=True)
    state['counts'] = dict(Counter(s['status'] for s in state['samples']))
    state['status'] = 'BOUNDED_QUEUE_COMPLETE' if args.execute else 'PLAN'
    state['finished_utc'] = datetime.now(timezone.utc).isoformat()
    write(args.report, state)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
