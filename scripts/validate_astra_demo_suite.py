"""Audit the published eight-task demo suite without simulation or model calls.

Checks published media, archive member hashes and the original recorded sources;
then runs the task-family auditor on safely extracted, unchanged evidence. The
auditors re-score native traces, check the opposite persona, model/sensor records,
physics clocks and video decoding. Original evidence is never overwritten.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / 'docs/assets/astra_task_demos'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unpack(archive, member_manifest, destination):
    expected = {entry['path']: entry for entry in member_manifest}
    if len(expected) != len(member_manifest):
        raise ValueError('Duplicate archive manifest paths')
    destination = destination.resolve()
    with tarfile.open(archive, 'r:gz') as stream:
        seen = set()
        total_bytes = 0
        for member in stream:
            relative = PurePosixPath(member.name)
            total_bytes += member.size
            if len(seen) >= len(expected) or total_bytes > 512 * 1024**2:
                raise ValueError('Unexpected archive size or member count')
            if (not member.isfile() or relative.is_absolute() or '..' in relative.parts
                    or '\\' in member.name or ':' in member.name or member.name in seen
                    or not relative.parts or relative.as_posix() != member.name):
                raise ValueError('Unsafe or duplicate archive member: ' + member.name)
            seen.add(member.name)
            item = expected.get(member.name)
            if item is None or member.size != item['bytes']:
                raise ValueError('Archive member is not in the size manifest')
            data = stream.extractfile(member).read()
            if hashlib.sha256(data).hexdigest() != item['sha256']:
                raise ValueError('Archive member digest mismatch: ' + member.name)
            target = destination.joinpath(*relative.parts)
            if not target.resolve().is_relative_to(destination) or target.exists():
                raise ValueError('Unsafe existing extraction target: ' + member.name)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        if seen != set(expected):
            raise ValueError('Archive members differ from the manifest')


def check_video(path, frames, fps):
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - fps) > 1e-6:
        raise ValueError('Video cannot be opened or has the wrong frame rate')
    count = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame.shape != (1080, 1920, 3):
            raise ValueError('Unexpected frame dimensions')
        count += 1
    cap.release()
    if count != frames:
        raise ValueError(f'Video frame count differs: {path.name}: {count} != {frames}')
    return {'frames': count, 'fps': fps, 'duration_s': count / fps}


def main():
    if not __debug__:
        raise RuntimeError('Run audits without Python -O / PYTHONOPTIMIZE')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', help='Task package name; default: all eight')
    parser.add_argument('--output', type=Path, help='Optional new JSON report path')
    parser.add_argument('--media-only', action='store_true', help='Check video/archive integrity; skip native replay audits')
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error('--output must not overwrite an existing report')
    manifest = read(MEDIA / 'manifest.json')
    tasks = [t for t in manifest['tasks'] if not args.task or t['package'] == args.task]
    if not tasks:
        parser.error('Unknown task package')
    results = []
    for task in tasks:
        print('Checking', task['package'], flush=True)
        frames = sum(e['frames'] for e in task['episodes'])
        full = MEDIA / task['full_video']
        if sha(full) != task['full_video_sha256']:
            raise ValueError('Combined movie digest changed')
        check_video(full, frames, task['fps'])
        overview = task.get('overview')
        if overview:
            video = MEDIA / overview['file']
            if sha(video) != overview['sha256']:
                raise ValueError('Overview digest changed')
            check_video(video, overview['frames'], overview['fps'])
        pair_hashes = {e['initial_trace_state_sha256'] for e in task['episodes']}
        if len(pair_hashes) != 1:
            raise ValueError('Initial recorded states differ across personas')
        for episode in task['episodes']:
            video = MEDIA / episode['video']
            if sha(video) != episode['video_sha256']:
                raise ValueError('Original movie digest changed')
            archive = MEDIA / episode['evidence']
            if sha(archive) != episode['evidence_sha256']:
                raise ValueError('Evidence archive digest changed')
            with tempfile.TemporaryDirectory(prefix='astra-demo-audit-') as name:
                extracted = Path(name)
                unpack(archive, read(MEDIA / episode['member_manifest']), extracted)
                run = extracted / 'evidence' / episode['run']
                before = sha(run / 'independent_verification.json')
                result = {'task': task['package'], 'persona': episode['persona'], 'archive_members_verified': True}
                if args.media_only:
                    result['video'] = check_video(video, episode['frames'], episode['fps'])
                else:
                    tid = task['recorded_task_id']
                    family = 'vision' if tid in (18, 111) else 'simple' if tid in (68, 110) else 'plan'
                    command = [sys.executable, '-B', '-X', 'utf8', str(ROOT / f'scripts/astra_demo_audit_{family}.py'),
                               '--repo', str(ROOT), '--media-dir', str(video.parent),
                               '--source-overrides', str(extracted / 'source_overrides'), str(run)]
                    process = subprocess.run(command, capture_output=True, text=True, encoding='utf-8')
                    if process.returncode:
                        raise RuntimeError(process.stdout + '\n' + process.stderr)
                    result['native_audit'] = json.loads(process.stdout.strip().splitlines()[-1])
                    native = result['native_audit']
                    if (native['success'] is not True or native['opposite_persona_success'] is not False
                            or native['task'] != tid or native['persona'] != episode['persona']
                            or native['initial_trace_state_sha256'] != episode['initial_trace_state_sha256']
                            or native['native_checks'] != episode['native_checks']
                            or native['runtime_checks'] != episode['runtime_checks']
                            or native['inference_calls'] != episode['inference_calls']):
                        raise ValueError('Recomputed native audit differs from the publication manifest')
                if sha(run / 'independent_verification.json') != before:
                    raise ValueError('Auditor overwrote source evidence')
                results.append(result)
                print('Passed', task['package'], episode['persona'], flush=True)
    summary = {'passed': True, 'task_count': len(tasks), 'episode_count': len(results),
               'media_only': args.media_only, 'new_simulation_or_model_calls': False,
               'validation_scope': 'Historical selected episodes; current native re-score, no new physics rollout',
               'results': results}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'results'}))


if __name__ == '__main__':
    main()
