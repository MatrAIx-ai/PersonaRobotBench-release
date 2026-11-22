"""Dispatch preflighted batches with bounded concurrency; never retry episodes.

All underlying Isaac commands retain their shared GPU lock. This scheduler
overlaps CPU review and preparation, and does not grant concurrent GPU access.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time


def read(path):
    return json.loads(Path(path).read_text())


def live_batch_owner_matches(job, owner_pid, workspace):
    """Compare script paths after resolving relative argv against process cwd."""
    process = Path('/proc')/str(owner_pid)
    try:
        arguments = process.joinpath('cmdline').read_bytes().split(b'\0')
        cwd = process.joinpath('cwd').resolve(strict=True)
    except (FileNotFoundError, ProcessLookupError):
        return False
    expected = Path(job['script'])
    if not expected.is_absolute():
        expected = Path(workspace)/expected
    expected = expected.resolve()
    for raw in arguments[1:]:
        argument = raw.decode(errors='surrogateescape')
        if not argument.endswith('.py'):
            continue
        candidate = Path(argument)
        if not candidate.is_absolute():
            candidate = cwd/candidate
        if candidate.resolve() == expected:
            return True
    return False


def reviewed_dispatch_release(config, manifest_sha256):
    """A revised instrumentation variant waits for an explicit technical review."""
    if not config.get('release_receipt'):
        return True
    path = Path(config['release_receipt'])
    if not path.exists():
        return False
    receipt = read(path)
    if (receipt.get('status') != 'REVIEWED_PENDING_BATCHES_RELEASED'
            or receipt.get('reviewer_accepts') is not True
            or receipt.get('dispatch_manifest_sha256') != manifest_sha256
            or not receipt.get('qualification_evidence')):
        raise RuntimeError('Dispatch technical review belongs to another manifest')
    for evidence in receipt.get('qualification_evidence', []):
        if hashlib.sha256(Path(evidence['path']).read_bytes()).hexdigest() != evidence['sha256']:
            raise RuntimeError('Reviewed dispatch qualification evidence changed')
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    config = read(args.manifest)
    manifest_sha256 = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    journal = Path(config['journal'])
    # Exclusive creation prevents duplicate dispatchers even before imports or
    # process launches. A failed dispatcher needs inspection, never auto-retry.
    with journal.open('x') as stream:
        json.dump(dict(status='STARTING', owner_pid=os.getpid()), stream)
    state = dict(status='RUNNING', owner_pid=os.getpid(), launched=[], samples=[])
    jobs = list(config['existing_batches'])
    pending = list(config['pending_batches'])
    children = []

    def save():
        temporary = journal.with_suffix('.next')
        temporary.write_text(json.dumps(state, indent=2)+'\n')
        temporary.replace(journal)

    try:
        while True:
            active = 0
            for job in jobs:
                report = Path(job['report'])
                status_path = report/'batch_status.json'
                if not status_path.exists():
                    if not Path(f"/proc/{job['owner_pid']}").exists():
                        raise RuntimeError('Batch vanished before status: '+str(report))
                    active += 1
                    continue
                status = read(status_path)
                if status['owner_pid'] != job['owner_pid']:
                    raise RuntimeError('Batch owner differs from dispatch receipt: '+str(report))
                if status['status'] == 'FAILED_NEEDS_INSPECTION':
                    raise RuntimeError('Underlying batch failed: '+str(report))
                if status['status'] != 'COMPLETE_TECHNICAL_EVIDENCE':
                    if not live_batch_owner_matches(job, status['owner_pid'], config['workspace']):
                        raise RuntimeError('Batch owner missing or reused: '+str(report))
                    active += 1
                if job.get('prepare_samples'):
                    for number in job['ids']:
                        case = report/f'clip_{number}'
                        if not (case/'replay_audit.json').exists() or (case/'review6_indices.json').exists():
                            continue
                        with (case/'sample_preparation.log').open('x') as stream:
                            subprocess.run([config['cpu_python'], config['sample_script'],
                                            '--case', str(case)], stdout=stream,
                                           stderr=subprocess.STDOUT, check=True)
                        state['samples'].append(number)
                        save()
            released = reviewed_dispatch_release(config, manifest_sha256)
            state['dispatch_release'] = 'RELEASED' if released else 'WAITING_FOR_MAIN_TECHNICAL_REVIEW'
            if pending and active < config['maximum_active_batches'] and released:
                if shutil.disk_usage(config['workspace']).free < config['minimum_free_bytes']:
                    raise RuntimeError('Disk reserve reached; active jobs left running, dispatch stopped')
                job = pending[0]
                script = Path(job['script'])
                if hashlib.sha256(script.read_bytes()).hexdigest() != job['pipeline_sha256']:
                    raise RuntimeError('Prepared pipeline changed: '+str(script))
                if (Path(job['report'])/'batch_status.json').exists():
                    raise RuntimeError('Pending batch already started: '+str(script))
                env = os.environ.copy()
                env['PYTHONPATH'] = config['workspace']
                with (Path(job['report'])/'dispatcher.log').open('x') as stream:
                    child = subprocess.Popen([config['cpu_python'], str(script)], env=env,
                                             stdout=stream, stderr=subprocess.STDOUT)
                children.append(child)
                job = dict(job, owner_pid=child.pid, prepare_samples=True)
                jobs.append(job)
                pending.pop(0)
                state['launched'].append(job)
                save()
                continue
            state.update(active_batches=active, pending_batches=len(pending))
            save()
            if not pending and not active:
                state['status'] = 'ALL_TECHNICAL_BATCHES_COMPLETE_REVIEW_AND_DELIVERY_PENDING'
                save()
                return
            time.sleep(5)
    except BaseException as error:
        state.update(status='STOPPED_NEEDS_INSPECTION_NO_RETRY', error=repr(error))
        save()
        raise


if __name__ == '__main__':
    main()
