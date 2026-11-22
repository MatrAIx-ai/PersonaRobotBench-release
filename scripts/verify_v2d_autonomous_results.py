"""Verify portable evidence and optionally replay all 51 original CPU checkers.

This does not rerun physics, decode missing videos, or recompute persona/physical
quality without full trajectories. Preserved real task FAILs are expected.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile


def read(p):
    return json.loads(p.read_text())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify(root, check_original=False, check_preparation=False):
    root = root.resolve()
    manifest = read(root / 'bundle_manifest.json')
    for name, expected in manifest['files'].items():
        p = (root / name).resolve()
        if not p.is_relative_to(root) or digest(p) != expected:
            raise ValueError(f'Bundle hash mismatch: {name}')
    summary = read(root / 'summary.json')
    matrix = read(root / 'matrix_evidence_audit.json')
    if len(summary['episodes']) != 51 or matrix['verified_episodes'] != 51 or matrix['status'] != 'PASS':
        raise ValueError('Incomplete matrix')
    cases, expected, calls = [], {}, 0
    expected_criteria = set()
    identities = set()
    for e in summary['episodes']:
        ep = root / e['path']
        name = e['condition'] + '_' + str(e['clip'])
        if name in identities:
            raise ValueError('Duplicate condition/clip')
        identities.add(name)
        audit = read(ep / 'autonomous_evidence_audit.json')
        if audit['status'] != 'PASS' or audit['outcomes'] != e['outcomes']:
            raise ValueError('Episode audit mismatch')
        for path in e['payloads']:
            d = root / path
            receipt = read(d / 'receipt_summary.json')
            if receipt['model'] != 'gpt-6-astra' or receipt['reasoning_effort'] != 'medium':
                raise ValueError('Unexpected inference metadata')
            rejected = next((r for r in audit.get('rejected_inferences', []) if r['request_id'] == receipt['request_id']), None)
            if rejected:
                if receipt['status'] != 'failed' or rejected['executed_actions'] != 0 or receipt['original_invocation_sha256'] != rejected['invocation_sha256']:
                    raise ValueError('Rejected inference binding mismatch')
            elif receipt['status'] != 'inference_complete':
                raise ValueError('Unexplained failed inference')
            else:
                accepted = next((r for r in audit['receipts'] if r['request_id'] == receipt['request_id']), None)
                if not accepted or any(receipt[k] != accepted[k] for k in ('request_sha256', 'response_sha256')):
                    raise ValueError('Receipt differs from original episode audit')
            for filename, field in [('request.json', 'request_sha256'), ('response.json', 'response_sha256'), ('prompt.txt', 'prompt_sha256')]:
                if digest(d / filename) != (receipt.get(field) or (rejected or {}).get(field)):
                    raise ValueError('Model payload hash mismatch')
            calls += 1
        if len(e['payloads']) != e['model_calls']:
            raise ValueError('Model count mismatch')
        if (ep / 'replay/replay.mp4').exists() and digest(ep / 'replay/replay.mp4') != audit['video']['video_sha256']:
            raise ValueError('Video hash mismatch')
        expected_criteria.add(read(ep / 'physics/original_checker_report.json')['criteria_sha256'])
        cases.append(dict(name=name, config=read(ep / 'physics/checker_config.json'),
                          measurements=read(ep / 'physics/checker_measurements.json'), mode='strict'))
        expected[name] = e['outcomes']['original_checker']
    if calls != 219:
        raise ValueError(f'Unexpected call count: {calls}')
    if check_preparation:
        from prepare_autonomous_astra import prepare_autonomous, ORDER
        with tempfile.TemporaryDirectory(prefix='v2d-preparation-') as tmp:
            for clip in ORDER:
                prepared = prepare_autonomous(clip, Path(tmp) / f'clip_{clip}', link_resources=True)
                for e in summary['episodes']:
                    if e['clip'] == clip:
                        recorded = read(root / e['path'] / 'manifest.json')['source']['source_files']
                        if prepared['source_files'] != recorded:
                            raise ValueError(f'Generated source differs from final run: {clip}')
    if check_original:
        with tempfile.TemporaryDirectory(prefix='v2d-checker-') as tmp:
            temp = Path(tmp).resolve()
            with tarfile.open(root / 'original_checker.tar.gz') as archive:
                for member in archive.getmembers():
                    if not (temp / member.name).resolve().is_relative_to(temp) or not member.isfile():
                        raise ValueError('Unsafe checker archive member')
                # Every member above is a regular file confined to the fresh directory.
                archive.extractall(temp)
            (temp / 'cases.json').write_text(json.dumps(cases))
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
            result = subprocess.run([sys.executable, '-m', 'pytest', 'rules', '--cases', str(temp / 'cases.json'),
                                     '--success-report', str(temp / 'report.json'), '-q', '-p', 'no:cacheprovider'],
                                    cwd=temp, env=env, capture_output=True, text=True)
            if result.returncode not in (0, 1) or not (temp / 'report.json').exists():
                raise RuntimeError(result.stdout + result.stderr)
            report = read(temp / 'report.json')
            if expected_criteria != {report['criteria_sha256']}:
                raise ValueError('Original checker source fingerprint changed')
            actual = {k: v['status'] for k, v in report['results'].items()}
            if not report['session_complete'] or actual != expected:
                raise ValueError(f'Original checker outcomes changed: {actual}')
    return dict(status='PASS', episodes=51, model_calls=calls, original_checker_recomputed=bool(check_original),
                prepared_source_matches=bool(check_preparation),
                scope='Export integrity and optional original checker replay; not fresh simulation or full trajectory audit.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1] / 'reports/v2d_autonomous_20261017')
    p.add_argument('--check-original', action='store_true')
    p.add_argument('--check-preparation', action='store_true')
    a = p.parse_args()
    print(json.dumps(verify(a.root, a.check_original, a.check_preparation)))
