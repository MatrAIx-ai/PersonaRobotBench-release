"""Verify released source context reached actual component policy requests.

This complements the broker/action audit. It proves input binding only, never
source-persona success, learned style, or source-scene fidelity.
"""
import argparse
import hashlib
import json
from pathlib import Path

from component_source_context import load_context, prepare_context


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit(job):
    job = Path(job)
    prepared = json.loads((job / 'prepared.json').read_text(encoding='utf-8'))
    number = prepared['clip_id']
    bundle = load_context(job, number)
    if bundle != prepare_context(job, number):
        raise ValueError('Frozen bundle differs from independently reconstructed source metadata')
    expected = bundle['policy_context']
    requests = sorted((job / 'spool').glob('*/requests/*.json'))
    if not requests:
        raise ValueError('No actual policy requests; preparation is not execution evidence')
    hashes = {}
    for path in requests:
        request = json.loads(path.read_text(encoding='utf-8'))
        task = request.get('task', {})
        if (task.get('clip_id') != number
                or task.get('persona', {}).get('id') != prepared['persona']):
            raise ValueError('Request task/persona differs from frozen job')
        if (request.get('expected_model') != 'gpt-6-astra'
                or request.get('expected_reasoning_effort') != 'medium'):
            raise ValueError('Unexpected requested model or effort')
        if any(task.get(key) != value for key, value in expected.items()):
            raise ValueError('Policy source context is missing or differs from frozen metadata')
        if task.get('source_user_id') != expected['source_condition']['user_id']:
            raise ValueError('Legacy source user ID differs from frozen identity')
        hashes[path.relative_to(job).as_posix()] = sha(path)
    return dict(status='PASS_FROZEN_SOURCE_REQUEST_BINDING', clip_id=number,
                persona=prepared['persona'], request_count=len(requests),
                source_user_id=expected['source_condition']['user_id'],
                source_sample_id=expected['source_condition']['sample_id'],
                support_inventory_count=len(expected['source_user_support']),
                support_is_observed_history=False, source_persona='N/A',
                source_user_sha256=sha(job / 'source_user.json'),
                request_sha256=hashes,
                scope='Released metadata binding only; pair with broker/action audit and task checker.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--job', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    result = audit(args.job)
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'request_sha256'}))


if __name__ == '__main__':
    main()
