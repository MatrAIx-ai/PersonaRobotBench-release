"""Test double for the broker's file protocol: answers driver requests from a fixed plan.

Exercises the driver's planner path (request files, schema, receipt validation,
action execution) without any model. Its output is a plumbing check, never an
episode: receipts carry `fixture` and the plan is written here.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

MODEL = 'gpt-6-astra'
EFFORT = 'medium'


def action(skill, speed=0., lateral=0., yaw=0., duration=.1):
    return dict(action=dict(skill=skill, speed_m_s=speed, lateral_m_s=lateral, yaw_rate_rad_s=yaw, duration_s=duration))


PLAN = [[action('walk', .5, duration=5.), action('walk', .5, duration=5.)], [action('done')]]


def answer(request_path, steps):
    raw = request_path.read_bytes()
    request = json.loads(raw)
    response = dict(request_id=request['request_id'], model=MODEL, reasoning_effort=EFFORT,
                    rationale='Fixture plan, no inference.', steps=steps)
    response_raw = json.dumps(response).encode()
    folder = request_path.parent.parent/'responses'
    folder.mkdir(exist_ok=True)
    receipt = dict(fixture='scripted spool test; no model inference', request_id=request['request_id'], model=MODEL,
                   reasoning_effort=EFFORT, status='inference_complete', request_sha256=hashlib.sha256(raw).hexdigest(),
                   response_sha256=hashlib.sha256(response_raw).hexdigest(),
                   command=['fixture', '-m', MODEL, '-c', f'model_reasoning_effort="{EFFORT}"'])
    (folder/(request_path.stem+'.receipt.json')).write_text(json.dumps(receipt))
    (folder/request_path.name).write_bytes(response_raw)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--spool', type=Path, required=True)
    p.add_argument('--timeout', type=float, default=300.)
    a = p.parse_args()
    deadline = time.monotonic()+a.timeout
    served = set()
    while time.monotonic() < deadline and len(served) < len(PLAN):
        for path in sorted(a.spool.glob('*/requests/*.json')):
            if path not in served:
                answer(path, PLAN[len(served)])
                served.add(path)
                print('served', path, flush=True)
        time.sleep(.2)
    print('fixture served', len(served), 'of', len(PLAN), flush=True)


if __name__ == '__main__':
    main()
