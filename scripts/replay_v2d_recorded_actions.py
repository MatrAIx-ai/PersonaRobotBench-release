#!/usr/bin/env python3
"""Explicit auxiliary replay of archived model actions, without model inference.

Creates new measured physics evidence. It does not recover the original trace,
recreate provider receipts, or count as a new Astra/source-motion trial.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from components_runtime import resolve_runtime, source_state
from prepare_autonomous_astra import prepare_autonomous
from persona_bridge.v2d_run import _call


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plans_for(path, clip):
    rows = [r for r in read(path) if r['clip_id'] == clip]
    rows.sort(key=lambda r: r['started_unix'])
    if not rows or len({r['request_id'] for r in rows}) != len(rows):
        raise ValueError('Need unique archived requests for the selected source')
    plans = []
    for row in rows:
        content = row['content']
        if row.get('content_parse_error') or content['request_id'] != row['request_id']:
            raise ValueError('Invalid archived action identity')
        actions = [step['action'] for step in content['steps']]
        if not actions:
            raise ValueError('Empty archived action plan')
        plans.append(dict(original_request_id=row['request_id'], actions=actions))
    return plans


PLANNER = '''import json
from pathlib import Path
class RecordedPlanner:
    def __init__(self, spool, task, response_schema):
        self.plans=json.loads((Path(__file__).resolve().parents[1]/"recorded_policy.json").read_text())
        self.decisions=[]
    def decide(self, observation):
        index=len(self.decisions)
        if index >= len(self.plans):
            raise RuntimeError("Archived plans exhausted; no model or scripted fallback")
        plan=self.plans[index]
        entry=dict(request_id="recorded-replay-"+str(index), original_request_id=plan["original_request_id"],
                   time_s=observation["time_s"], actions=plan["actions"], scope="offline recorded-action replay; no inference")
        self.decisions.append(entry)
        return entry["actions"]
    def close(self, status):
        pass
'''


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clip-id', type=int, choices=(196, 603), required=True)
    parser.add_argument('--actions', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--allow-recorded-policy-replay', action='store_true', required=True)
    parser.add_argument('--timeout', type=float, default=600)
    args = parser.parse_args(argv)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    runtime = resolve_runtime(ROOT)
    plans = plans_for(args.actions, args.clip_id)
    job = out / 'job'
    prepared = prepare_autonomous(args.clip_id, job, link_resources=True)
    write(job / 'recorded_policy.json', plans)
    (job / 'scripts/recorded_planner.py').write_text(PLANNER)
    contact = job / 'scripts/v2d_autonomous_contact.py'
    original = contact.read_text()
    old = 'planner=AutonomousPlanner(namespace'
    if original.count(old) != 1:
        raise ValueError('Unsupported contact controller version')
    contact.write_text('from recorded_planner import RecordedPlanner\n' +
        original.replace(old, 'planner=RecordedPlanner(namespace').replace("['astra_decisions']", "['recorded_decisions']"))
    driver = job / 'scripts' / prepared['driver']
    driver.write_text(driver.read_text().replace("['astra_decisions']", "['recorded_decisions']"))
    scorer = job / 'scripts/score_contact_astra.py'
    scorer.write_text(scorer.read_text().replace(
        'New measured PhysX execution with Astra choosing unordered physical skills, object order and parameters with measured failure feedback.',
        'New measured PhysX playback of archived action plans; zero new model calls; not a new Astra trial.'))
    result = dict(schema='v2d_recorded_action_replay.v1', clip_id=args.clip_id,
        status='STARTED', new_model_calls=0, new_astra_trials=0, source_motion_replay=False,
        code=source_state(ROOT), actions_sha256=sha(args.actions), runtime=runtime.record(),
        scope='Auxiliary environment/actuation validation using immutable archived model actions. Original API result is unchanged.',
        prepared=prepared, source_files={str(p.relative_to(job)):sha(p) for p in (job/'scripts').glob('*.py')})
    write(out / 'replay_report.json', result)
    command = runtime.command([driver, '--number', args.clip_id, '--scene', prepared['scene'],
        '--tag', 'episode', '--persona', 'A', '--stress', 'none', '--planner-spool', 'unused'])
    try:
        with runtime.lock():
            _call(command, job, runtime.environment(job), out/'physics.log', args.timeout)
        recording = job / prepared.get('output_root', 'outputs/contact_transfer') / 'episode'
        for script in ('score_contact_astra.py', 'score_autonomous_astra.py'):
            _call(runtime.command([job/'scripts'/script, '--recording', recording]), job,
                runtime.environment(job), out/(script+'.log'), args.timeout)
        checker, quality = read(recording/'checker_results.json'), read(recording/'autonomy_persona_results.json')
        actual = [e['action'] for e in read(recording/'autonomous_events.json')]
        expected = [action for plan in plans for action in plan['actions']]
        result.update(status='COMPLETED', recorded_actions_match=actual == expected,
            task_success=all(checker[key]['outcome']=='PASS' for key in ('original_uploaded_checker','release_object_state_checker')),
            physical_quality=quality['physical_quality']['outcome'], recording=str(recording),
            trace_sha256=sha(recording/'trace.json'), measurements_sha256=sha(recording/'measurements.json'),
            scene_sha256=sha(job/prepared['scene']/'initial.usda'), scene_json_sha256=sha(job/prepared['scene']/'scene.json'))
        for name in ('verification.json','checker_results.json','autonomy_persona_results.json','autonomous_events.json'):
            shutil.copy2(recording/name, out/name)
    except Exception as exc:
        import traceback
        (out/'failure.log').write_text(traceback.format_exc())
        result.update(status='FAILED_REPLAY', reason=str(exc))
    write(out/'replay_report.json', result)
    print(json.dumps({k:result.get(k) for k in ('clip_id','status','new_model_calls','new_astra_trials','task_success','physical_quality','recorded_actions_match','reason')}))
    return 0 if result['status']=='COMPLETED' else 1


if __name__ == '__main__':
    raise SystemExit(main())
