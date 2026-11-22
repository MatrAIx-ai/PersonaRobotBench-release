#!/usr/bin/env python3
"""CPU-only separate score for the one auxiliary121 pause control.

Never updates actor sample_results or substitutes this control for an actor.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import types

import actionsense_persona20_pacing_v21 as v21


def require(value, message):
    if not value:
        raise ValueError(message)


def artifact(path):
    path = Path(path).resolve(strict=True)
    data = path.read_bytes()
    return dict(path=str(path), sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')


def validate_events(events, ledger, actions):
    require(len(events) == len(actions) == 22, 'Complete exact auxiliary action sequence required')
    require(len(ledger) == 2*len(events), 'Incomplete auxiliary start/end ledger')
    for i, (event, expected) in enumerate(zip(events, actions)):
        require(event['index'] == i and event['status'] == 'COMPLETED'
                and event['end_s'] >= event['start_s'], 'Invalid measured action record')
        require(all(event['action'].get(k) == expected[k] for k in ('skill','target','duration_s','speed_scale') if k in expected),
                'Measured action differs from declared engineering plan')
        start, end = ledger[2*i:2*i+2]
        require(start['kind'] == 'action_start' and start['index'] == i
                and start['action'] == event['action'] and start['start_s'] == event['start_s'],
                'Start ledger disagrees with measured event')
        require(end == dict(kind='action_end', **event), 'End ledger disagrees with measured event')
        if i:
            require(abs(events[i-1]['end_s']-event['start_s']) < 1e-6, 'Auxiliary clock gap was not recorded')


def score(episode, frozen_receipt, out):
    episode, frozen_receipt, out = (Path(p).resolve() for p in (episode, frozen_receipt, out))
    require(not out.exists(), 'Fresh independent auxiliary score required')
    frozen = json.loads(frozen_receipt.read_text())
    execution_path = episode/'execution.json'
    execution = json.loads(execution_path.read_text())
    require(execution['status'] == 'EXECUTED_REQUIRES_INDEPENDENT_SCORING'
            and execution['child_exit_code'] == 0 and execution['model_calls'] == 0
            and execution['input_closure_after_execution'] is True, 'Incomplete/aborted control cannot be scored')
    require(Path(frozen['output']) == episode and execution['plan'] == frozen['plan']
            and execution['wrapper'] == frozen['worker'], 'Foreign auxiliary episode')
    require(artifact(frozen['worker']['path']) == frozen['worker'], 'Frozen wrapper changed')
    module = types.ModuleType('_checked_auxiliary_pause_runner'); module.__file__ = frozen['worker']['path']
    exec(compile(Path(module.__file__).read_bytes(), module.__file__, 'exec'), module.__dict__)
    plan = module.verify(frozen['plan']['path'], frozen['plan']['sha256'])
    protocol_path = plan['frozen_v21_protocol']['path']
    v21.verify_declaration(protocol_path)
    criterion_path = plan['frozen_source_criterion']['path']
    criterion = json.loads(Path(criterion_path).read_text())
    ev = episode/'evidence'
    evidence = [artifact(p) for p in (execution_path, frozen_receipt, Path(__file__),
        ev/'verification.json', ev/'trace.json', ev/'auxiliary_events.json', ev/'auxiliary_events.jsonl',
        ev/'execution_events.json', ev/'scene.json', ev/'initial.usda',
        ev/'fullrate_observation.jsonl.gz', ev/'joint_break_events.json')]
    native = json.loads((ev/'verification.json').read_text())
    require(execution['native_verification'] == artifact(ev/'verification.json')
            and native['source_sample']['number'] == 121
            and native['source_sample']['sample_id'] == 'S02_split2_label002'
            and native['parameters']['mode'] == 'reference' and not native.get('astra_decisions'),
            'Native source/mode binding differs')
    events = json.loads((ev/'auxiliary_events.json').read_text())
    ledger = [json.loads(line) for line in (ev/'auxiliary_events.jsonl').read_text().splitlines()]
    validate_events(events, ledger, plan['actions'])
    original = json.loads(Path(plan['original_positive'],'job/evidence/execution_events.json').read_text())
    legacy = json.loads((ev/'execution_events.json').read_text())
    require([e['action'] for e in legacy] == [e['action'] for e in original], 'Original16 reference targets not preserved')
    qualification = next(p for p in plan['inputs'] if p['path'].endswith('/native_food121_qualification.json'))
    q = json.loads(Path(qualification['path']).read_text())
    contract = q['diagnostics']; require(artifact(contract['path'])['sha256'] == contract['sha256'], 'Native physical criteria changed')
    producer = Path(plan['producer_root']); pins = {p['path']:p['sha256'] for p in plan['inputs']}
    runtime_module = module.checked_module('_auxiliary_scoring_runtime', producer/'scripts/components_runtime.py', pins[str(producer/'scripts/components_runtime.py')])
    runtime = runtime_module.Runtime(**{k:Path(v) if k in ('root','python','wrapper','deps','lock_path') and v is not None else v
        for k,v in plan['runtime'].items() if k != 'process_thread_limits'})
    out.mkdir(parents=True, exist_ok=False)
    command = [str(runtime.python), '-B', str(producer/'scripts/audit_native_food_control.py'),
               '--episode', str(ev), '--contract', contract['path'], '--out', str(out/'mechanism_audit.json')]
    with (out/'mechanism_audit.log').open('x') as stream:
        result = subprocess.run(command, cwd=producer, env=runtime.environment(producer),
            stdout=stream, stderr=subprocess.STDOUT, timeout=180.)
    require(result.returncode in (0,1) and (out/'mechanism_audit.json').exists(), 'Independent CPU audit failed to complete')
    audit = json.loads((out/'mechanism_audit.json').read_text())
    require(audit['status'] in ('PASS','FAIL') and audit['criterion_sha256'] == contract['sha256'], 'Foreign physical audit')
    trace = json.loads((ev/'trace.json').read_text())
    checks = {}; persona = None; reason = None
    try:
        for alpha in (.05,.1,.2):
            value = v21.optional_pause_fraction(trace, events, alpha)
            value.update(criterion['intervals'][str(alpha)])
            value['passed'] = v21.pilot.judge(value['value'], value)
            checks[str(alpha)] = value
        persona = checks['0.1']['passed']
    except ValueError as exc:
        reason = str(exc); checks = {}
    task = native['task_checker']['outcome'] == 'PASS'
    require(audit['task_outcome_unchanged'] == native['task_checker']['outcome'], 'Task checker changed during raw audit')
    output = dict(schema='actionsense.persona20.auxiliary_pause_result/1',
        scope='DECLARED_AUXILIARY_ENGINEERING_CONTROL_NOT_ASTRA_OR_PRIMARY_BENCHMARK',
        clip_id=121, user_id='S02', status='SCORED' if persona is not None else 'PERSONA_UNMEASURABLE',
        task_success=task, persona_constraints_pass=persona,
        joint_task_persona_success=bool(task and persona) if persona is not None else None,
        physical_quality=audit['status'] == 'PASS', checks=checks, reason=reason,
        model_calls=0, actor_executions=0, auxiliary_executions=1, auxiliary_action_count=len(events),
        source_criterion=plan['frozen_source_criterion'], v21_protocol=plan['frozen_v21_protocol'],
        frozen_plan=frozen['plan'], wrapper=frozen['worker'], evidence=evidence,
        mechanism_audit=artifact(out/'mechanism_audit.json'),
        original_actor_results_changed=False, original_reference_changed=False,
        new_simulations_by_scoring=0, thresholds_changed=False,
        interpretation='One controlled policy-pause witness only; no inference of source identity or human-to-robot detector validity.')
    module.verify(frozen['plan']['path'], frozen['plan']['sha256'])
    v21.verify_declaration(protocol_path)
    for item in evidence:
        require(artifact(item['path']) == item, 'Native input changed during auxiliary scoring')
    write(out/'result.json', output)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('episode','frozen-receipt','out'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    result = score(args.episode, args.frozen_receipt, args.out)
    print(json.dumps({k:result[k] for k in ('status','task_success','persona_constraints_pass','physical_quality','model_calls')}))
