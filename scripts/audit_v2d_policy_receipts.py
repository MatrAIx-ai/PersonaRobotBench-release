"""Verify retained model decisions against a terminal measured policy episode.

This is an evidence-integrity check, never task/persona/physical acceptance.
It does not invoke a model, execute an action or alter an archived measurement.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()).hexdigest()


def audit(measurement, broker):
    report=read(measurement/'episode.json')
    if report['status'] not in ('MEASURED_POLICY_EPISODE','MODEL_ACTION_REJECTED'):
        raise ValueError('Terminal measured/model-rejected episode required')
    if not report['source_scene_unchanged'] or report['original_motion_modified'] or report['source_replay']:
        raise ValueError('Unexpected source provenance')
    if sha(measurement/'measured_state.npz')!=report['trace_sha256']:
        raise ValueError('Measured trace hash mismatch')
    if sha(measurement/'driver_snapshot.py')!=report['driver_sha256']:
        raise ValueError('Frozen driver hash mismatch')
    count=report['completed_model_turns'];actions=report['actions'];calls=[];accepted=[]
    if count!=report['model_calls'] or len(list(broker.glob('inference_*')))!=count:
        raise ValueError('Model call inventory mismatch')
    for index in range(count):
        folder=broker/f'inference_{index:03d}';packet=broker/f'packet_{index:03d}'
        receipt=read(folder/'invocation.json')
        if (receipt['model']!='gpt-6-astra' or receipt['reasoning_effort']!='medium'
            or receipt['returncode']!=0 or receipt['completed_model_turns']!=1):
            raise ValueError('Actual Astra Medium completed turn required')
        for key,path in [('input_sha256',packet/'request.json'),('image_sha256',packet/'observation.png'),
                         ('public_input_sha256',folder/'public_input.json')]:
            if sha(path)!=receipt[key]:raise ValueError(f'Input binding mismatch at {index}: {key}')
        # The producer hashes the logical UTF-8 prompt before write_text;
        # Windows may persist that text with CRLF line endings.
        logical_prompt=(folder/'prompt.txt').read_text(encoding='utf-8').encode('utf-8')
        if hashlib.sha256(logical_prompt).hexdigest()!=receipt['prompt_sha256']:
            raise ValueError('Logical prompt binding mismatch')
        events=[json.loads(line) for line in (folder/'events.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
        if sum(e.get('type')=='turn.completed' for e in events)!=1:raise ValueError('Expected one actual completed model turn')
        success=receipt['status']=='INFERENCE_COMPLETE_NOT_EXECUTED'
        if success:
            if any(e.get('type','').startswith('item.') and e.get('item',{}).get('type') not in ('agent_message','reasoning') for e in events):
                raise ValueError('Executed response contains non-sensor-only tool activity')
            if sha(folder/'action.json')!=receipt['response_sha256']:raise ValueError('Response binding mismatch')
            accepted.append(read(folder/'validated_action.json'))
        elif not (receipt['status']=='MODEL_PROTOCOL_FAILURE_NOT_EXECUTED' and index==count-1 and report['status']=='MODEL_ACTION_REJECTED'):
            raise ValueError('Nonterminal or infrastructure failure cannot count as a completed episode')
        calls.append({'index':index,'status':receipt['status'],'invocation_sha256':sha(folder/'invocation.json'),
            'events_sha256':sha(folder/'events.jsonl'),'model':receipt['model'],'reasoning_effort':receipt['reasoning_effort'],
            **{key:receipt[key] for key in ['input_sha256','public_input_sha256','image_sha256','prompt_sha256']},
            'response_sha256':receipt.get('response_sha256')})
    if accepted!=[x['action'] for x in actions] or len(actions)!=report['executed_action_segments']:
        raise ValueError('Model response and actual executed segment log differ')
    with np.load(measurement/'measured_state.npz',allow_pickle=False) as x:
        t=x['time_s'];previous=report['setup_end_time_s']
        for action in actions:
            if abs(action['start_s']-previous)>1e-6 or action['end_s']<=action['start_s']:
                raise ValueError('Executed segment chronology mismatch')
            if np.min(abs(t-action['end_s']))>1e-6:raise ValueError('Missing measured segment endpoint')
            previous=action['end_s']
    persona_verified=False
    if report.get('persona_scoring_bridge'):
        persona=read(measurement/'source_persona_score.private.json');task=read(measurement/'task_checker.private.json')
        if (canonical_sha(persona)!=report['source_persona_score_sha256']
            or persona['task_checker_evidence']['sha256']!=canonical_sha(task)
            or persona['criteria_sha256']!=report['source_persona_criteria_sha256']
            or persona['handoff_sha256']!=report['source_persona_handoff_sha256']
            or persona['handoff_sha256']!=report['source_handoff_sha256']
            or persona['task_success']!=report['task_success'] or task['task_success']!=report['task_success']
            or persona['persona_status']!=report['persona_proxy_status']):
            raise ValueError('Actual private persona/task score binding mismatch')
        persona_verified=True
    return {'schema':'v2d_actual_policy_receipt_audit.v1','id':report['id'],'status':'MODEL_RECEIPTS_AND_EXECUTED_SEGMENTS_VERIFIED',
        'episode_sha256':sha(measurement/'episode.json'),'trace_sha256':report['trace_sha256'],
        'verified_completed_model_turns':count,'verified_executed_action_segments':len(actions),
        'task_status':report['task_status'],'persona_status':report['persona_status'],'physical_quality':report['physical_quality'],
        'prompt_hash_scope':'Logical UTF-8 text with LF, matching the original inference producer; file line endings may be CRLF',
        'source_persona_score_verified':persona_verified,'acceptance_inferred':False,'calls':calls}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--measurement',type=Path,required=True);p.add_argument('--broker',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();result=audit(a.measurement,a.broker)
    with a.output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k!='calls'}))
