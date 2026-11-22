"""Validate local evidence without rerunning physics or changing any outcome.

A PASS here means the evidence is internally complete and consistent. It does
not mean the task, persona, physical quality, or recovery passed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from v2d_contact_astra_policy import validate_response
from astra_provider import audit_provider_evidence, planner_identity


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def check_authorized_events(decisions, events):
    """An executed plan must be a prefix; failures/observations yield to Astra."""
    order={d['request_id']:i for i,d in enumerate(decisions)}
    plans={d['request_id']:d['actions'] for d in decisions}
    offsets={k:0 for k in plans}
    previous=None
    for i,event in enumerate(events):
        identity=event['request_id']
        require(event['index']==i, 'Action indices are not contiguous')
        require(identity in plans, 'Action has no verified model decision')
        offset=offsets[identity]
        require(offset<len(plans[identity]) and event['action']==plans[identity][offset],
                'Executed action is not an authorized plan prefix')
        if previous:
            require(order[identity]>=order[previous['request_id']], 'Old decision reused after a newer decision')
            require(event['start_s']>=previous['end_s']-1e-6, 'Executed action intervals overlap')
            if previous['result']['status']!='success' or previous['action']['skill']=='observe':
                require(identity!=previous['request_id'], 'Failed/observed plan continued without a new model decision')
            require(not previous['result'].get('finished'), 'Action executed after completion')
        require(event['end_s']>=event['start_s'], 'Negative action duration')
        offsets[identity]+=1
        previous=event
    require(bool(events), 'No recorded executed actions')



def audit_rejected_provenance(episode, decisions, events, report, trace, requests, invocations):
    """Verify a terminal model protocol failure, never authorize its response.

    The controller stores accepted decisions, while the launcher counts every
    inference attempt. A rejected final response is evidence of failure, not a
    missing accepted decision. Every binding below is required to distinguish
    that case from lost, replaced, or unaccounted-for records.
    """
    accepted = {d['request_id'] for d in decisions}
    require(len(accepted) == len(decisions), 'Duplicate accepted decision identity')
    require(set(requests) == set(invocations), 'Request/inference inventory differs')
    rejected = set(invocations) - accepted
    require(accepted <= set(invocations), 'Missing accepted inference record')
    if not rejected:
        return []
    require(len(rejected) == 1, 'Expected one terminal rejected inference')
    identity = next(iter(rejected))
    request_path = requests[identity]
    request = read(request_path)
    folder, invocation = invocations[identity]
    require(identity == f"{request['attempt_id']}-{len(decisions):03d}",
            'Rejected inference is not the next terminal request')
    require(accepted == {f"{request['attempt_id']}-{i:03d}" for i in range(len(decisions))},
            'Rejected inference belongs to a different decision sequence')
    require(report.get('error') == "RuntimeError('Astra inference failed; preserve broker evidence')",
            'Missing controller failure binding')
    # The frozen planner sends the last 12 measured events on every request.
    require(request['observation']['execution_history'] == events[-12:],
            'Rejected request differs from the frozen 12-event history contract')
    require(abs(request['observation']['time_s'] - trace[-1]['t']) < 1e-6,
            'Physics continued after the rejected request')
    response_path = request_path.parent.parent/'responses'/request_path.name
    require(not response_path.exists() and not response_path.with_suffix('.receipt.json').exists(),
            'Rejected response was delivered as an accepted response')
    error = read(folder/'broker-error.json')
    require(error == read(response_path.with_suffix('.broker-error.json')) == invocation.get('failure'),
            'Broker rejection copies disagree')
    reason = 'ValueError: Planner response provenance does not match the request'
    require(error.get('request_id') == identity and error.get('error') == reason,
            'Unsupported or unbound broker rejection')
    require(invocation.get('status') == 'failed', 'Rejected invocation is not marked failed')
    model, effort = planner_identity(request.get('expected_model'), request.get('expected_reasoning_effort'),
                                    backend=invocation.get('backend', 'codex'))
    for record in (invocation, error):
        require(record.get('model') == model and record.get('reasoning_effort') == effort,
                'Rejected invocation used a different model or effort')
    require(digest(folder/'request.json') == digest(request_path) == invocation['request_sha256'],
            'Rejected inference request hash mismatch')
    require(digest(folder/'prompt.txt') == invocation['prompt_sha256'], 'Rejected prompt hash mismatch')
    expected_schema = json.loads(json.dumps(request['response_schema']))
    for name,value in [('request_id',identity),('model',model),('reasoning_effort',effort)]:
        expected_schema['properties'][name]['enum'] = [value]
    require(read(folder/'schema.json') == expected_schema, 'Rejected inference schema binding mismatch')
    response = read(folder/'response.json')
    mismatches = [name for name,value in [('request_id',identity),('model',model),('reasoning_effort',effort)]
                  if response.get(name) != value]
    require(bool(mismatches), 'Rejection reason is not present in actual response')
    if invocation.get('backend', 'codex') == 'api':
        provider_files = audit_provider_evidence(folder, invocation, request, request_path.read_bytes(),
                                                (folder/'response.json').read_bytes(), require_complete=False)
        provider_hashes = {path.name: digest(path) for path in provider_files}
    else:
        wire = [json.loads(line) for line in (folder/'events.jsonl').read_text().splitlines() if line.strip()]
        require(any(e.get('type') == 'turn.completed' for e in wire), 'Rejected inference did not complete')
        messages = [e['item']['text'] for e in wire if e.get('type') == 'item.completed'
                    and e.get('item',{}).get('type') == 'agent_message']
        require(any(json.loads(message) == response for message in messages),
                'Rejected response differs from model event stream')
        provider_hashes = {'events.jsonl': digest(folder/'events.jsonl')}
    require(not any(e['request_id'] == identity for e in events), 'Rejected plan executed')
    return [dict(request_id=identity, status='REJECTED_MODEL_PROTOCOL_FAILURE',
                 mismatched_fields=mismatches, response_request_id=response.get('request_id'),
                 executed_actions=0, request_sha256=digest(request_path),
                 response_sha256=digest(folder/'response.json'), prompt_sha256=digest(folder/'prompt.txt'),
                 provider_evidence_sha256=provider_hashes,
                 **({'model_events_sha256':provider_hashes['events.jsonl']} if 'events.jsonl' in provider_hashes else {}),
                 invocation_sha256=digest(folder/'invocation.json'), broker_error_sha256=digest(folder/'broker-error.json'))]


def audit(episode, source_root, video_audit=None, *, require_video=True):
    manifest=read(episode/'manifest.json')
    report=read(episode/'physics/verification.json')
    trace=read(episode/'physics/trace.json')
    events=read(episode/'physics/autonomous_events.json')
    decisions=report['astra_decisions']
    require(report['control_scope']=='v2d_autonomous_skills_v1', 'Not an autonomous run')
    require(events==report['autonomous_events'], 'Event copies disagree')
    require(len(decisions)>0, 'No accepted model decisions')
    invocations={}
    for path in episode.glob('inference/*/invocation.json'):
        invocation=read(path)
        require(invocation['request_id'] not in invocations, 'Duplicate inference identity')
        invocations[invocation['request_id']]=(path.parent,invocation)
    requests={read(path)['request_id']:path for path in episode.glob('spool/*/requests/*.json')}
    require(len(invocations)==manifest['model_calls'], 'Model invocation counts disagree')
    rejected=audit_rejected_provenance(episode,decisions,events,report,trace,requests,invocations)
    receipts=[]
    for decision in decisions:
        identity=decision['request_id']
        require(identity in requests and identity in invocations, 'Missing real request/inference record')
        request_path=requests[identity]
        response_path=request_path.parent.parent/'responses'/request_path.name
        request_raw=request_path.read_bytes();response_raw=response_path.read_bytes()
        request=json.loads(request_raw);response=json.loads(response_raw)
        receipt=read(response_path.with_suffix('.receipt.json'))
        validate_response(response,receipt,request,request_raw,response_raw)
        folder,invocation=invocations[identity]
        require(invocation==receipt, 'Spool receipt differs from actual invocation')
        require(digest(folder/'request.json')==digest(request_path), 'Inference used a different request')
        require(digest(folder/'response.json')==digest(response_path), 'Inference response was replaced')
        require(digest(folder/'prompt.txt')==receipt['prompt_sha256'], 'Prompt hash mismatch')
        expected_schema=json.loads(json.dumps(request['response_schema']))
        for name,value in [('request_id',identity),('model',request['expected_model']),('reasoning_effort',request['expected_reasoning_effort'])]:
            expected_schema['properties'][name]['enum']=[value]
        require(read(folder/'schema.json')==expected_schema, 'Inference schema differs beyond broker identity binding')
        if receipt.get('backend', 'codex') == 'api':
            audit_provider_evidence(folder, receipt, request, request_raw, response_raw)
        else:
            wire=[json.loads(line) for line in (folder/'events.jsonl').read_text().splitlines() if line.strip()]
            require(any(e['type']=='turn.completed' for e in wire), 'Inference did not complete')
            messages=[e['item']['text'] for e in wire if e['type']=='item.completed' and e.get('item',{}).get('type')=='agent_message']
            require(any(json.loads(message)==response for message in messages), 'Response differs from model event stream')
        require(decision['actions']==[s['action'] for s in response['steps']], 'Recorded plan differs from model response')
        require(decision['request_sha256']==digest(request_path) and decision['response_sha256']==digest(response_path), 'Decision hash mismatch')
        require(abs(decision['time_s']-request['observation']['time_s'])<1e-6, 'Decision observation time mismatch')
        receipts.append({'request_id':identity,'request_sha256':digest(request_path),'response_sha256':digest(response_path)})
    check_authorized_events(decisions,events)
    times=np.asarray([row['t'] for row in trace])
    require(len(times)>1 and np.all(np.isfinite(times)) and np.all(np.diff(times)>0), 'Trace time is not finite/strictly increasing')
    require(float(np.max(np.diff(times)))<=.1+1e-6, 'Trace has a measurement gap above 0.1s')
    for event in events:
        require(times[0]-.02<=event['start_s']<=event['end_s']<=times[-1]+.02, 'Action outside complete trace')
    for row in trace:
        require(np.all(np.isfinite(row['joint_positions_rad'])), 'Nonfinite robot state')
        for obj in row['objects'].values():
            require(np.all(np.isfinite(obj['position']+obj['quaternion_wxyz'])) and np.isfinite(obj['hand_contact_N']), 'Nonfinite object/contact state')
    interruptions=[]
    for event in events:
        if not event['result'].get('fault_injection'):continue
        rows=[row for row in trace if event['start_s']-1e-6<=row['t']<=event['end_s']+1e-6]
        joints=np.asarray([row['joint_positions_rad'] for row in rows])
        movement=float(np.max(np.linalg.norm(joints-joints[0],axis=1))) if len(rows)>1 else 0.
        require(event['result']['status']=='failed' and movement>1e-4, 'Injected failure has no actual partial robot motion')
        later=[d for d in decisions if d['time_s']>=event['end_s']-1e-6 and d['request_id']!=event['request_id']]
        next_id=later[0]['request_id'] if later else None
        if next_id:
            history=read(requests[next_id])['observation']['execution_history']
            require(event in history, 'Next Astra decision did not receive the measured failed action')
        interruptions.append(dict(action_index=event['index'],start_s=event['start_s'],end_s=event['end_s'],
                                  measured_joint_displacement_norm_rad=movement,next_request_id=next_id))
    for name,expected in manifest['source']['source_files'].items():
        require(digest(episode/'source'/name)==expected, 'Frozen source hash mismatch: '+name)
    for name,expected in report.get('implementation_sha256',{}).items():
        require(digest(episode/'source/scripts'/name)==expected, 'Executed implementation hash mismatch: '+name)
    scene=source_root/report['scene']
    require(digest(scene/'initial.usda')==report['scene_sha256'], 'Initial USD differs from executed scene')
    scene_json_sha=report.get('scene_json_sha256')
    scene_config_binding='runtime_report'
    if scene_json_sha is None:
        # The archived jar driver reports its USD hash but not its JSON hash.
        # Bind its JSON to the batch's retained staging manifest explicitly;
        # never invent a runtime-emitted hash or alter the historical report.
        local_manifest=episode/'scene_manifest.json'
        staged=read(local_manifest if local_manifest.is_file() else episode.parent/'shared_source_manifest.json')
        matches=[f['sha256'] for f in staged if f['path']==report['scene']+'/scene.json']
        require(len(matches)==1, 'Missing staged jar scene specification hash')
        scene_json_sha=matches[0];scene_config_binding='batch_staging_manifest'
    require(digest(scene/'scene.json')==scene_json_sha, 'Initial scene specification differs')
    checker=read(episode/'physics/checker_results.json')
    original=read(episode/'physics/original_checker_report.json')
    autonomy=read(episode/'physics/autonomy_persona_results.json')
    require(original['session_complete'] is True, 'Original checker did not finish')
    require(checker['trace_sha256']==autonomy['trace_sha256']==digest(episode/'physics/trace.json'), 'Checkers used a different trace')
    require(autonomy['events_sha256']==digest(episode/'physics/autonomous_events.json'), 'Persona scorer used different events')
    result=dict(schema_version=1,status='PASS_EXECUTION_INTEGRITY_NO_VIDEO',
                scope='Evidence integrity only; task/persona/recovery outcomes are independent.',
                clip=manifest['clip'],model_calls=len(invocations),actions=len(events),frames=len(trace),
                trace_start_s=float(times[0]),trace_end_s=float(times[-1]),maximum_trace_gap_s=float(np.max(np.diff(times))),
                scene_sha256=report['scene_sha256'],scene_json_sha256=scene_json_sha,scene_config_hash_binding=scene_config_binding,
                source_files=manifest['source']['source_files'],receipts=receipts,interruptions=interruptions,
                outcomes=dict(original_checker=checker['original_uploaded_checker']['outcome'],
                              object_state=checker['release_object_state_checker']['outcome'],
                              physical_quality=autonomy.get('physical_quality',{}).get('outcome','NOT_RECORDED'),
                              persona=autonomy['persona']['outcome'],recovery=autonomy['recovery']['outcome']))
    if rejected:
        require(checker['physical_controller_completed'] is False and checker['controller_error']==report['error'],
                'Rejected inference lacks matching checker failure')
        require(autonomy['physical_quality']['outcome']=='FAIL', 'Protocol failure lost its physical failure outcome')
        result.update(accepted_model_decisions=len(decisions),rejected_inferences=rejected,
                      termination='MODEL_PROTOCOL_FAILURE')
    if not require_video:
        require(video_audit is None, 'Video audit supplied with video checks disabled')
        result['video']={'status':'NOT_CHECKED'}
        return result
    video=episode/'replay/replay.mp4'
    require(video.is_file() and video.stat().st_size>0, 'Missing video')
    render=read(episode/'replay/render_manifest.json')
    require(abs(render['frames'][0]['t']-times[0])<.02 and times[-1]-render['frames'][-1]['t']<.2, 'Rendered timeline does not cover execution')
    for frame in render['frames']:
        require((episode/'replay'/frame['path']).is_file(), 'Missing review image')
    decode={'status':'PENDING','video_sha256':digest(video)}
    if video_audit:
        decode=read(video_audit)
        require(decode['video_sha256']==digest(video) and decode['decode_exit_code']==0, 'Video decode/hash failed')
        require(abs(float(decode['duration_s'])-(times[-1]-times[0]))<.3, 'Video duration does not cover trace')
    result.update(status='PASS' if video_audit else 'PENDING_VIDEO_DECODE',video=decode)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--episode',type=Path,required=True)
    p.add_argument('--source-root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--video-audit',type=Path)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    try:
        result=audit(args.episode,args.source_root,args.video_audit)
    except (ValueError,KeyError,OSError) as exc:
        result={'schema_version':1,'status':'FAIL','error':str(exc),'scope':'Evidence audit, not a task score.'}
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('source_files','receipts')},indent=2))
    if result['status']=='FAIL':raise SystemExit(1)


if __name__=='__main__':main()
