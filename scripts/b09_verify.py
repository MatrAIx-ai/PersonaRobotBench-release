"""Independent evidence/provenance/media verification of fresh B09 episodes."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image,ImageStat
from audit_autonomous_astra import check_authorized_events
from v2d_contact_astra_policy import validate_response
from astra_provider import audit_provider_evidence
from b09_walking_score import score

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())

def media(folder,trace,verification):
    receipt=read(folder/'render_verification.json')
    assert receipt['status']=='PASS_SAVED_STATE_RENDER'
    assert receipt['trace_sha256']==sha(trace) and receipt['verification_sha256']==sha(verification)
    video=folder/'replay.mp4';assert receipt['video_sha256']==sha(video)
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0',
        '-show_entries','stream=nb_read_frames,duration,width,height','-of','json',str(video)]))
    assert int(probe['streams'][0]['nb_read_frames'])==receipt['frames']
    frames=read(trace);duration=frames[-1]['t']-frames[0]['t']
    assert abs(float(probe['streams'][0]['duration'])-duration)<.3
    decode=subprocess.run(['ffmpeg','-v','error','-i',str(video),'-f','null','-'],capture_output=True)
    assert decode.returncode==0
    snapshots=receipt['snapshots']
    for snap in snapshots:
        im=Image.open(folder/snap['path']).convert('RGB');assert max(ImageStat.Stat(im).stddev)>1
    result=dict(video_sha256=sha(video),decode_exit_code=decode.returncode,duration_s=float(probe['streams'][0]['duration']),
        ffprobe=probe,snapshots_checked=len(snapshots),status='PASS_MEDIA')
    (folder/'video_audit.json').write_text(json.dumps(result,indent=2))
    return result

def walking(folder):
    protocol=read(folder/'protocol.json');job=folder/'job';report=read(job/'evidence/verification.json')
    if report.get('status')=='FAIL' and not (job/'evidence/autonomous_events.json').exists():
        return rejected_walking(folder)
    trace=read(job/'evidence/trace.json');events=read(job/'evidence/autonomous_events.json')
    assert protocol['clip'] in range(1,49) and report['clip']==protocol['clip']
    assert protocol['model']=='gpt-6-astra' and protocol['reasoning_effort']=='medium'
    assert report['source_identity']['sample_id']==protocol['source_identity']['sample_id']
    assert report['source_identity']['user_id']==protocol['source_identity']['user_id']
    for name,value in protocol['source_files'].items():assert sha(job/name)==value
    for name,value in protocol['asset_hashes'].items():assert sha(Path(protocol['assets'])/name)==value
    decisions=report['astra_decisions'];assert decisions and events==report['autonomous_events']
    check_authorized_events(decisions,events)
    requests={read(p)['request_id']:p for p in job.glob('spool/*/requests/*.json')}
    invocations={read(p)['request_id']:p for p in job.glob('inference/*/invocation.json')}
    assert len(requests)==len(invocations)==len(decisions)
    for d in decisions:
        request=requests[d['request_id']];response=request.parent.parent/'responses'/request.name
        receipt=response.with_suffix('.receipt.json');inv=invocations[d['request_id']]
        req=read(request);res=read(response)
        validate_response(res,read(receipt),req,request.read_bytes(),response.read_bytes())
        assert read(inv)==read(receipt)
        assert sha(inv.parent/'request.json')==sha(request) and sha(inv.parent/'response.json')==sha(response)
        assert sha(inv.parent/'prompt.txt')==read(receipt)['prompt_sha256']
        if read(receipt).get('backend', 'codex') == 'api':
            audit_provider_evidence(inv.parent, read(receipt), req, request.read_bytes(), response.read_bytes())
        else:
            wire=[json.loads(line) for line in (inv.parent/'events.jsonl').read_text().splitlines() if line.strip()]
            assert any(e.get('type')=='turn.completed' for e in wire)
            messages=[e['item']['text'] for e in wire if e.get('type')=='item.completed' and e.get('item',{}).get('type')=='agent_message']
            assert any(json.loads(m)==res for m in messages)
        assert d['actions']==[s['action'] for s in res['steps']]
        assert d['request_sha256']==sha(request) and d['response_sha256']==sha(response)
        assert req['task']['source_identity']==report['source_identity']
        assert not any(k in req['observation'] for k in ['reference_motion','query_motion','source_trajectory'])
        obs=req['observation'];nearest=min(trace,key=lambda r:abs(r['t']-obs['time_s']))
        assert abs(nearest['t']-obs['time_s'])<1e-8
        for key in ['root_position','root_quaternion_wxyz','root_linear_velocity','foot_positions','foot_contact_forces','joint_positions']:
            assert np.array_equal(np.asarray(obs[key]),np.asarray(nearest[key])), 'Request differs from measured trace: '+key
    # Executed velocity commands must correspond to the model action during its interval.
    for event in events:
        action=event['action']
        if action['skill']=='done':assert event['end_s']==event['start_s'];continue
        rows=[r for r in trace if event['start_s']+1e-6<r['t']<=event['end_s']+1e-6]
        assert rows
        speed=action['speed_m_s'] if action['skill']=='walk' else 0.
        assert all(np.allclose(r['command'],[speed,0,0],atol=1e-6) for r in rows)
        assert abs(event['end_s']-event['start_s']-action['duration_s'])<.025
    measured=score(trace,report);recorded=read(job/'evidence/walking_results.json')
    assert measured['outcome']==recorded['outcome'] and measured['metrics']==recorded['metrics']
    assert measured['checker_sha256']==protocol['checker_sha256']
    m=media(folder/'replay',job/'evidence/trace.json',job/'evidence/verification.json')
    result=dict(status='PASS_EVIDENCE_INTEGRITY',clip=protocol['clip'],model_calls=len(decisions),
        semantic_task=measured['outcome'],metrics=measured['metrics'],checks=measured['checks'],
        trace_sha256=sha(job/'evidence/trace.json'),raw_output_action_discrepancies=0,
        source_persona='NOT_VALIDATED',source_fidelity='NOT_VALIDATED',media=m)
    (folder/'final_evidence_audit.json').write_text(json.dumps(result,indent=2))
    return result

def rejected_walking(folder):
    """Verify a preserved model provenance rejection without accepting its actions."""
    job=folder/'job';protocol=read(folder/'protocol.json');report=read(job/'evidence/verification.json')
    trace=read(job/'evidence/trace.json')
    assert report['status']=='FAIL' and report['astra_decisions']==[]
    assert report['clip']==protocol['clip'] and report['source_identity']['sample_id']==protocol['source_identity']['sample_id']
    assert max(row['t'] for row in trace)<=2.000001
    assert all(np.array_equal(row['command'],[0,0,0]) for row in trace)
    assert not list(job.glob('spool/*/responses/*.receipt.json'))
    assert not list(job.glob('spool/*/responses/[0-9][0-9][0-9].json'))
    requests=list(job.glob('spool/*/requests/*.json'));calls=list(job.glob('inference/*/invocation.json'))
    assert len(requests)==len(calls)==1
    request=read(requests[0]);inv=calls[0];receipt=read(inv);raw=read(inv.parent/'response.json')
    assert receipt['status']=='failed' and receipt['request_id']==request['request_id']
    assert receipt['model']=='gpt-6-astra' and receipt['reasoning_effort']=='medium'
    assert raw['request_id']!=request['request_id']
    assert 'provenance does not match' in receipt['failure']['error']
    assert receipt['request_sha256']==sha(requests[0])==sha(inv.parent/'request.json')
    assert receipt['prompt_sha256']==sha(inv.parent/'prompt.txt')
    if receipt.get('backend', 'codex') == 'api':
        audit_provider_evidence(inv.parent, receipt, request, requests[0].read_bytes(),
                                (inv.parent/'response.json').read_bytes(), require_complete=False)
    else:
        wire=[json.loads(line) for line in (inv.parent/'events.jsonl').read_text().splitlines() if line.strip()]
        assert any(e.get('type')=='turn.completed' for e in wire)
        messages=[e['item']['text'] for e in wire if e.get('type')=='item.completed' and e.get('item',{}).get('type')=='agent_message']
        assert any(json.loads(m)==raw for m in messages)
    for name,value in protocol['source_files'].items():assert sha(job/name)==value
    for name,value in protocol['asset_hashes'].items():assert sha(Path(protocol['assets'])/name)==value
    recorded=read(job/'evidence/walking_results.json');assert recorded['outcome']==score(trace,report)['outcome']=='FAIL'
    m=media(folder/'replay',job/'evidence/trace.json',job/'evidence/verification.json')
    result=dict(status='PASS_EVIDENCE_INTEGRITY',attempt_outcome='FAILED_MODEL_PROVENANCE',clip=protocol['clip'],model_calls=1,
        semantic_task='FAIL',physical_quality='NOT_EVALUATED',metrics=recorded['metrics'],checks=recorded['checks'],
        trace_sha256=sha(job/'evidence/trace.json'),raw_output_action_discrepancies=len(raw['steps']),
        action_audit=dict(raw_proposed_actions=len(raw['steps']),executed_actions=0,reason='Broker rejected model-generated request_id mismatch; no output repair or transport reexecution'),
        source_persona='NOT_VALIDATED',source_fidelity='NOT_VALIDATED',media=m)
    (folder/'final_evidence_audit.json').write_text(json.dumps(result,indent=2))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    try:print(json.dumps(walking(a.run),indent=2))
    except Exception as exc:
        (a.run/'verification_failure.json').write_text(json.dumps(dict(status='FAIL',error=repr(exc)),indent=2))
        raise
