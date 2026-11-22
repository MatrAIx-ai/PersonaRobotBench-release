"""Reconcile verified diagnostics and actual visual reviews into the final B13 report."""
import json
from pathlib import Path
from b13_queue import BASE, PROGRESS, read, sha, save, reports, atomic, event
from audit_signing_inference import audit

def finalize():
    state=read(PROGRESS)
    if state['batch_status']=='RUNNING':
        raise RuntimeError('Queue still running; do not overwrite its state')
    pilot=read(BASE.parent/'B13_pilot/manual_visual_review.json')
    pilot_reviews={str(r['id']):r for r in pilot['episodes']}
    for identity,rec in state['records'].items():
        if rec['status'] not in ('REUSED','COMPLETE','PENDING_VISUAL'):continue
        folder=Path(rec['artifact_path']);evidence=folder/'job/evidence'
        try:
            result=audit(folder)
            assert result['status']=='PASS_INFERENCE_AND_ACTION_PROVENANCE'
            v=read(evidence/'verification.json')
            assert v['status']=='EXECUTED'
            assert 0 < v['simulated_seconds'] <= 20.000001
            assert 1 <= result['model_calls'] <= 2 and 1 <= result['executed_actions'] <= 12
            protocol=read(folder/'protocol.json');execution=read(folder/'execution.json')
            assert protocol['model']=='gpt-6-astra' and protocol['effort']=='medium'
            assert execution['driver_exit']==0 and execution['broker_exit']==0
            assert all(e['result']['status']=='success' for e in read(evidence/'autonomous_events.json'))
            out=Path(rec.get('render_path',str(folder/'inspection_replay')));r=read(out/'render_verification.json')
            assert r['status']=='PASS_SAVED_STATE_RENDER'
            assert r['trace_sha256']==sha(evidence/'trace.json') and r['verification_sha256']==sha(evidence/'verification.json') and r['video_sha256']==sha(out/'replay.mp4')
            if rec['status']=='REUSED':
                rec['visual_review']=str(BASE.parent/'B13_pilot/manual_visual_review.json')+'#'+identity
                rec['visual_findings']=pilot_reviews[identity]['visual_review']
            else:
                review=read(out/'visual_review.json')
                assert review['image_sha256']==sha(out/'contact_sheet.jpg') and review['findings']
                rec.update(status='COMPLETE',visual_review=str(out/'visual_review.json'),visual_findings=review)
            rec.update(model_calls=result['model_calls'],executed_actions=result['executed_actions'],usage=result['usage'],protocol_sha256=sha(folder/'protocol.json'),commit=read(folder/'protocol.json')['commit'])
        except Exception as exc:
            rec.update(status='BLOCKED',reason='Final evidence validation: '+repr(exc))
    unresolved=[int(k) for k,r in state['records'].items() if r['status'] not in ('COMPLETE','REUSED')]
    status='COMPLETE' if not unresolved else ('AUTH_BLOCKED' if state['batch_status']=='AUTH_BLOCKED' else 'FINISHED_WITH_FAILURES')
    state.update(batch_status=status,terminal_status=True,currentID=None,unresolved_ids=unresolved,
                 reason='All diagnostic evidence and visual reviews verified' if not unresolved else 'See per-ID reasons; bounded unattended retries exhausted or external blocker',
                 external_publication='PENDING_NOT_AUTHORIZED')
    save(state);reports(state);event('FINALIZED',batch_status=status,unresolved_ids=unresolved)
    atomic(BASE/'final_evidence.json',state)
    print(json.dumps({k:v for k,v in state.items() if k!='records'},indent=2))

if __name__=='__main__':finalize()
