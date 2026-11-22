"""Final all-50 reconciliation; resource gaps cannot be promoted to DONE."""
import hashlib
import json
from pathlib import Path
from b09_run_owned import ROOT,BASE,atomic,utc
from b09_report import build,IDS
from b09_verify import walking
from audit_autonomous_astra import audit

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    summary=build();results=[];identities=set();invocations=0
    for row in summary['records']:
        clip=row['id'];checks=[];errors=[]
        if not row['episodes']:errors.append('No fresh executed episode')
        for e in row['episodes']:
            folder=ROOT/e['path']
            try:
                if (folder/'startup_failure.json').exists():
                    startup=read(folder/'startup_failure.json');process=read(folder/'process.json')
                    assert startup['requests']==startup['invocations']==startup['actions']==0
                    assert not list((folder/'job').glob('spool/*/requests/*.json'))
                    assert not list((folder/'job').glob('inference/*/invocation.json'))
                    assert process['owned_pids']==[] and process['driver_exit'] is not None
                    assert startup.get('exact_owned_groups_ended') is True
                    checks.append(dict(episode=e['condition'],status='VERIFIED_PRE_INFERENCE_STARTUP_FAILURE',semantic_task='NOT_EVALUATED'))
                    continue
                result=walking(folder) if clip<49 else audit(folder,ROOT,folder/'replay/video_audit.json')
                assert result['status'] in ('PASS','PASS_EVIDENCE_INTEGRITY')
                if clip>600:atomic(folder/'final_evidence_audit.json',result)
                visual=read(folder/'visual_review.json')
                assert visual['status']=='INSPECTED' and visual['sha256']==sha(folder/visual['artifact'])
                for p in (folder/'job/inference').glob('*/invocation.json'):
                    receipt=read(p);identity=receipt['request_id']
                    assert identity not in identities,'Cross-episode reused invocation'
                    assert receipt['model']=='gpt-6-astra' and receipt['reasoning_effort']=='medium'
                    identities.add(identity);invocations+=1
                checks.append(dict(episode=e['condition'],status='PASS_INDEPENDENT_ARTIFACT_CHECK',semantic_task=e['semantic_task']))
            except Exception as exc:errors.append(dict(episode=e['condition'],error=repr(exc)))
        results.append(dict(id=clip,status='PASS_AVAILABLE_EXECUTION_ARTIFACTS' if not errors else 'FAIL',
            checks=checks,errors=errors,unresolved_dependencies=row['unresolved_dependencies'],formal_done=False))
    assert [r['id'] for r in results]==IDS and len(set(IDS))==50
    value=dict(total=50,verified_ids=sum(r['status']=='PASS_AVAILABLE_EXECUTION_ARTIFACTS' for r in results),
        unique_astra_medium_invocations=invocations,formal_done=0,utc=utc(),records=results,
        status='VERIFIED_ARTIFACTS_WITH_TASK_FAILURES_AND_SOURCE_GAPS' if all(r['status']=='PASS_AVAILABLE_EXECUTION_ARTIFACTS' for r in results) else 'INCOMPLETE_ARTIFACT_VERIFICATION')
    atomic(BASE/'final_all50_verification.json',value)
    # Final reconciliation is explicit; a drained queue does not imply success.
    queues=[read(BASE/n) for n in ['queue.json','contact_repair_queue.json']]
    drained=all(q['status'].startswith('FINISHED') for q in queues)
    if drained:
        progress=read(BASE/'progress.json')
        by_id={r['id']:r for r in summary['records']}
        verified={r['id']:r for r in results}
        for row in progress['ids']:
            current=by_id[row['id']];check=verified[row['id']]
            row.update(state='failed' if check['status']=='FAIL' or current['physical_quality']=='FAIL' or current['semantic_task']=='FAIL' else 'blocked',
                semantic_task=current['semantic_task'],physical_quality=current['physical_quality'],
                designed_persona=current['designed_persona'],source_persona=current['source_persona'],
                diagnostic_status=check['status'],unresolved_dependencies=current['unresolved_dependencies'],
                evidence=str(BASE/'per_id'/f"{row['id']}.json"),formal_done=False)
            row['coverage']['fresh_astra_receipts']=current['astra_medium_invocations']
        progress.update(status='FINISHED_WITH_FAILURES',phase='FINAL_ARTIFACT_RECONCILIATION',current_id=None,
            heartbeat_utc=utc(),owned_pids=[],final_verification=str(BASE/'final_all50_verification.json'))
        progress['counts']={k:sum(r['state']==k for r in progress['ids']) for k in ['queued','running','complete','failed','blocked']}
        atomic(BASE/'progress.json',progress)
    print(json.dumps({k:v for k,v in value.items() if k!='records'}))

if __name__=='__main__':main()
