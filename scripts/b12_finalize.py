"""Independent B12 evidence reconciliation. COMPLETE describes diagnostics only."""
import csv
import json
from pathlib import Path
import numpy as np
from b12_queue import BASE, ROOT, PROGRESS, read, sha, save, atomic, event, validate_state, validate_render
from b12_signing_ids import B12_IDS
from audit_signing_inference import audit

def reconcile(identity, rec):
    folder=Path(rec['artifact_path']); assert folder.parent==BASE
    evidence=folder/'job/evidence'; out=Path(rec['render_path']);assert out.parent==folder
    result=audit(folder);v=read(evidence/'verification.json');protocol=read(folder/'protocol.json');execution=read(folder/'execution.json')
    assert result['clip']==protocol['clip']==v['clip']==int(identity)
    source=next(r for r in read(ROOT/'motion_player/index.json')['samples'] if r['number']==int(identity))
    assert protocol['source_sample']==source
    assert v['status']=='EXECUTED' and v['physical_state_finite'] and v['pose_updates_after_reset']==0
    assert 0<v['simulated_seconds']<=20.000001 and 1<=result['model_calls']<=2 and 1<=result['executed_actions']<=12
    assert protocol['model']=='gpt-6-astra' and protocol['effort']=='medium'
    assert execution['driver_exit']==execution['broker_exit']==0
    assert all(sha(folder/'job'/p)==h for p,h in protocol['source_files'].items())
    for name,field in [('positive_attempt01','positive_control_sha256'),('negative_attempt01','no_action_control_sha256')]:
        control=BASE/name/'verification.json';assert sha(control)==protocol[field]
        assert read(control)['implementation_sha256']==v['implementation_sha256']
    pos=read(BASE/'positive_attempt01/verification.json')['actuation_control'];neg=read(BASE/'negative_attempt01/verification.json')
    assert pos['measured_delta_rad']>=.1 and pos['max_joint_error_rad']<=.2 and neg['no_action_max_drift_rad']<=.03
    events=read(evidence/'autonomous_events.json');assert all(e['result']['status']=='success' and e['result']['max_joint_target_error_rad']<.2 for e in events)
    trace=read(evidence/'trace.json')
    for f in trace:
        for key in ['joint_positions_rad','commanded_joint_positions_rad','link_positions_m','link_quaternions_wxyz']:
            assert np.isfinite(np.asarray(f[key])).all()
    validate_render(folder,out)
    render=read(out/'render_verification.json');assert render['frames']==len(trace)
    review=read(out/'visual_review.json');assert review['image_sha256']==sha(out/'contact_sheet.jpg') and review['findings'] and review['review_model'] and review['review_effort']
    assert review['id']==int(identity) and review['status']=='REVIEWED'
    return dict(id=int(identity),before_task='NOT_RUN',before_source_persona='NOT_VALIDATED',status='COMPLETE',
                owner_acceptance='PASS_BY_OWNER_WAIVER',automatic_task_success='NOT_EVALUATED',source_persona_success='N/A',designed_persona_success='N/A',
                source=source,fixes='Fresh broker-logged physical execution, provenance audit, saved-state replay, visual review',
                gaps='No independently validated semantic or source-persona checker; source fidelity unchanged; uncalibrated authored wrist mounts; fixed base, gravity/self-collision disabled',
                model_calls=result['model_calls'],executed_actions=result['executed_actions'],frames=render['frames'],usage=result['usage'],
                commit=protocol['commit'],diff_sha256=protocol['diff_sha256'],protocol_sha256=sha(folder/'protocol.json'),runtime=protocol['runtime'],seed=v['seed'],
                metrics=dict(max_action_tracking_error_rad=max(e['result']['max_joint_target_error_rad'] for e in events),tracking_threshold_rad=.2,simulated_seconds=v['simulated_seconds'],render_readback_error_m=render['max_link_translation_readback_error_m'],render_threshold_m=1e-6,positive=pos,noop_drift_rad=neg['no_action_max_drift_rad']),
                artifact_path=str(folder),audit_path=str(folder/'inference_audit.json'),replay_path=str(out/'replay.mp4'),visual_review_path=str(out/'visual_review.json'),visual_findings=review,
                preserved_attempts=rec['attempts'])

def finalize():
    raise RuntimeError("Owner-waiver workflow retired: see outputs/claims/B12_B13_semantic_20261019/progress.json")
    import fcntl
    with (BASE/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state=read(PROGRESS);validate_state(state);rows=[]
        for identity in B12_IDS:
            rec=state['records'][str(identity)]
            try:
                row=reconcile(identity,rec);rec.update(status='COMPLETE',visual_review=row['visual_review_path'],reason='')
            except Exception as exc:
                rec.update(status='BLOCKED',reason=repr(exc));row=dict(id=identity,status='BLOCKED',reason=repr(exc),owner_acceptance='BLOCKED',automatic_task_success='NOT_EVALUATED',source_persona_success='N/A',preserved_attempts=rec['attempts'])
            rows.append(row)
        unresolved=[r['id'] for r in rows if r['status']!='COMPLETE']
        state.update(batch_status='FINISHED_WITH_FAILURES' if unresolved else 'COMPLETE',terminal_status=True,currentID=None,unresolved_ids=unresolved)
        save(state)
        report=dict(title='B12 diagnostic pipeline; semantic acceptance owner-waived, source persona N/A',batch_status=state['batch_status'],total=50,complete=50-len(unresolved),unresolved_ids=unresolved,external_publication='NOT_AUTHORIZED',records=rows)
        atomic(BASE/'summary.json',report);atomic(BASE/'final_evidence.json',state)
        fields=sorted(set().union(*(r.keys() for r in rows)))
        with (BASE/'summary.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()} for r in rows)
        (BASE/'summary.md').write_text('# B12 diagnostic pipeline\n\n'+state['batch_status']+' — semantic acceptance owner-waived; automatic task success NOT_EVALUATED; source persona N/A. This does not certify Turkish sign recognition or original-video fidelity. Authored fixed-base G1/Sharpa hands, gravity and self-collision disabled, uncalibrated wrist mounts. All artifacts remain on Rocky; external publication not authorized.\n\n| ID | Status | Evidence |\n|---|---|---|\n'+''.join(f"| {r['id']} | {r['status']} | {r.get('artifact_path',r.get('reason',''))} |\n" for r in rows))
        event('FINALIZED',batch_status=state['batch_status'],unresolved_ids=unresolved)
        files={str(p.relative_to(BASE)):sha(p) for p in BASE.rglob('*') if p.is_file() and not p.is_symlink() and p.name not in ('manifest.json','events.jsonl','progress.json','supervisor.json','supervisor.log') and not p.name.startswith('agent_')}
        atomic(BASE/'manifest.json',dict(algorithm='sha256',files=files))
        print(json.dumps({k:v for k,v in report.items() if k!='records'}))
if __name__=='__main__':finalize()
