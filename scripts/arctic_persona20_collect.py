#!/usr/bin/env python3
"""Read-only collection of exactly one admitted new actual per selected source."""
import argparse
import json
from pathlib import Path
import arctic_persona_pilot as common
ROOT=Path(__file__).resolve().parents[1]


def recovery(path):
    value=json.loads(path.read_text())
    if (value['execution_status']!='RECOVERED_POSTEXECUTION_AUDIT_ONLY' or
            value['new_model_calls']!=0 or value['new_simulations']!=0 or
            value['valid_executions_recovered']!=1 or not value['motion_completed_once'] or
            value['rows_dropped'] or value['invalid_contact_rows'] or value['sleeping_rows']):
        raise ValueError('Incomplete postexecution recovery')
    for ref in value['inputs'].values():common.verify(ref)
    plan=json.loads(Path(value['inputs']['original_plan']['path']).read_text())
    if plan['source']!=value['clip_id'] or plan['source_id']!=value['source_id']:
        raise ValueError('Foreign source postexecution recovery')
    archive=json.loads(common.verify(value['archive']).read_text())
    for row in archive['files']:
        common.verify(row['source'])
        if common.sha(path.parent/row['stored_relative'])!=row['stored_sha256']:
            raise ValueError('Recovered original archive changed')
    return value


def collect(contracts,results):
    selected=json.loads((contracts/'summary.json').read_text())['rows'];runs={};started={}
    readiness_path=contracts.parent/'native_readiness.json'
    readiness={r['clip_id']:r for r in json.loads(readiness_path.read_text())['rows']} if readiness_path.exists() else {}
    ids={r['clip_id'] for r in selected}
    if len(selected)!=20 or len(ids)!=20:raise ValueError('Expected exactly twenty unique frozen candidates')
    for p in results.glob('*/001_*/run.json'):
        value=json.loads(p.read_text());number=value['clip_id']
        if number not in ids:continue
        if number in runs:raise ValueError('Multiple prospective actuals for source '+str(number))
        runs[number]=(p,value)
    for p in results.glob('*/001_*/arctic/episode/execution_started.json'):
        value=json.loads(p.read_text());started[value['number']]=p
    recovered={}
    for p in results.glob('source*_postexecution_recovery*/summary.json'):
        value=recovery(p);number=value['clip_id']
        if number not in ids or number in recovered:raise ValueError('Foreign or duplicate recovered motion')
        recovered[number]=(p,value)
    rows=[]
    for s in selected:
        i=s['clip_id'];row={'clip_id':i,'dataset':'arctic','user_id':s['user_id'],
            'criterion_status':s['criterion_status'],'support_scope':s['support_scope'],'execution_status':'NOT_RUN',
            'task_success':None,'persona_constraints_pass':None,'joint_task_persona_success':None,'physical_quality':None,
            'valid_executions':0,'model_calls':0,'result_path':None,'reason':'Awaiting exact-source native qualification and model admission',
            'criterion_path':s['criterion']['path'],'public_input_path':s['public_input']['path']}
        if i in readiness:
            ready=readiness[i]
            row.update(native_qualification_status=ready['status'],native_qualification_evidence=ready.get('evidence'),reason=ready.get('reason',row['reason']))
            if ready['status']=='BLOCKED_SOURCE_NATIVE_LIMIT_CONFLICT':row['execution_status']='BLOCKED'
        if i in started:
            native=started[i].parent.parent
            row.update(execution_status='RUNNING',reason='Bounded actual started; no terminal outcome yet',result_path=str(started[i]),
                model_calls=len(list((native/'job/inference').glob('*/invocation.json'))))
        if i in runs:
            path,run=runs[i];row.update(execution_status=run['status'],valid_executions=run.get('valid_executions',0),
                model_calls=run.get('metrics',{}).get('model_calls',row['model_calls']),result_path=str(path),reason=run.get('failure_reason'))
            verification=path.parent/'arctic/episode/verification.json'
            if verification.exists():row['model_calls']=json.loads(verification.read_text()).get('model_calls',row['model_calls'])
            if row['valid_executions']==1:
                row.update(task_success=run['task_success'],physical_quality=run['physical_quality'])
                score=path.parent.parent/'persona_experimental_score01/summary.json'
                if score.exists():
                    v=json.loads(score.read_text())
                    if v['clip_id']!=i or v['run']['path']!=str(path.resolve()):raise ValueError('Foreign source persona sidecar')
                    row.update(persona_constraints_pass=v['persona_constraints_pass'],joint_task_persona_success=v['task_and_persona'],
                        persona_score_path=str(score),reason=None)
                else:row['reason']='Completed task/physical result; independent persona sidecar pending'
        if i in recovered:
            if row['valid_executions']:raise ValueError('Recovered motion would be counted twice')
            path,value=recovered[i]
            row.update(execution_status=value['execution_status'],valid_executions=1,
                model_calls=value['original_model_calls'],result_path=str(path),
                task_success=value['task_success'],physical_quality=value['physical_quality'],
                persona_constraints_pass=value['persona_constraints_pass'],joint_task_persona_success=value['joint_task_persona_success'],
                original_execution_status=value['original_execution_status'],new_recovery_model_calls=0,new_recovery_simulations=0,
                reason='Original memory-aborted worker preserved; closed original motion independently audited after Isaac exit')
        rows.append(row)
    return {'schema':'arctic.persona20.sample_results/1','rows':rows,'selected_count':20,
        'criterion_ready':sum(x['criterion_status']=='READY_DEVELOPMENTAL' for x in rows),
        'valid_executions':sum(x['valid_executions'] for x in rows),'persona_scored':sum(x['persona_constraints_pass'] is not None for x in rows),
        'source_contract_count_is_not_actual_count':True,'original_results_changed':False}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--contracts',type=Path,default=ROOT/'reports/v2d_persona20_20261114/arctic/source_contracts01')
    p.add_argument('--results',type=Path,default=ROOT/'results/v2d_persona20/arctic');p.add_argument('--out',type=Path,default=ROOT/'reports/v2d_persona20_20261114/arctic/sample_results.json')
    a=p.parse_args();value=collect(a.contracts,a.results);a.out.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.out.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(a.out)
    print(json.dumps({k:v for k,v in value.items() if k!='rows'}))
