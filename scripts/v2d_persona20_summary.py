#!/usr/bin/env python3
"""Aggregate actual Persona20 evidence, keeping pending cases out of rates."""
import argparse
import csv
from datetime import datetime,timezone
import io
import json
import hashlib
import os
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'reports/v2d_persona20_20261114'
DATASETS={'wlasl':'wlasl','actionsense':'actionsense','arctic':'arctic','epic_kitchens':'epic'}
FIELDS=('dataset','clip_id','user_id','criterion_status','execution_status','task_success',
        'persona_constraints_pass','joint_task_persona_success','physical_quality','valid_executions',
        'model_calls','accepted_model_decisions','reused_prior_trial','result_path','reason','persona_metric_version')

def read(p):return json.loads(Path(p).read_text())
def write(p,v):
    p=Path(p);temp=p.with_suffix(p.suffix+'.tmp');temp.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');temp.replace(p)


def fresh_arctic_status():
    contracts=REPORT/'arctic/source_contracts01';results=ROOT/'results/v2d_persona20/arctic'
    try:
        from arctic_persona20_collect_v3 import collect
    except ModuleNotFoundError as exc:
        if exc.name!='numpy':raise
        # The lightweight system interpreter need not install scientific packages;
        # reuse the already installed native environment for read-only collection.
        python=ROOT.parent/'PersonaRobotBench/.venv-isaac6-v2d/bin/python'
        if not python.is_file():raise
        source='import sys,json;from pathlib import Path;sys.path.insert(0,sys.argv[1]);from arctic_persona20_collect_v3 import collect;print(json.dumps(collect(Path(sys.argv[2]),Path(sys.argv[3]))))'
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
        completed=subprocess.run([str(python),'-B','-c',source,str(ROOT/'scripts'),str(contracts),str(results)],
            env=env,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=300,check=True)
        return json.loads(completed.stdout)
    return collect(contracts,results)


def actionsense():
    folder=REPORT/'actionsense/frozen02';rows=[]
    for entry in read(folder/'selection.json')['cases']:
        p=Path(entry['plan']);plan=read(p);base=p.parent
        result=REPORT/f'actionsense/pacing_v21/clip{entry["clip_id"]}_recompute01/result.json'
        row=dict(dataset='actionsense',clip_id=entry['clip_id'],user_id=entry['user_id'],
          criterion_status='FROZEN_EXPLORATORY_UNCALIBRATED_PROXY_V2_1',execution_status='NOT_RUN',task_success=None,
          persona_constraints_pass=None,joint_task_persona_success=None,physical_quality=None,valid_executions=0,
          model_calls=0,reused_prior_trial=False,result_path=None,persona_metric_version='2.1',
          reason='Frozen source history and qualified CPU preparation; awaiting actual episode and corrected offline scoring.')
        if (base/'launch.json').exists():row.update(execution_status='LAUNCHED',reason='Single original actual episode launched; no result inferred.')
        if result.exists():
            r=read(result)
            if r['schema']!='actionsense.persona20.policy_pause_result/2.1' or r['clip_id']!=entry['clip_id']:
                raise ValueError('Foreign ActionSense correction result')
            for k in ('task_success','persona_constraints_pass','joint_task_persona_success','physical_quality','valid_executions','model_calls'):row[k]=r[k]
            unknown=r['status']=='PERSONA_UNMEASURABLE'
            row.update(execution_status='PERSONA_UNMEASURABLE' if unknown else 'COMPLETED',result_path=str(result),
                       reason=r['reason'] if unknown else 'Independent actual v2.1 policy-pause score; original v1/v2 retained separately.')
        elif (Path(plan['actual_run'])/'run.json').exists():
            native=read(Path(plan['actual_run'])/'run.json')
            row['model_calls']=native.get('model_calls',0)
            if native.get('valid_executions')==1:
                row.update(execution_status='ACTUAL_DONE_SCORE_PENDING',valid_executions=1,task_success=native.get('task_success'),physical_quality=native.get('physical_quality'),reason='Actual native result exists; source-persona scorer not complete.')
            else:row.update(execution_status='BLOCKED',reason=native.get('reason','Native episode did not yield a valid execution'))
        rows.append(row)
    write(REPORT/'actionsense/sample_results.json',dict(schema='v2d.persona20.samples/1',rows=rows,selected_count=len(rows)))


def stats(rows):
    valid=[r for r in rows if r.get('valid_executions')==1]
    task=[r for r in valid if type(r.get('task_success')) is bool]
    persona=[r for r in valid if type(r.get('persona_constraints_pass')) is bool]
    physical=[r for r in valid if type(r.get('physical_quality')) is bool]
    rate=lambda n,d:100*n/d if d else None
    tp=sum(r['task_success'] for r in task);pp=sum(r['persona_constraints_pass'] for r in persona)
    jp=sum(r.get('task_success') is True and r['persona_constraints_pass'] for r in persona)
    phy=sum(r['physical_quality'] for r in physical)
    identities=lambda items:{(r.get('dataset'),str(r['user_id'])) for r in items if r.get('user_id') not in (None,'')}
    return dict(selected=len(rows),selected_user_identities=len(identities(rows)),validated_user_identities=len(identities(valid)),
      criteria_frozen=sum('FROZEN' in r.get('criterion_status','') or 'READY' in r.get('criterion_status','') for r in rows),
      valid_executions=len(valid),task_pass=tp,task_measured=len(task),task_rate_percent=rate(tp,len(task)),
      persona_constraint_pass=pp,persona_measured=len(persona),persona_constraint_rate_percent=rate(pp,len(persona)),
      joint_task_persona_pass=jp,joint_task_persona_rate_percent=rate(jp,len(persona)),
      physical_pass=phy,physical_measured=len(physical),physical_rate_percent=rate(phy,len(physical)),
      persona_unmeasurable=sum(r.get('execution_status')=='PERSONA_UNMEASURABLE' for r in valid),
      persona_scoring_pending=sum(type(r.get('persona_constraints_pass')) is not bool and r.get('execution_status')!='PERSONA_UNMEASURABLE' for r in valid),
      blocked=sum(r.get('execution_status')=='BLOCKED' for r in rows),
      execution_errors=sum(r.get('execution_status')=='ERROR' and not r.get('valid_executions') for r in rows),
      unfinished=sum(r.get('valid_executions',0)==0 and r.get('execution_status') not in ('BLOCKED','ERROR') for r in rows),
      reused_prior_trials=sum(bool(r.get('reused_prior_trial')) for r in valid),model_calls=sum(r.get('model_calls') or 0 for r in valid),
      new_model_calls=sum(r.get('model_calls') or 0 for r in valid if not r.get('reused_prior_trial')),
      recorded_model_invocations=sum(r.get('model_calls') or 0 for r in rows),
      new_recorded_model_invocations=sum(r.get('model_calls') or 0 for r in rows if not r.get('reused_prior_trial')))


def summarize():
    actionsense();rows=[];missing=[];interim=[];inputs=[];per={}
    for dataset,folder in DATASETS.items():
        path=REPORT/folder/'sample_results.json'
        if dataset=='arctic':
            # Fresh read-only view includes malformed-response invocations and
            # terminal errors; leave the live pinned v1 observer untouched.
            path=REPORT/folder/'latest_invocations_v3.json'
            write(path,fresh_arctic_status())
        if not path.exists() and dataset=='wlasl' and (REPORT/folder/'interim_sample_results01.json').exists():
            path=REPORT/folder/'interim_sample_results01.json';interim.append(dataset)
        if not path.exists():missing.append(dataset);per[dataset]=None;continue
        raw=path.read_bytes()
        inputs.append(dict(dataset=dataset,path=str(path),sha256=hashlib.sha256(raw).hexdigest()))
        doc=json.loads(raw);subset=doc['rows'] if isinstance(doc,dict) else doc
        if len(subset)!=20 or len({r['clip_id'] for r in subset})!=20:raise ValueError('Each frozen dataset must have20 distinct selected IDs: '+dataset)
        if any(r['dataset']!=dataset for r in subset):raise ValueError('Dataset identity mismatch')
        rows.extend(subset);per[dataset]=stats(subset)
    summary=dict(schema='v2d.persona20.aggregate/1',updated_at=datetime.now(timezone.utc).isoformat(),
      status='IN_PROGRESS' if missing or interim or any(v and(v['unfinished'] or v['persona_scoring_pending']) for v in per.values()) else 'TERMINAL',
      expected_datasets=4,target_cases=80,cohort_manifests_missing=missing,interim_cohorts=interim,input_manifests=inputs,per_dataset=per,overall=stats(rows),
      scope='Source-history development proxies, not held-out preference validity. Each case has one actual episode; pending/control-only cases are excluded. Legacy native persona null remains unchanged; this aggregate reads the versioned scorer supplements.',
      primary_task_criteria='Original task checkers unchanged',persona_metric='Show standalone constraint rate AND joint Task+Persona rate separately.',
      actionsense_metric_version='2.1 boundary/unknown implementation correction; source bounds and all original scores unchanged.')
    summary['model_call_semantics']='model_calls/new_model_calls count valid episodes; recorded_model_invocations also includes recorded pending/error calls. ARCTIC counts provider invocation receipts, including rejected responses, separately from accepted decisions.'
    write(REPORT/'summary.json',summary)
    buffer=io.StringIO(newline='');writer=csv.DictWriter(buffer,fieldnames=FIELDS,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    (REPORT/'sample_results.csv').write_text(buffer.getvalue())
    def frac(v,n,d):return f"{v[n]}/{v[d]}" if v else 'Cohort not yet frozen'
    lines=['# Persona20 actual evaluation status','',f"Updated: {summary['updated_at']} · {summary['status']}",'',
      'All rates exclude pending and blocked trials. Persona constraint satisfaction is separate from joint Task+Persona success. Source history scores are development proxies, not validated stable preferences. ActionSense uses the separately versioned v2.1 boundary correction; original v1/v2 remain available. Unmeasurable persona is null, counted separately from pending scoring.','',
      '| Dataset | Selected | User IDs | Actual valid | Task PASS | Persona constraint PASS | Joint Task+Persona PASS | Physical PASS | Blocked | Execution error | Pending |',
      '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for dataset,v in per.items():
        if v is None:lines.append(f'| {dataset} | Selection pending | — | — | — | — | — | — | — | — | — |');continue
        lines.append(f"| {dataset} | {v['selected']} | {v['selected_user_identities']} | {v['valid_executions']} | {frac(v,'task_pass','task_measured')} | {frac(v,'persona_constraint_pass','persona_measured')} | {frac(v,'joint_task_persona_pass','persona_measured')} | {frac(v,'physical_pass','physical_measured')} | {v['blocked']} | {v['execution_errors']} | {v['unfinished']} |")
    lines.extend(['','Exact percentages and denominators: [summary.json](summary.json). Every selected source, pending status, reason and result path: [sample_results.csv](sample_results.csv).','',
      'The existing native runner can still display legacy source-persona N/A. The versioned result paths in this table contain the new independent scores; original run files and actions are preserved.',''])
    (REPORT/'summary.md').write_text('\n'.join(lines))
    return summary


if __name__=='__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    result=summarize();print(json.dumps({k:result[k] for k in ('status','cohort_manifests_missing','per_dataset')},indent=2))
