"""Read-only canonical collection of the selected WLASL20 genuine attempts.

Never retries, rates a missing trace, or changes original run outcomes. The
already-completed314 prospective pilot is explicitly reused and counted apart.
"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path('/home/haichao/code/PersonaRobotBench-source-adapter-repair-20261113')
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def art(p):return {'path':str(Path(p).resolve()),'sha256':sha(p)}
def require(ok,msg):
    if not ok:raise ValueError(msg)
def collect(base,out):
    base=Path(base).resolve();out=Path(out).resolve();require(not out.exists(),'Fresh collection required')
    selection=read(base/'suite01/selection.json');ids=selection['selected_ids'];require(len(ids)==len(set(ids))==20 and 314 in ids,'Exact20 selection missing')
    rows=[];inputs={str(base/'suite01/selection.json'):sha(base/'suite01/selection.json')}
    for number in ids:
        reused=number==314
        package=(ROOT/'results/v2d_persona_pilot/wlasl314_20261114_attempt01')if reused else ROOT/f'results/v2d_persona20/wlasl/clip{number}_attempt01'
        folder=base/f'clip{number}_run01';result_path=package/'persona/result.json'
        row=dict(clip_id=number,dataset='wlasl',user_id='4',criterion_status='FROZEN_PROSPECTIVE_DEVELOPMENT',execution_status='PENDING',task_success=None,persona_constraints_pass=None,joint_task_persona_success=None,physical_quality=None,valid_executions=0,model_calls=None,result_path=None,reason=None,reused_prior_trial=reused,new_executions=0)
        if result_path.exists():
            r=read(result_path);require(r['clip_id']==number and r['source_condition']['user_id']=='4','Foreign result')
            staged_result=folder/'score/result.json'
            if not reused and staged_result.exists():require(sha(staged_result)==sha(result_path),'Staged and retained score differ')
            source=Path(r['source_run']['path']);require(sha(source)==r['source_run']['sha256'],'Original run changed');run=read(source)
            require(run['status']=='COMPLETED'and run['valid_executions']==1 and run['task_success']==r['task_success'],'Invalid original actual')
            retain=read(package/'retention_manifest.json');require(retain['clip_id']==number and retain['source_run']['sha256']==r['source_run']['sha256'],'Foreign retained episode')
            for f in retain['files']:
                p=(package/f['path']).resolve();require(p.is_relative_to(package.resolve())and sha(p)==f['sha256'],'Retained evidence changed');inputs[str(p)]=f['sha256']
            criterion=r.get('criteria',r.get('private_criteria'));public=r['public_input']
            require(sha(criterion['path'])==criterion['sha256']and sha(public['path'])==public['sha256'],'Changed prospective input')
            retained_criterion=package/'persona/criteria.private.json';retained_public=package/'persona/policy_input.json'
            require(sha(retained_criterion)==criterion['sha256']and sha(retained_public)==public['sha256'],'Retained prospective input differs')
            row.update(execution_status='COMPLETED_VALID',task_success=r['task_success'],persona_constraints_pass=r['persona_constraints_pass'],joint_task_persona_success=bool(r['task_success']and r['persona_constraints_pass']),physical_quality=r['physical_quality'],valid_executions=1,model_calls=r['model_calls'],result_path=str(result_path),result_sha256=sha(result_path),criterion=art(retained_criterion),public_input=art(retained_public),original_input_artifacts=dict(criterion=criterion,public_input=public),retention_manifest=art(package/'retention_manifest.json'),native_actions=r.get('native_actions',r.get('action_count')),new_executions=0 if reused else 1,reason='Already prospective-validated314; same frozen criterion and original request context, not a new trial.'if reused else None)
            inputs[str(source)]=r['source_run']['sha256'];inputs[str(result_path)]=sha(result_path)
        else:
            plan=folder/'plan.json'
            if plan.exists():
                p=read(plan);row.update(criterion=p['criteria'],public_input=p['public_input'])
                runpath=Path(p['actual_directory'])/'run.json'
                if runpath.exists():
                    run=read(runpath);row.update(execution_status=run['status'],task_success=run.get('task_success'),physical_quality=run.get('physical_quality'),valid_executions=run.get('valid_executions',0),model_calls=run.get('metrics',{}).get('model_calls'),result_path=str(runpath),reason='No independent persona sidecar; original terminal/partial result retained.',new_executions=1)
            else:row['reason']='Prospective preparation has not completed; no model outcome inferred.'
        rows.append(row)
    for p,h in inputs.items():require(sha(p)==h,'Evidence changed during collection')
    summary=dict(schema='wlasl20.sample_results.v1',rows=rows,selected_ids=ids,selection=art(base/'suite01/selection.json'),unique_signers=1,source_subject='Released WLASL user4 only;20 sources are not20 independent people.',complete_rows=sum(r['execution_status']=='COMPLETED_VALID'for r in rows),persona_pass=sum(r['persona_constraints_pass']is True for r in rows),task_pass=sum(r['task_success']is True for r in rows),physical_pass=sum(r['physical_quality']is True for r in rows),reused_prior_trials=1,new_executions=sum(r['new_executions']for r in rows),model_calls_new=sum((r['model_calls']or 0)for r in rows if not r['reused_prior_trial']),input_sha256=inputs,new_models_by_collection=0,new_simulations_by_collection=0,original_scores_modified=False)
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x')as f:json.dump(summary,f,indent=2);f.write('\n')
    return {k:v for k,v in summary.items()if k not in ['rows','input_sha256']}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();print(json.dumps(collect(a.base,a.out),indent=2))
if __name__=='__main__':main()
