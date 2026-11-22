"""CPU-only source413 closure with explicit original-checker retention.

The old partial archive and run remain unchanged. Numeric persona/task/physical
formulas are reused verbatim; this repairs missing checker archive classification.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import types

ROOT=Path(__file__).resolve().parents[1]
SCRIPTS=ROOT/'scripts'
PYTHON='/home/haichao/code/PersonaRobotBench/.venv-isaac6-v2d/bin/python'
LEGACY_REPAIR_PLAN='0138e024918a3a558a72711eac841a5d2109bb7034d8763d6cb56d4f069e5f1f'

def artifact(path):
    p=Path(path).resolve();raw=p.read_bytes();return dict(path=str(p),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

def require(ok,message):
    if not ok:raise ValueError(message)

def verify(ref):require(artifact(ref['path'])==ref,'Changed input: '+ref['path']);return Path(ref['path'])

def complete(plan_path,expected,out,score_name='persona_experimental_score01'):
    require(artifact(plan_path)['sha256']==expected,'Plan changed');plan=json.loads(plan_path.read_text())
    require(plan['source']==413 and plan['producer_commit']=='4ac9b5b787ba0b3f9282fa0449b59d98534d08b2','Exact qualified source413 model route required')
    require(score_name in ('persona_experimental_score01','persona_score01'),'Explicit score sidecar name required')
    actual=Path(plan['output_root']);batch=json.loads((actual/'batch.json').read_text());require(len(batch['runs'])==1 and batch['runs'][0]['clip_id']==413,'Foreign source batch')
    row=batch['runs'][0];run=Path(row['run_dir'])/'run.json';value=json.loads(run.read_text())
    require(value['status']=='COMPLETED'and value['valid_executions']==1,'No valid actual; never score an ERROR as FAIL')
    original=Path(row['archive']['manifest_path']);require(not out.exists(),'Fresh CPU closure required');out.mkdir()
    codes=[Path(__file__),SCRIPTS/'arctic_persona20_laptop_retention.py',SCRIPTS/'arctic_persona20_laptop_episode_audit_v2.py',SCRIPTS/'arctic_persona20_laptop_storage.py']
    for code in codes:
        found=[r for r in plan['inputs']if Path(r['path']).resolve()==code.resolve()]
        if found:require(len(found)==1 and artifact(code)==found[0],'New closure code differs from prelaunch pin')
        else:require(expected==LEGACY_REPAIR_PLAN,'Future source413 closure must be pinned before execution')
    refs=[artifact(p)for p in codes]
    def call(script,args,label):
        if script in codes:
            verify(refs[codes.index(script)])
        else:
            expected_ref=next(r for r in plan['inputs']if Path(r['path']).resolve()==script.resolve());verify(expected_ref)
        argv=[PYTHON,'-B',str(script),*map(str,args)]
        with(out/(label+'.log')).open('x')as stream:
            stream.write(json.dumps(argv)+'\n');stream.flush()
            result=subprocess.run(argv,cwd=ROOT,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'),stdout=stream,stderr=subprocess.STDOUT,timeout=600)
        require(result.returncode==0,'CPU closure failed: '+label)
    retention_path=codes[1];raw=retention_path.read_bytes();require(hashlib.sha256(raw).hexdigest()==refs[1]['sha256'],'Retention verifier source changed')
    retention=types.ModuleType('_checked_laptop_retention');retention.__file__=str(retention_path);exec(compile(raw,str(retention_path),'exec'),retention.__dict__)
    view_dir=actual/'task_checker_retention01';view=view_dir/'manifest.json'
    if not view.exists():retention.create(plan_path,original,view_dir)
    retention.verify(view,original,plan_path)
    storage_path=codes[3];raw=storage_path.read_bytes();require(hashlib.sha256(raw).hexdigest()==refs[3]['sha256'],'Storage adapter changed')
    storage=types.ModuleType('_checked_laptop_storage');storage.__file__=str(storage_path);exec(compile(raw,str(storage_path),'exec'),storage.__dict__)
    storage_dir=actual/'task_checker_storage02';stored_view=storage_dir/'manifest.json'
    if not stored_view.exists():storage.create(plan_path,original,view,storage_dir)
    storage.verify(stored_view,original,plan_path)
    view=stored_view
    supplement=actual/'criterion_supplement02/manifest.json'
    call(SCRIPTS/'arctic_persona20_archive.py',['--plan',plan_path,'--archive',view,'--geometry',plan['geometry']['path'],'--out',supplement.parent],'supplement')
    call(SCRIPTS/'arctic_persona20_measure.py',['score','--criterion',plan['persona_criterion']['path'],'--geometry',plan['geometry']['path'],'--run',run,'--archive',view,'--supplement',supplement,'--out',actual/score_name],'score')
    call(codes[2],['--plan',plan_path,'--plan-sha256',expected,'--supplement',supplement,'--archive-view',view,'--retention-source-sha256',refs[1]['sha256'],'--storage-source-sha256',refs[3]['sha256'],'--out',actual/'independent_native_review01.json'],'independent_audit')
    storage.verify(view,original,plan_path)
    for ref in refs:verify(ref)
    result=dict(status='VALID_ACTUAL_AND_OFFLINE_SCORE_CLOSED',clip_id=413,plan=artifact(plan_path),run=artifact(run),
        persona_score=artifact(actual/score_name/'summary.json'),independent_review=artifact(actual/'independent_native_review01.json'),
        original_archive=artifact(original),archive_view=artifact(view),criterion_supplement=artifact(supplement),closure_code=refs,
        repair_scope='Original frozen checker bytes retained with observed/static provenance; no formula/threshold change',
        original_archive_run_or_scores_changed=False,new_model_calls=0,new_simulations=0)
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result));return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True);p.add_argument('--plan-sha256',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--score-name',default='persona_experimental_score01');a=p.parse_args();complete(a.plan.resolve(),a.plan_sha256,a.out.resolve(),a.score_name)
