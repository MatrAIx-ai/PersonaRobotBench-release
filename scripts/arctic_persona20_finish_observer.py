"""Observe one existing406/413 trial and close its saved evidence; never launch."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
PYTHON='/home/haichao/code/PersonaRobotBench/.venv-isaac6-v2d/bin/python'

def artifact(path):
    p=Path(path).resolve();raw=p.read_bytes();return dict(path=str(p),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

def require(value,message):
    if not value:raise ValueError(message)

def verify(ref):require(artifact(ref['path'])==ref,'Frozen bytes changed: '+ref['path']);return Path(ref['path'])

def observe(plan_path,expected,out):
    require(artifact(plan_path)['sha256']==expected,'Plan changed');plan=json.loads(plan_path.read_text())
    require(plan['source'] in (406,413),'Only two final reserved sources')
    launch=plan_path.parent/'launch_receipt.json';require(json.loads(launch.read_text())['plan']==artifact(plan_path),'No existing exact launched trial')
    require(not out.exists(),'Fresh observer closure only');out.mkdir()
    state=dict(status='OBSERVING_EXISTING_ONLY',plan=artifact(plan_path),launch=artifact(launch),observer=artifact(__file__),new_model_calls=0,new_simulations=0,automatic_retries=0)
    def save():
        p=out/'state.tmp';p.write_text(json.dumps(state,indent=2)+'\n');p.replace(out/'state.json')
    def call(script,args,label):
        ref=next(r for r in plan['inputs']if r['path']==str(script));verify(ref)
        argv=[PYTHON,'-B',str(script),*map(str,args)]
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
        with(out/(label+'.log')).open('x')as stream:
            stream.write(json.dumps(argv)+'\n');stream.flush();result=subprocess.run(argv,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=600)
        require(result.returncode==0,'Offline closure failed: '+label)
    save()
    try:
        start=time.monotonic();guard=plan_path.parent/'outer_guard/guard.json'
        while True:
            require(time.monotonic()-start<6000,'Existing guard did not become terminal')
            if guard.exists():
                g=json.loads(guard.read_text())
                if g['status']=='exited':
                    require(g['child_exit_code']==0,'Retained actual ERROR; no retry or fabricated score');break
                require(g['status'] in ('running','queued','waiting_shared_gpu_lock','not_started'),'Retained unexpected guard termination')
            time.sleep(5)
        actual=Path(plan['output_root']);batch=json.loads((actual/'batch.json').read_text())
        require(len(batch['runs'])==1 and batch['runs'][0]['clip_id']==plan['source'],'Foreign actual')
        row=batch['runs'][0];run=Path(row['run_dir'])/'run.json';r=json.loads(run.read_text())
        require(r['status']=='COMPLETED' and r['valid_executions']==1,'Unscorable actual preserved')
        archive=Path(row['archive']['manifest_path']);supplement=actual/'criterion_supplement01/manifest.json'
        call(ROOT/'scripts/arctic_persona20_archive.py',['--plan',plan_path,'--archive',archive,'--geometry',plan['geometry']['path'],'--out',supplement.parent],'supplement')
        call(ROOT/'scripts/arctic_persona20_measure.py',['score','--criterion',plan['persona_criterion']['path'],'--geometry',plan['geometry']['path'],'--run',run,'--archive',archive,'--supplement',supplement,'--out',actual/'persona_experimental_score01'],'score')
        auditor=verify(plan['independent_auditor'])
        call(auditor,['--plan',plan_path,'--plan-sha256',expected,'--supplement',supplement,'--out',actual/'independent_native_review01.json'],'independent_audit')
        score=json.loads((actual/'persona_experimental_score01/summary.json').read_text())
        state.update(status='VALID_ACTUAL_AND_OFFLINE_SCORE_CLOSED',clip_id=plan['source'],run=artifact(run),score=artifact(actual/'persona_experimental_score01/summary.json'),independent_review=artifact(actual/'independent_native_review01.json'),
            task_success=score['task_success'],physical_quality=score['physical_quality'],persona_constraints_pass=score['persona_constraints_pass'],model_calls=score['actual_model_calls'])
    except BaseException as e:state.update(status='STOPPED_RETAINED_ERROR_NO_RETRY',error=type(e).__name__+': '+str(e));raise
    finally:save()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True);p.add_argument('--plan-sha256',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();observe(a.plan.resolve(),a.plan_sha256,a.out.resolve())
