#!/usr/bin/env python3
"""Serialize an explicitly frozen list of already qualified one-shot trials.

Each native worker still acquires the shared lock and enforces its own budget.
This observer never retries a model trial. Completed scored FAILs are retained;
an integration ERROR stops the remaining sequence for diagnosis.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import arctic_persona_pilot as common

ROOT=Path(__file__).resolve().parents[1]
PYTHON='/home/haichao/code/PersonaRobotBench/.venv-isaac6-v2d/bin/python'


def guard_pending(status):
    return status in ('not_started','waiting_shared_gpu_lock','running','queued','waiting','starting')


def save_state(path,value):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temporary.replace(path)


def call(args,log):
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    with log.open('xb') as stream:
        result=subprocess.run([PYTHON,'-B',*map(str,args)],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=300)
    common.require(result.returncode==0,'Offline closure failed; retained '+str(log))


def execute(plan_path,expected):
    common.require(common.sha(plan_path)==expected,'Sequence plan changed')
    plan=json.loads(plan_path.read_text());out=plan_path.parent
    common.require(not (out/'sequence.json').exists(),'Fresh sequence only; never retry')
    state={'status':'RUNNING','completed':[],'current':None,'model_retries':0}
    save_state(out/'sequence.json',state)
    try:
        for row in plan['handoffs']:
            for ref in plan['code_inputs']:common.verify(ref)
            path=common.verify(row);h=json.loads(path.read_text());native_plan=common.verify(h['plan']);p=json.loads(native_plan.read_text())
            state['current']=p['source'];save_state(out/'sequence.json',state)
            launch=path.parent/'launch_receipt.json'
            if not launch.exists():call([ROOT/'scripts/arctic_persona20_launch.py','--handoff',path],out/f'launch{p["source"]}.log')
            else:
                receipt=json.loads(launch.read_text());common.require(receipt['plan']==h['plan'],'Existing actual belongs to another plan')
            guard=path.parent/'outer_guard/guard.json';start=time.monotonic()
            while True:
                common.require(time.monotonic()-start<4700,'Outer guard did not become terminal within its bounded wall budget')
                if guard.exists():
                    v=json.loads(guard.read_text())
                    if not guard_pending(v['status']):
                        common.require(v['status']=='exited' and v['child_exit_code']==0,'Actual integration/guard error; no retry: '+str(guard));break
                time.sleep(5)
            actual=Path(p['output_root']);batch=json.loads((actual/'batch.json').read_text())
            common.require(len(batch['runs'])==1,'Expected exactly one actual')
            b=batch['runs'][0];run=Path(b['run_dir'])/'run.json';r=json.loads(run.read_text())
            common.require(r['status']=='COMPLETED' and r['valid_executions']==1,'Actual not evaluable; no retry')
            archive=Path(b['archive']['manifest_path']);supplement=actual/'criterion_supplement01/manifest.json'
            call([ROOT/'scripts/arctic_persona20_archive.py','--plan',native_plan,'--archive',archive,'--geometry',p['geometry']['path'],'--out',supplement.parent],out/f'supplement{p["source"]}.log')
            call([ROOT/'scripts/arctic_persona20_measure.py','score','--criterion',p['persona_criterion']['path'],'--geometry',p['geometry']['path'],
                  '--run',run,'--archive',archive,'--supplement',supplement,'--out',actual/'persona_experimental_score01'],out/f'score{p["source"]}.log')
            call([ROOT/'scripts/arctic_persona20_audit.py','--plan',native_plan,'--plan-sha256',h['plan']['sha256'],'--supplement',supplement,
                  '--out',actual/'independent_native_review01.json'],out/f'audit{p["source"]}.log')
            call([ROOT/'scripts/arctic_persona20_collect.py'],out/f'collect{p["source"]}.log')
            score=json.loads((actual/'persona_experimental_score01/summary.json').read_text())
            state['completed'].append({'source':p['source'],'run':common.artifact(run),'score':common.artifact(actual/'persona_experimental_score01/summary.json'),
                'task_success':score['task_success'],'physical_quality':score['physical_quality'],'persona_constraints_pass':score['persona_constraints_pass'],'model_calls':score['actual_model_calls']})
            save_state(out/'sequence.json',state)
        state.update(status='ALL_DECLARED_ONE_SHOT_TRIALS_CLOSED',current=None)
    except BaseException as exc:
        state.update(status='STOPPED_RETAINED_ERROR_NO_RETRY',error=type(exc).__name__+': '+str(exc));raise
    finally:save_state(out/'sequence.json',state)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True);p.add_argument('--plan-sha256',required=True);a=p.parse_args();execute(a.plan.resolve(),a.plan_sha256)
