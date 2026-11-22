"""Bounded one-shot continuation gated by own fresh controls and prior batch.

No control replay, model retry, geometry/threshold change or scored-FAIL
exclusion is performed. Failed native qualification leaves the model unrun.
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


def save(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def run(args,log,timeout):
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PRB_ARCTIC_REGISTRY_B05='1')
    with log.open('xb') as stream:
        p=subprocess.run([PYTHON,'-B',*map(str,args)],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=timeout)
    common.require(p.returncode==0,'Retained integration failure: '+str(log))


def execute(plan_path,expected):
    common.require(common.sha(plan_path)==expected,'Continuation plan changed')
    p=json.loads(plan_path.read_text());out=plan_path.parent;common.require(not (out/'state.json').exists(),'Fresh continuation only')
    state={'status':'WAITING_FOR_FRESH_CONTROLS','prepared':[],'unqualified':[],'automatic_model_retries':0};save(out/'state.json',state)
    start=time.monotonic();seen=set();handoffs={}
    try:
        while len(seen)<len(p['cases']):
            common.require(time.monotonic()-start<14400,'Bounded qualification wait expired')
            for ref in p['code_inputs']:common.verify(ref)
            for row in p['cases']:
                i=row['source']
                if i in seen:continue
                common.verify(row['package']);common.verify(row['geometry'])
                dispatch=Path(row['package']['path']).parent/'native_controls_run01/dispatch.json';d=json.loads(dispatch.read_text())
                if d['status'] in ('MEASURED_CONTROL_ACCEPTANCE_REJECTED','ERROR'):
                    state['unqualified'].append({'source':i,'control_status':d['status'],'evidence':common.artifact(dispatch),'model_outcome':None});seen.add(i);save(out/'state.json',state);continue
                if d['status']!='PASS_FRESH_SOURCE_SPECIFIC_CONTROLS':continue
                package=json.loads(Path(row['package']['path']).read_text());prep=Path(row['prepare']);actual=Path(row['actual'])
                run([ROOT/'scripts/arctic_persona20_native_cases.py','--source-contracts',p['source_contracts'],'--geometry',row['geometry']['path'],
                    '--out',prep,'--actual',actual,'--number',i,'--candidate',package['candidate'],'--controls',dispatch.parent/'controls_manifest.json'],out/f'prepare{i}.log',700)
                h=json.loads((prep/'review_handoff.json').read_text());n=h['launch_command'].index('--max-rss-gib');h['launch_command'][n+1]='6'
                h['resource_guard_revision']={'original_handoff':common.artifact(prep/'review_handoff.json'),'reason':'416 postexecution audit exceeded3GiB after all motion. Isolated6GiB cap, shared native lock and unchanged semantics; no model retry.'}
                new=prep/'review_handoff_guard02.json';common.write(new,h);handoffs[i]=common.artifact(new);seen.add(i)
                state['prepared'].append({'source':i,'handoff':handoffs[i],'control_gate':common.artifact(dispatch)});save(out/'state.json',state)
            time.sleep(10)
        state['status']='WAITING_FOR_PRIOR_DECLARED_SEQUENCE';save(out/'state.json',state)
        while True:
            common.require(time.monotonic()-start<14400,'Bounded prior-sequence wait expired')
            prior=json.loads(Path(p['prior_sequence_state']).read_text())
            if prior['status']=='ALL_DECLARED_ONE_SHOT_TRIALS_CLOSED':break
            common.require(prior['status']=='RUNNING','Prior actual integration failure; no automatic continuation')
            time.sleep(10)
        sequence=out/'actual_sequence';sequence.mkdir();seq={'schema':'arctic.persona20.bounded_sequence/1','sources':sorted(handoffs),
            'handoffs':[handoffs[i] for i in sorted(handoffs)],'code_inputs':p['sequence_code_inputs'],
            'maximum_actuals_per_source':1,'automatic_retries':0,'own_qualification_required':True,'source411_smoke_gate':p['source411_smoke_gate']}
        common.write(sequence/'plan.json',seq);state['status']='ONE_SHOT_QUALIFIED_SEQUENCE_RUNNING';save(out/'state.json',state)
        run([ROOT/'scripts/arctic_persona20_sequence.py','--plan',sequence/'plan.json','--plan-sha256',common.sha(sequence/'plan.json')],out/'actual_sequence.log',20000)
        state['status']='DECLARED_CONTINUATION_FINISHED';save(out/'state.json',state)
    except BaseException as exc:
        state.update(status='STOPPED_RETAINED_ERROR_NO_RETRY',error=type(exc).__name__+': '+str(exc));save(out/'state.json',state);raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True);p.add_argument('--plan-sha256',required=True);a=p.parse_args();execute(a.plan.resolve(),a.plan_sha256)
