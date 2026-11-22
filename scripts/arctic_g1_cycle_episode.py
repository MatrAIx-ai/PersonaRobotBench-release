"""Bound one frozen cycle worker and the existing broker inside the shared guard."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from arctic_g1_cycle_job import load_job, artifact
from arctic_g1_cycle_loader import require_context
from astra_process import terminate_group


def provider_options(values):
    allowed={'--backend','--identity-retries','--api-key-env','--api-base-url-env'}
    if len(values)%2 or len(set(values[::2]))!=len(values[::2]) or not set(values[::2])<=allowed:
        raise ValueError('Only explicit provider selectors are accepted')
    options=dict(zip(values[::2],values[1::2]))
    if options.get('--backend')not in ('codex','api'):
        raise ValueError('Explicit existing model backend required')
    if options['--backend']=='codex':
        if options!={'--backend':'codex','--identity-retries':'0'}:
            raise ValueError('First authored402 model trial permits no identity retry')
    else:
        import re
        if set(options)!={'--backend','--api-key-env','--api-base-url-env'} or any(
                not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', options[key]) for key in ('--api-key-env','--api-base-url-env')):
            raise ValueError('Only API environment-variable names are accepted')
    return values


def command(contract, job, role, arguments, *, wrapped=False):
    loader=contract['model_sources']['scripts/arctic_g1_cycle_loader.py']['path']
    values=[contract['runtime']['python'],loader,'--job',str(job),
        '--contract-sha256',artifact(job/'contract.json')['sha256'],
        '--origin-receipt',str(job/'executed_modules'/(role+'.json')),'--role',role,'--',*map(str,arguments)]
    return ([contract['runtime']['wrapper']] if wrapped and contract['runtime']['wrapper'] else [])+values


def run(job,out,*,wall_s,broker_options):
    require_context(job,('episode',))
    contract,_,_,task,_=load_job(job)
    if os.environ.get('PRB_ISAAC_LOCK_HELD')!='1' or os.environ.get('PRB_ISAAC_LOCK')!=contract['runtime']['lock_path']:
        raise ValueError('Run the episode inside the reviewed shared resource guard')
    if type(wall_s)not in (int,float) or not 180<=wall_s<=1800:
        raise ValueError('Use a bounded180..1800second complete model episode')
    provider_options(broker_options)
    job,out=Path(job).resolve(strict=True),Path(out).resolve(strict=True)
    if (out/'execution.json').exists() or (out/'episode').exists():
        raise FileExistsError('Preserve earlier model episode')
    broker=command(contract,job,'broker',['--host','local','--remote-spool',job/'spool','--work',job/'inference',
        '--reasoning-effort','medium','--workers','1','--task-filter',task['key'],'--prompt-policy','v1',
        '--max-requests',str(contract['budget']['max_decisions']),'--drain-file',job/'broker.drain',*broker_options])
    driver=command(contract,job,'worker',['--job',job,'--out',out/'episode','--wall-seconds',str(wall_s-45.),'--request-timeout','120'],wrapped=True)
    state=dict(status='STARTING_GUARDED_MODEL_EPISODE',contract=artifact(job/'contract.json'),driver_command=driver,broker_command=broker,
        driver_exit=None,broker_exit=None,source_use_outcome='NOT_VALIDATED',source_persona_outcome='NOT_VALIDATED')
    def save():
        temporary=out/'execution.tmp';temporary.write_text(json.dumps(state,indent=2)+'\n');temporary.replace(out/'execution.json')
    def interrupted(number,_frame):raise KeyboardInterrupt('Cycle supervisor signal '+str(number))
    handlers={sig:signal.signal(sig,interrupted)for sig in (signal.SIGTERM,signal.SIGINT)}
    b=d=None;started=time.monotonic();save()
    (out/'active_started.json').write_text(json.dumps(dict(contract=artifact(job/'contract.json'),time_unix_s=time.time()))+'\n')
    try:
        with(out/'broker.log').open('x')as bl,(out/'physics.log').open('x')as dl:
            b=subprocess.Popen(broker,cwd=job,stdout=bl,stderr=subprocess.STDOUT,start_new_session=True)
            d=subprocess.Popen(driver,cwd=job,stdout=dl,stderr=subprocess.STDOUT,start_new_session=True)
            state.update(status='RUNNING',owned_pids=[b.pid,d.pid]);save()
            while d.poll()is None:
                elapsed=time.monotonic()-started
                if elapsed>wall_s-45.:raise TimeoutError('Bounded authored402 model episode timeout')
                if b.poll()not in(None,0):raise RuntimeError('Existing broker failed; preserve raw inference evidence')
                if elapsed>180 and not list((job/'spool').glob('*/requests/*.json')):
                    raise TimeoutError('Native startup produced no measured model request in180seconds')
                time.sleep(.25)
    except BaseException as error:
        state.update(status='ERROR',error_type=type(error).__name__,error=str(error));raise
    finally:
        try:
            if d is not None:state['driver_cleanup']=terminate_group(d)
            (job/'broker.drain').touch()
            if b is not None:
                try:b.wait(timeout=30)
                except subprocess.TimeoutExpired:state['broker_cleanup']=terminate_group(b)
            state.update(driver_exit=d.returncode if d else None,broker_exit=b.returncode if b else None,
                elapsed_s=time.monotonic()-started,owned_pids=[],model_invocations=len(list((job/'inference').glob('*/invocation.json'))))
            if state['status']!='ERROR':state['status']='COMPLETED'if state['driver_exit']==state['broker_exit']==0 else'ERROR'
            save()
        finally:
            for sig,handler in handlers.items():signal.signal(sig,handler)
    if state['status']!='COMPLETED':raise RuntimeError('Native/model subprocess failed; inspect execution.json')
    return state


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--wall-seconds',type=float,default=900.);parser.add_argument('--broker-options-json',required=True)
    args=parser.parse_args();run(args.job,args.out,wall_s=args.wall_seconds,broker_options=json.loads(args.broker_options_json))


if __name__=='__main__':main()
