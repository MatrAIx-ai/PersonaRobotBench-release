"""One source406 startup-only recovery, before any model request or motion.

Preserves the original ERROR. No native, profile, scene, environment or budget
change: only fresh output/log locations and explicit retained-failure evidence.
"""
import copy
import fcntl
import json
import os
from pathlib import Path
import subprocess
import arctic_persona_pilot as common

ROOT=Path(__file__).resolve().parents[1]
S=Path('/home/haichao/code/persona_pilot_staging/validation_runs/arctic_persona20_20261114')
OLD=S/'source406_prepare03'
OUT=S/'source406_startup_recovery01'
OLD_SHA='99f0391f5c785670bb9e038d7a9c88cd184ca007067a77161319681694006ffe'
PYTHON='/home/haichao/code/PersonaRobotBench/.venv-isaac6-v2d/bin/python'

def validate_failure(run, execution, started, guard, episode_files, request_files):
    common.require(run['clip_id']==406 and run['status']=='ERROR' and run['valid_executions']==0,'Only original406 infrastructure ERROR')
    common.require(execution['driver_exit']==-6 and execution['broker_exit']==0 and not execution['owned_pids'],'Original processes have not cleanly ended')
    common.require(started['status']=='STARTING' and started['number']==406 and started['model_calls']==0,'A model/motion attempt cannot be repeated')
    common.require(episode_files==['execution_started.json'] and not request_files,'Any model request or actual trace blocks startup recovery')
    common.require(guard['status']=='exited' and guard['child_exit_code']==1 and not guard['cleanup']['remaining'],'Original guard is not terminal')

def prepare():
    common.require(common.sha(OLD/'model_plan.json')==OLD_SHA,'Original plan changed')
    old=json.loads((OLD/'model_plan.json').read_text());h=json.loads((OLD/'review_handoff.json').read_text())
    launch=json.loads((OLD/'launch_receipt.json').read_text());common.require(launch['plan']==common.artifact(OLD/'model_plan.json'),'Original launch mismatch')
    a=Path(old['output_root']);job=a/'001_clip406_persona20';native=job/'arctic';ep=native/'episode'
    files=[job/'run.json',native/'execution.json',ep/'execution_started.json',OLD/'outer_guard/guard.json']
    run,execution,started,guard=[json.loads(p.read_text())for p in files]
    # The public response_schema.json is an input, not a broker invocation.
    # Actual request/response payloads live only under the worker's spool.
    requests=[str(p)for p in (native/'job/spool').rglob('*') if p.is_file()]
    validate_failure(run,execution,started,guard,sorted(p.name for p in ep.iterdir()),requests)
    common.require('gilstate_tss_set' in (native/'physics.log').read_text() and 'get_dof_limits' in (native/'physics.log').read_text(),'Expected pre-motion SDK initialization failure absent')
    common.require(not Path('/proc',str(launch['pid'])).exists() and not Path('/proc',str(guard['child_pid'])).exists(),'Old processes still exist')
    with Path(old['shared_lock']).open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(lock,fcntl.LOCK_UN)
    for ref in old['inputs']:common.verify(ref)
    common.require(not OUT.exists(),'Only one initialization recovery authorized')
    actual=ROOT/'results/v2d_persona20/arctic/source406_02'
    common.require(not actual.exists(),'Recovery attempt already exists')
    OUT.mkdir()
    proof=dict(schema='arctic406.pre_model_startup_recovery/1',original_plan=common.artifact(OLD/'model_plan.json'),
        original_launch=common.artifact(OLD/'launch_receipt.json'),original_evidence=[common.artifact(p)for p in files+[native/'physics.log',native/'broker.log']],
        model_requests=0,native_trace_rows=0,old_processes_exited=True,shared_lock_free_at_preparation=True,
        no_scene_profile_runtime_environment_or_numeric_changes=True,one_initialization_recovery_only=True,
        original_error_preserved=True,no_scored_model_retry=True)
    common.write(OUT/'retained_error_receipt.json',proof)
    plan=copy.deepcopy(old)
    command=list(old['command']);command[command.index('--output-root')+1]=str(actual)
    plan.update(output_root=str(actual),command=command,launcher_log=str(OUT/'actual_batch.log'),
        native_start_marker=str(actual/'001_clip406_persona20/arctic/physics.log'),
        startup_recovery=common.artifact(OUT/'retained_error_receipt.json'))
    plan['inputs'] += [common.artifact(OUT/'retained_error_receipt.json'),common.artifact(__file__)]
    common.write(OUT/'model_plan.json',plan)
    # Reuse the exact preflighted launcher bytes; no replacement native imports.
    argv=list(h['launch_command'])
    for flag,value in [('--out',str(OUT/'outer_guard')),('--lock',str(OUT/'duplicate_attempt.lock')),
                       ('--plan',str(OUT/'model_plan.json')),('--plan-sha256',common.sha(OUT/'model_plan.json'))]:
        common.require(argv.count(flag)==1,'Ambiguous original launch flag');argv[argv.index(flag)+1]=value
    environment=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    environment.pop('PRB_ISAAC_LOCK_HELD',None)
    inner=argv[argv.index('--')+1:]+['--preflight-only']
    with (OUT/'fresh_preflight.log').open('x')as stream:
        result=subprocess.run(inner,cwd=old['producer_root'],env=environment,stdout=stream,stderr=subprocess.STDOUT,timeout=300)
    common.require(result.returncode==0,'Recovery input preflight failed')
    common.write(OUT/'review_handoff.json',dict(status='PREPARED_NOT_LAUNCHED',plan=common.artifact(OUT/'model_plan.json'),
        launch_command=argv,shared_native_lock=old['shared_lock'],original_error=proof,automatic_retries=0,new_model_calls=0,new_simulations=0))
    print(json.dumps(dict(handoff=str(OUT/'review_handoff.json'),plan=common.artifact(OUT/'model_plan.json'))))

if __name__=='__main__':prepare()
