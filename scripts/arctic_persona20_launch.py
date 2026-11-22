#!/usr/bin/env python3
"""Launch exactly one preflighted new-persona source trial with durable logs."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import arctic_persona_pilot as common


def launch(handoff):
    h=json.loads(handoff.read_text());planpath=common.verify(h['plan']);plan=json.loads(planpath.read_text())
    root=handoff.parent
    common.require(h['status']=='PREPARED_NOT_LAUNCHED','Handoff is not prospective')
    common.require(not (root/'launch_receipt.json').exists() and not Path(plan['output_root']).exists(),'One actual per frozen handoff; no automatic retry')
    common.require(plan['source'] in (401,406,411,412,413,414,416,418,421,425,426,432,433,439,440,447,448,456,457,465),'Foreign source')
    common.require(plan['max_decisions']==20 and plan['max_actions']==80 and plan['max_simulation_seconds']==180,'Unexpected bounded action budget')
    for row in plan['inputs']:common.verify(row)
    argv=h['launch_command']
    common.require(argv[-2:] == ['--plan-sha256',h['plan']['sha256']] and argv[-4:-2]==['--plan',str(planpath)],'Launch does not bind frozen plan')
    env=dict(os.environ,PRB_CODEX_IDENTITY_RETRIES='0',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1')
    env.pop('PRB_ISAAC_LOCK_HELD',None)
    with (root/'launch.stdout.log').open('xb') as out,(root/'launch.stderr.log').open('xb') as err:
        p=subprocess.Popen(argv,cwd=plan['producer_root'],env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=err,start_new_session=True)
    common.write(root/'launch_receipt.json',{'status':'ONE_FROZEN_SOURCE_TRIAL_LAUNCHED','pid':p.pid,'at_utc':datetime.now(timezone.utc).isoformat(),
        'plan':h['plan'],'command':argv,'shared_native_lock':h['shared_native_lock'],'maximum_actual_attempts':1,'automatic_retries':0,
        'launcher':common.artifact(__file__)})
    print(json.dumps({'source':plan['source'],'pid':p.pid,'plan_sha256':h['plan']['sha256']}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--handoff',type=Path,required=True);a=p.parse_args();launch(a.handoff.resolve())
