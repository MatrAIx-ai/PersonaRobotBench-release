#!/usr/bin/env python3
"""Launch a prepared passive457 probe using the established runtime environment.

No API/model call; the shared simulator lock and original bounds still apply.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys


def launch(path):
    plan=json.loads(path.read_text());out=path.parent;producer=Path(plan['cwd'])
    assert plan['source']==457 and plan['status']=='FROZEN_PASSIVE_READY_NOT_QUALIFIED'
    assert not(out/'launch.json').exists() and not(out/'guard01').exists()
    sys.path.insert(0,str(producer/'scripts'))
    import arctic_frozen_control_launcher as frozen
    from components_runtime import resolve_runtime
    frozen.read_manifest(plan['manifest']['path'],plan['manifest']['sha256'])
    assert frozen.artifact(plan['candidate']['path'])==plan['candidate']
    os.environ.update(plan['environment_overrides'])
    runtime=resolve_runtime(producer);assert runtime.record()==plan['runtime']
    # This includes the same accepted-installation/EULA and dependency settings
    # as every existing qualified native launcher; never serialize credentials.
    env=runtime.environment(producer);env.update(plan['environment_overrides'])
    env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    env.pop('PRB_ISAAC_LOCK_HELD',None)
    with (out/'launcher.log').open('x') as log:
        process=subprocess.Popen(plan['command'],cwd=producer,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    receipt=dict(pid=process.pid,at=datetime.now(timezone.utc).isoformat(),command=plan['command'],new_model_calls=0,
      scope='Own457 passive settling only, not task/persona qualification',automatic_retries=0,
      launch_environment_source=frozen.artifact(producer/'scripts/components_runtime.py'),launcher=frozen.artifact(__file__),
      existing_native_runtime_environment_applied=True)
    with (out/'launch.json').open('x') as stream:json.dump(receipt,stream,indent=2);stream.write('\n')
    print(json.dumps(dict(status='PASSIVE_LAUNCHED_ONCE',pid=process.pid)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True)
    launch(parser.parse_args().plan.resolve())
