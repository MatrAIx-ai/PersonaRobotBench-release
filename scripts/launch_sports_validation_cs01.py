import json
import os
import argparse
from pathlib import Path
import subprocess
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--no-action',action='store_true');a=p.parse_args()
out=ROOT/'outputs/sports_object_validation_20261016'
if a.no_action:out=out/'no_action'
out.mkdir(parents=True,exist_ok=True)
env=dict(os.environ,ISAAC_GPU_INDEX='1',OPENBLAS_NUM_THREADS='1',ACCEPT_EULA='Y',PYTHONPATH='',
         LD_LIBRARY_PATH='/home/myid/zl00705/envs/sonic-isaac/lib')
with (out/'isaac.log').open('w') as log:
    job=subprocess.Popen(['timeout','1800','/home/myid/zl00705/envs/sonic-isaac/bin/python',
                          'scripts/validate_sports_objects_isaac.py','--output',str(out),
                          *(['--no-action','--numbers','605','607','609','631'] if a.no_action else [])],cwd=ROOT,env=env,
                          stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
print(json.dumps(dict(pid=job.pid,log=str(out/'isaac.log'))))
