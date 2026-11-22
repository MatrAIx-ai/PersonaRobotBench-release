import subprocess
import json
from pathlib import Path

home=Path('/home/myid/zl00705/envs')
names=['torch','smplx','manotorch','pytorch3d','pyarrow','mujoco','pinocchio','viser','robotic_grounding','chumpy','cvxpy','qpsolvers']
code='import importlib.util,json,sys; names='+repr(names)+'; print(json.dumps({"python":sys.version,"packages":{n:importlib.util.find_spec(n) is not None for n in names}}))'
report=[]
for env in ['sonic-isaac','physrl','robobench-usd-audit']:
    p=subprocess.run([str(home/env/'bin/python'),'-c',code],capture_output=True,text=True,timeout=20)
    report.append({'environment':env,'returncode':p.returncode,'result':p.stdout.strip(),'error':p.stderr[-500:]})
out=Path('/home/myid/zl00705/RoboBench_interaction_20261010/outputs/repair50_20261019/dependency_probe.json')
out.write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
