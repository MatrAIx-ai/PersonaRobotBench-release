"""Launch one finite RTX/PhysX batch on CS01; GPU0 remains reserved."""
import argparse
import json
import os
import subprocess
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,choices=range(1,8),default=1)
p.add_argument('--replay',action='store_true');p.add_argument('--materials',action='store_true')
p.add_argument('--material-check',action='store_true')
p.add_argument('--ui-check',action='store_true')
p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);a=p.parse_args()
if sum([a.replay,a.materials,a.material_check,a.ui_check])>1:p.error('Choose one batch mode')
assert 0<=a.shard<a.shards
root=Path(__file__).resolve().parents[1]
out=root/'outputs/task_models62';out.mkdir(parents=True,exist_ok=True)
env={**os.environ,'ISAAC_GPU_INDEX':str(a.gpu),'OPENBLAS_NUM_THREADS':'1','ACCEPT_EULA':'Y','PYTHONPATH':'',
     'LD_LIBRARY_PATH':'/home/myid/zl00705/envs/sonic-isaac/lib'}
env['PATH']=str(root/'outputs/recheck700_20261015/bin')+os.pathsep+env.get('PATH','')
if a.replay:
    model_index=json.loads((root/'motion_player/task_models/index.json').read_text())
    numbers=[str(row['number']) for row in model_index['samples']]
    command=['scripts/recheck700_native_worker.py','--input-root',str(root/'outputs/recheck700_20261015/input'),
             '--output',str(out/'source_replay'),'--gpu',str(a.gpu),'--numbers',*numbers,
             '--task-model-root',str(root/'motion_player/task_models'),'--shard',str(a.shard),'--shards',str(a.shards)]
elif a.materials:
    command=['scripts/add_task_particle_materials.py']
elif a.material_check:
    command=['scripts/validate_task_models_isaac.py','--material-variant','--groups','pour_water','spread_almond_butter','spread_jelly']
elif a.ui_check:
    command=['scripts/verify_task_model_review_ui.py']
else:
    command=['scripts/validate_task_models_isaac.py']
name=('replay_'+str(a.shard) if a.shards>1 else 'replay') if a.replay else 'materials' if a.materials else 'material_check' if a.material_check else 'ui_check' if a.ui_check else 'isaac'
with (out/(name+'.log')).open('w') as stream:
    process=subprocess.Popen(['timeout','3600','/home/myid/zl00705/envs/sonic-isaac/bin/python',
                              *command],cwd=root,env=env,stdin=subprocess.DEVNULL,
                             stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
result=dict(pid=process.pid,gpu=a.gpu,max_seconds=3600,log=f'outputs/task_models62/{name}.log')
(out/(name+'_job.json')).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
