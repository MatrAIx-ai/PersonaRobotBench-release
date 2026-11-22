"""CS01 read-only recook/full-trace self-geometry jobs for the50 B07 IDs.

The cooking helper takes the shared GPU lock; FCL runs on CPU. Every input is
episode-hash bound. No simulation steps, model calls, score edits or retries.
Private cooked vertices stay in each job directory. Geometry is not a complete
Physical Quality certificate or recovery of the historical live cooking cache.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import threading


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def validate_rows(rows):
    if sorted(r['id'] for r in rows)!=list(range(454,501))+[605,606,607]:
        raise ValueError('Exactly the50 assigned B07 IDs required')
    for r in rows:
        p=Path(r['directory']);e=json.loads((p/'episode.json').read_text())
        if e['id']!=r['id'] or sha(p/'episode.json')!=r['episode_sha256']:
            raise ValueError('Episode identity changed')
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('inventory','output','runtime-scripts','cpu-python','isaac-python','lock-root'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--gpus',nargs='+',type=int,default=[0,6,7]);a=p.parse_args()
    if os.name!='posix' or not a.gpus or len(set(a.gpus))!=len(a.gpus) or not set(a.gpus)<={0,6,7}:
        p.error('Linux and the assigned B07 GPUs0/6/7 only')
    rows=validate_rows(json.loads(a.inventory.read_text())['rows']);a.output.mkdir(parents=True,exist_ok=False)
    tools={n:a.runtime_scripts/n for n in ('export_v2d_cooked_collision.py','audit_v2d_robot_self_geometry.py')}
    for t in [a.cpu_python,a.isaac_python,*tools.values()]:
        if not t.is_file():raise ValueError('Missing executable/runtime input: '+str(t))
    tool_hashes={n:sha(path) for n,path in tools.items()};lock=threading.Lock()
    state={'schema':'b07_all50_self_geometry_queue.v1','owner_pid':os.getpid(),'status':'RUNNING',
           'inventory_sha256':sha(a.inventory),'coordinator_sha256':sha(__file__),'tool_sha256':tool_hashes,
           'new_physics_steps':0,'new_model_calls':0,'original_motion_modified':False,'records':{}}
    def update(number,**changes):
        with lock:
            state['records'].setdefault(str(number),{'id':number}).update(changes)
            tmp=a.output/'state.tmp';tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(a.output/'state.json')
    def execute(number,phase,command,folder,env):
        with (folder/(phase+'.private.log')).open('xb') as log:
            proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True,env=env)
            update(number,status=phase.upper()+'_RUNNING',pid=proc.pid,command=command)
            code=proc.wait()
        update(number,last_exit_code=code,pid=None)
        if code:raise RuntimeError(phase+' process failed;see retained log')
    cpu_env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    def full_self(row,folder,cooked):
        number=row['id'];target=folder/'self_geometry.json'
        cmd=[str(a.cpu_python),str(tools['audit_v2d_robot_self_geometry.py']),'--input',row['directory'],
             '--output',str(target),'--query-mode','filtered','--cooked-directory',str(cooked)]
        try:
            execute(number,'self_geometry',cmd,folder,cpu_env);r=json.loads(target.read_text())
            if r['scope']!='ALL_RECORDED_FRAMES' or r['frame_count']!=r['trace_frame_count']:
                raise ValueError('Incomplete full-trace geometry output')
            update(number,status='COMPLETE',frame_count=r['frame_count'],above_tolerance_pairs=len(r['pairs_above_tolerance']),
                   unsupported_colliders=r['unsupported_colliders'],scalar_report_sha256=sha(target),
                   no_observed_self_overlap_above_tolerance=not r['pairs_above_tolerance'] and not r['unsupported_colliders'] and not r['unmodeled_collision_groups'])
        except Exception as error:update(number,status='SELF_AUDIT_ERROR',error=str(error))
    def cook_partition(partition,gpu,cpu_pool):
        for row in partition:
            number=row['id'];folder=a.output/('clip_'+str(number));folder.mkdir(exist_ok=False);cooked=folder/'cooked'
            try:
                if any(sha(path)!=tool_hashes[n] for n,path in tools.items()):raise ValueError('Frozen helper changed')
                env=dict(cpu_env,ACCEPT_EULA='Y',ISAAC_GPU_INDEX=str(gpu),LD_LIBRARY_PATH=str(a.isaac_python.parent.parent/'lib'),
                         XDG_CACHE_HOME='/dev/shm/robobench_source_locked20_20261016/cache',TMPDIR='/dev/shm/robobench_source_remaining18_20261017/tmp')
                cmd=[str(a.isaac_python),str(tools['export_v2d_cooked_collision.py']),'--input',row['directory'],'--output',str(cooked),
                     '--shared-lock',str(a.lock_root/('isaac_queue_gpu'+str(gpu)+'.lock')),'--gpu',str(gpu)]
                execute(number,'cooking',cmd,folder,env);r=json.loads((cooked/'report.json').read_text())
                if r['status']!='COOKED_RECIPE_AUDIT_COMPLETE' or not r['all_robot_meshes_cooked']:
                    raise ValueError('Cooking incomplete;no convex-reference fallback')
                update(number,status='CPU_SELF_AUDIT_QUEUED',cooked_scalar_report_sha256=sha(cooked/'report.json'))
                cpu_pool.submit(full_self,row,folder,cooked)
            except Exception as error:update(number,status='COOK_ERROR',error=str(error))
    for row in rows:update(row['id'],status='QUEUED')
    with ThreadPoolExecutor(max_workers=2) as cpu_pool:
        with ThreadPoolExecutor(max_workers=len(a.gpus)) as gpu_pool:
            futures=[gpu_pool.submit(cook_partition,rows[i::len(a.gpus)],gpu,cpu_pool) for i,gpu in enumerate(a.gpus)]
            for f in as_completed(futures):f.result()
    state['status']='TERMINAL';state['complete_ids']=sum(r['status']=='COMPLETE' for r in state['records'].values())
    state['geometry_only_clear_ids']=[int(n) for n,r in state['records'].items() if r.get('no_observed_self_overlap_above_tolerance')]
    update(rows[0]['id'])
    print(json.dumps({'status':state['status'],'complete_ids':state['complete_ids']}))


if __name__=='__main__':main()
