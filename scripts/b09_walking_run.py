"""Fresh Astra Medium walking episode, bound to one B09 manifest identity."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import concurrent.futures

from astra_process import terminate_group
from b09_run_owned import ROOT, BASE, atomic, utc
from components_runtime import resolve_runtime

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--clip',type=int,choices=range(1,49),required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    controls=json.loads((BASE/'walking_controls.json').read_text())
    assert controls['status']=='PASS_CONTROLS'
    assert controls['driver_sha256']==sha(ROOT/'scripts/b09_h1_control.py')
    assert controls['checker_sha256']==sha(ROOT/'scripts/b09_walking_score.py')
    for c in controls['controls']:assert sha(Path(c['path'])/'trace.json')==c['trace_sha256']
    folder=a.out.resolve();job=folder/'job';job.mkdir(parents=True,exist_ok=False)
    (job/'scripts').mkdir()
    files=['b09_h1_control.py','b09_h1_render.py','b09_walking_score.py','interaction_geometry.py',
        'v2d_autonomous_policy.py','v2d_contact_astra_policy.py','astra_broker.py', 'astra_provider.py','astra_process.py','astra_prompt.py','astra_capabilities.py']
    for name in files:shutil.copy2(ROOT/'scripts'/name,job/'scripts'/name)
    for name in ['motion_player','persona_robot_bench']:(job/name).symlink_to(os.path.relpath(ROOT/name,job),target_is_directory=True)
    runtime=resolve_runtime(ROOT);env=runtime.environment(job);assets=BASE/'h1_assets'
    hashes={str(p.relative_to(job)):sha(p) for p in (job/'scripts').glob('*.py')}
    asset_hashes={str(p.relative_to(assets)):sha(p) for p in assets.rglob('*') if p.is_file()}
    row=next(r for r in json.loads((ROOT/'motion_player/index.json').read_text())['samples'] if r['number']==a.clip)
    driver=runtime.command(['scripts/b09_h1_control.py','--out','evidence','--mode','astra','--clip',str(a.clip),'--planner-spool','spool','--assets',str(assets)])
    broker=[str(runtime.python),'scripts/astra_broker.py','--host','local','--remote-spool','spool','--work','inference',
        '--reasoning-effort','medium','--workers','1','--task-filter',f'b09_clip{a.clip}_walking','--prompt-policy','v1','--max-requests','3','--drain-file','broker.drain']
    protocol=dict(clip=a.clip,source_identity=row,scope='Authored H1 level-ground walking. Gait3D source replay/fidelity unresolved.',
        model='gpt-6-astra',reasoning_effort='medium',seed='unseeded',controls=controls,source_files=hashes,
        assets=str(assets),asset_hashes=asset_hashes,runtime=runtime.record(),driver_command=driver,broker_command=broker,
        checker_sha256=sha(ROOT/'scripts/b09_walking_score.py'),source_persona='NOT_VALIDATED',designed_persona='N/A',
        max_decisions=3,max_actions=6,max_sim_seconds=20,query_reference_motion_used=False,
        commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        diff_sha256=hashlib.sha256(subprocess.check_output(['git','diff','--binary'],cwd=ROOT)).hexdigest())
    atomic(folder/'protocol.json',protocol)
    state=dict(phase='WAITING_GPU_LOCK',clip=a.clip,owned_pids=[],runner_pid=os.getpid())
    def save():
        state['heartbeat_utc']=utc();atomic(folder/'process.json',state)
        if state['phase']=='WAITING_GPU_LOCK':return
        progress=json.loads((BASE/'progress.json').read_text());row=next(r for r in progress['ids'] if r['id']==a.clip)
        row['state']='running'
        if str(folder) not in row['attempts']:row['attempts'].append(str(folder))
        progress.update(phase=state['phase'],current_id=a.clip,heartbeat_utc=utc(),owned_pids=state['owned_pids'])
        progress['counts']={k:sum(r['state']==k for r in progress['ids']) for k in ['queued','running','complete','failed','blocked']}
        atomic(BASE/'progress.json',progress)
    lock=runtime.lock_path.open('a')
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        waiting=pool.submit(fcntl.flock,lock,fcntl.LOCK_EX)
        while not waiting.done():save();time.sleep(5)
        waiting.result()
    b=d=None
    def cancel(signum,frame):raise InterruptedError(f'Owned runner signal {signum}')
    signal.signal(signal.SIGTERM,cancel);signal.signal(signal.SIGINT,cancel)
    start=time.monotonic()
    with (folder/'broker.log').open('x') as bl,(folder/'physics.log').open('x') as dl:
        try:
            b=subprocess.Popen(broker,cwd=job,env=env,stdout=bl,stderr=subprocess.STDOUT,start_new_session=True)
            d=subprocess.Popen(driver,cwd=job,env=env,stdout=dl,stderr=subprocess.STDOUT,start_new_session=True)
            state.update(phase='ASTRA_WALKING_RUNNING',owned_pids=[b.pid,d.pid],acquired_utc=utc())
            while d.poll() is None:
                save();elapsed=time.monotonic()-start
                started=bool(list(job.glob('spool/*/requests/*.json')) or list(job.glob('inference/*/invocation.json')))
                if elapsed>300 and not started:
                    atomic(folder/'startup_failure.json',dict(kind='PRE_REQUEST_STARTUP_TIMEOUT',elapsed_s=elapsed,
                        requests=0,invocations=0,actions=0,driver_pid=d.pid,broker_pid=b.pid,
                        note='Cleanup recorded separately; exact groups must end before startup retry.'))
                    raise TimeoutError('Pre-request startup; no inference executed')
                if elapsed>2100:raise TimeoutError('Bounded execution timeout')
                time.sleep(5)
        finally:
            if d is not None and d.poll() is None:state['driver_cleanup']=terminate_group(d)
            (job/'broker.drain').touch()
            if b is not None:
                try:b.wait(timeout=60)
                except subprocess.TimeoutExpired:state['broker_cleanup']=terminate_group(b)
            state.update(phase='MEASURED_EPISODE_ENDED',owned_pids=[],driver_exit=d.returncode if d else None,broker_exit=b.returncode if b else None)
            save()
    state['frozen_sources_intact']=all(sha(job/k)==v for k,v in hashes.items()) and all(sha(assets/k)==v for k,v in asset_hashes.items())
    atomic(folder/'execution.json',state)
    with (folder/'score.log').open('x') as log:
        subprocess.run(runtime.command(['scripts/b09_walking_score.py','--run','evidence']),cwd=job,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    # Render the exact same measured episode while retaining shared GPU ownership.
    if json.loads((job/'evidence/verification.json').read_text())['status']=='MEASURED_CONTROL_COMPLETED':
        command=runtime.command(['scripts/b09_h1_render.py','--run','evidence','--out',str(folder/'replay'),'--assets',str(assets)])
        with (folder/'render.log').open('x') as log:
            child=subprocess.Popen(command,cwd=job,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            state.update(phase='SAVED_STATE_RENDERING',owned_pids=[child.pid]);begin=time.monotonic()
            try:
                while child.poll() is None:
                    save()
                    if time.monotonic()-begin>300:raise TimeoutError('Render timeout; recover same measurements')
                    time.sleep(5)
                state['render_exit']=child.returncode
            finally:
                if child.poll() is None:state['render_cleanup']=terminate_group(child)
                state.update(phase='EPISODE_PACKAGED',owned_pids=[]);save();atomic(folder/'execution.json',state)
    return 0

if __name__=='__main__':sys.exit(main())
