"""One fresh, frozen B09 contact episode using the existing Astra Medium broker."""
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
from b09_run_owned import atomic, utc, ROOT, BASE
from components_runtime import resolve_runtime
from prepare_autonomous_astra import prepare_autonomous

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--clip', type=int, choices=[601, 602, 611, 612, 613, 614, 617, 618], required=True)
    p.add_argument('--persona', choices=['A', 'B'], required=True)
    p.add_argument('--stress',choices=['none','short_motion_once'],default='none')
    p.add_argument('--repair-control',type=Path,help='Measured positive control for the repaired skill interface')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--progress-root',type=Path,default=BASE)
    p.add_argument('--profile-handoff',type=Path,help='Public persona_bridge handoff frozen into the job before the first request')
    p.add_argument('--controls',type=Path,default=BASE/'contact_controls.json')
    a = p.parse_args()
    controls = json.loads(a.controls.read_text())
    assert controls['status'] == 'PASS_CONTROLS'
    for c in controls['controls']:
        assert sha(Path(c['checker_path'])) == c['checker_sha256']
    repair_control=None
    if a.repair_control:
        control=a.repair_control.resolve();v=json.loads((control/'outputs/contact_transfer/positive/verification.json').read_text())
        assert v['verified_transfer_pass'] is True and v['control_scope']=='B09_PHYSICAL_RECOVERY_CONTROL_NO_MODEL'
        # The pilot's profile hook added one import above run(); every controller line must still match the validated control.
        prefix=lambda path:path.read_text().split('\ndef run(namespace):')[0].replace('from pathlib import Path\n','',1)
        assert prefix(control/'scripts/v2d_autonomous_contact.py')==prefix(ROOT/'scripts/v2d_autonomous_contact.py')
        repair_control=dict(path=str(control),verification_sha256=sha(control/'outputs/contact_transfer/positive/verification.json'),
            controller_prefix_sha256=hashlib.sha256(prefix(control/'scripts/v2d_autonomous_contact.py').encode()).hexdigest())
    folder = a.out.resolve()
    job = folder/'job'
    prepared = prepare_autonomous(a.clip, job, link_resources=True, profile_handoff=a.profile_handoff)
    for name in ['astra_broker.py', 'astra_provider.py','astra_process.py','astra_prompt.py','astra_capabilities.py']:
        shutil.copy2(ROOT/'scripts'/name, job/'scripts'/name)
    runtime = resolve_runtime(ROOT)
    scripts = {str(f.relative_to(job)): sha(f) for f in (job/'scripts').glob('*.py')}
    scripts.update({str(f.relative_to(job)): sha(f) for f in (job/'score_helpers').glob('*.py')})
    scene = ROOT/prepared['scene']
    assets = {str(f.relative_to(ROOT)): sha(f) for f in scene.glob('*') if f.is_file()}
    driver = runtime.command(['scripts/'+prepared['driver'], '--number', str(a.clip), '--tag', 'episode',
        '--scene', prepared['scene'], '--persona', a.persona, '--planner-spool', 'spool', '--stress', a.stress])
    broker = [str(runtime.python), 'scripts/astra_broker.py', '--host', 'local', '--remote-spool', 'spool',
        '--work', 'inference', '--reasoning-effort', 'medium', '--workers', '1',
        '--task-filter', f'v2d_clip{a.clip}_autonomous', '--prompt-policy', 'v1',
        '--max-requests', '20', '--drain-file', 'broker.drain']
    protocol = dict(clip=a.clip, persona=a.persona, stress=a.stress, model='gpt-6-astra', reasoning_effort='medium',
        seed='unseeded', driver_command=driver, broker_command=broker, source_files=scripts,
        asset_hashes=assets, prepared=prepared, runtime=runtime.record(), controls=controls,repair_control=repair_control,
        source_persona='NOT_VALIDATED', authored_persona='Explicit A/B preference; not source identity',
        source_reference_motion_used=False, max_decisions=20, max_actions=80, max_sim_seconds=240,
        commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        diff_sha256=hashlib.sha256(subprocess.check_output(['git','diff','--binary'],cwd=ROOT)).hexdigest())
    atomic(folder/'protocol.json', protocol)
    state = dict(phase='WAITING_GPU_LOCK', owned_pids=[], runner_pid=os.getpid(), clip=a.clip, persona=a.persona)
    def save():
        state['heartbeat_utc'] = utc()
        atomic(folder/'process.json', state)
        if state['phase']=='WAITING_GPU_LOCK':return
        progress = json.loads((a.progress_root/'progress.json').read_text())
        progress.update(heartbeat_utc=utc(), phase=state['phase'], current_id=a.clip, owned_pids=state['owned_pids'])
        if 'ids' in progress:
            row = next(r for r in progress['ids'] if r['id']==a.clip)
            row['state']='running'
            if str(folder) not in row['attempts']: row['attempts'].append(str(folder))
            progress['counts']={k:sum(r['state']==k for r in progress['ids']) for k in ['queued','running','complete','failed','blocked']}
        else:
            if str(folder) not in progress.setdefault('attempts',[]):progress['attempts'].append(str(folder))
        atomic(a.progress_root/'progress.json',progress)
    lock = runtime.lock_path.open('a')
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        waiting=pool.submit(fcntl.flock,lock,fcntl.LOCK_EX)
        while not waiting.done():save();time.sleep(5)
        waiting.result()
    b = d = None
    def cancel(signum, frame):
        raise InterruptedError(f'Owned runner signal {signum}')
    signal.signal(signal.SIGTERM,cancel)
    signal.signal(signal.SIGINT,cancel)
    start=time.monotonic()
    with (folder/'broker.log').open('x') as bl, (folder/'physics.log').open('x') as dl:
        try:
            env=runtime.environment(job)
            b=subprocess.Popen(broker,cwd=job,env=env,stdout=bl,stderr=subprocess.STDOUT,start_new_session=True)
            d=subprocess.Popen(driver,cwd=job,env=env,stdout=dl,stderr=subprocess.STDOUT,start_new_session=True)
            state.update(phase='ASTRA_CONTACT_RUNNING',owned_pids=[b.pid,d.pid],acquired_utc=utc())
            while d.poll() is None:
                save()
                elapsed=time.monotonic()-start
                started=bool(list(job.glob('spool/*/requests/*.json')) or list(job.glob('inference/*/invocation.json')))
                if elapsed>300 and not started:
                    atomic(folder/'startup_failure.json',dict(kind='PRE_REQUEST_STARTUP_TIMEOUT',elapsed_s=elapsed,
                        requests=0,invocations=0,actions=0,driver_pid=d.pid,broker_pid=b.pid,
                        note='Cleanup is recorded separately in process.json; verify exact groups ended before retry.'))
                    raise TimeoutError('Pre-request startup watchdog; no inference executed')
                if elapsed>2400: raise TimeoutError('Bounded episode execution timeout')
                time.sleep(5)
        finally:
            if d is not None and d.poll() is None:state['driver_cleanup']=terminate_group(d)
            (job/'broker.drain').touch()
            if b is not None:
                try:b.wait(timeout=60)
                except subprocess.TimeoutExpired:state['broker_cleanup']=terminate_group(b)
            state.update(phase='EPISODE_ENDED',owned_pids=[],driver_exit=d.returncode if d else None,
                         broker_exit=b.returncode if b else None,ended_utc=utc())
            save()
    fcntl.flock(lock,fcntl.LOCK_UN)
    state['frozen_sources_intact']=all(sha(job/k)==v for k,v in scripts.items()) and all(sha(ROOT/k)==v for k,v in assets.items())
    atomic(folder/'execution.json',state)
    recording=job/'outputs/contact_transfer/episode'
    for script in ['score_contact_astra.py','score_autonomous_astra.py']:
        with (folder/(script+'.log')).open('x') as log:
            subprocess.run(runtime.command([job/'scripts'/script,'--recording',recording]),cwd=job,
                env=runtime.environment(job),stdout=log,stderr=subprocess.STDOUT,check=True)
    # Review-compatible packaging points to the exact executed files, never old traces.
    for name, target in [('source',job),('physics',recording),('spool',job/'spool'),('inference',job/'inference')]:
        (folder/name).symlink_to(os.path.relpath(target,folder),target_is_directory=True)
    calls=len(list((job/'inference').glob('*/invocation.json')))
    atomic(folder/'manifest.json',dict(clip=a.clip,model_calls=calls,source=prepared,source_persona='NOT_VALIDATED'))
    return 0

if __name__=='__main__':
    sys.exit(main())
