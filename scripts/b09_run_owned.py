"""Run one B09 subprocess under the shared GPU lock with durable ownership.

Lock waiting has no timeout. The startup watchdog applies only after acquisition.
This helper never launches inference or changes acceptance results implicitly.
"""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import tempfile
import concurrent.futures

from astra_process import terminate_group
from components_runtime import resolve_runtime

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'outputs/claims/B09_full_20261019'

def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def atomic(path, value):
    with tempfile.NamedTemporaryFile(mode='w',dir=path.parent,prefix=path.name+'.',suffix='.tmp',delete=False) as f:
        f.write(json.dumps(value,indent=2)+'\n');f.flush();os.fsync(f.fileno());tmp=f.name
    os.replace(tmp,path)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--job', type=Path, required=True)
    p.add_argument('--name', required=True)
    p.add_argument('--progress-root',type=Path,default=BASE)
    p.add_argument('--timeout', type=float, default=1800)
    p.add_argument('arguments', nargs=argparse.REMAINDER)
    a = p.parse_args()
    job = a.job.resolve()
    runtime = resolve_runtime(ROOT)
    base=a.progress_root.resolve()
    record = base / (a.name + '.process.json')
    if record.exists():
        raise FileExistsError('Preserve prior attempt: ' + str(record))
    state = dict(owner='B09', supervisor_pid=os.getpid(), phase='WAITING_GPU_LOCK',
                 runtime=runtime.record(), job=str(job), command=runtime.command(a.arguments),
                 seed='unseeded', started_utc=utc(), owned_pids=[])
    def save():
        state['heartbeat_utc'] = utc()
        atomic(record, state)
        if state['phase']=='WAITING_GPU_LOCK':return
        progress = json.loads((base / 'progress.json').read_text())
        progress.update(heartbeat_utc=utc(), phase=state['phase'], owned_pids=state['owned_pids'])
        atomic(base / 'progress.json', progress)
    lock = runtime.lock_path.open('a')
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        waiting=pool.submit(fcntl.flock,lock,fcntl.LOCK_EX)
        while not waiting.done():save();time.sleep(5)
        waiting.result()
    with (base / (a.name + '.log')).open('x') as log:
        child = subprocess.Popen(state['command'], cwd=job, env=runtime.environment(job),
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        state.update(phase='RUNNING', owned_pids=[child.pid], acquired_utc=utc())
        start = time.monotonic()
        try:
            while child.poll() is None:
                save()
                elapsed = time.monotonic() - start
                requests = list(job.glob('spool/*/requests/*.json'))
                # Simulation started if measured outputs exist. Controls have no requests.
                output = list(job.glob('outputs/**/verification.json'))
                if elapsed > a.timeout or (elapsed > 300 and not requests and not output):
                    state['failure'] = 'startup_watchdog_no_requests_or_results' if elapsed < a.timeout else 'execution_timeout'
                    state['cleanup'] = terminate_group(child)
                    break
                time.sleep(5)
            state.update(returncode=child.wait(), phase='PROCESS_FINISHED', ended_utc=utc())
        finally:
            if child.poll() is None:
                state['cleanup'] = terminate_group(child)
            state['owned_pids'] = []
            save()
    return state['returncode']

if __name__ == '__main__':
    sys.exit(main())
