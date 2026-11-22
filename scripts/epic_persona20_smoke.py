"""One bounded source-conditioned505 smoke after immutable CPU preparation."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
FROZEN = Path('/home/haichao/code/PersonaRobotBench-epic-persona20-20261114')
BASE = Path('/home/haichao/code/persona_pilot_staging/validation_runs/v2d_persona20_20261114')
REPORT = ROOT/'reports/v2d_persona20_20261114/epic'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path, value):
    with Path(path).open('x') as stream: json.dump(value, stream, indent=2); stream.write('\n')


def main():
    trial = next(p for p in (BASE/'epic505_prepare01').glob('001_*') if p.is_dir())
    job = trial/'job'; prepared = json.loads((job/'prepared.json').read_text())
    for name, digest in prepared['source_files'].items():
        if sha(job/name) != digest: raise ValueError('Prepared input changed: '+name)
    if subprocess.check_output(['git','status','--porcelain'],cwd=FROZEN): raise ValueError('Frozen producer is dirty')
    public = ROOT/'reports/v2d_persona_small_pilot_20261114/epic/public_handoff01/public_input.json'
    if sha(public) != '0ffe201039cb2902bf93258b65fd2b4fb983035d35c3552271a55bfb74fde26a' or sha(job/'profile_policy_input.json') != sha(public):
        raise ValueError('Source-conditioned public input changed')
    protocol = json.loads((trial/'protocol.json').read_text())
    if prepared['simulation_command'][-2:] != ['--max-decisions','12']: raise ValueError('Native call budget changed')
    lock='/home/haichao/code/PersonaRobotBench/outputs/scale100/isaac_queue.lock'
    if protocol['runtime']['lock_path'] != lock: raise ValueError('Shared lock changed')
    out=BASE/'epic505_actual01'
    if out.exists(): raise FileExistsError('Actual output already exists')
    case=REPORT/'smoke_cases.json'
    command=['/home/haichao/code/PersonaRobotBench/.venv-isaac6-v2d/bin/python','scripts/persona_run/batch.py',
        '--cases',str(case),'--output-root',str(out),'--no-render','--timeout','900',
        '--archive-root',str(ROOT/'results/v2d_persona20/epic'),'--archive-max-file-mib','512',
        '--archive-max-decoded-mib','512','--stop-on-error']
    plan=dict(schema='epic_persona20.smoke_launch.v1',status='PREPARED_NOT_LAUNCHED',
        producer_root=str(FROZEN),producer_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=FROZEN,text=True).strip(),
        command=command,cwd=str(FROZEN),prepared_job=str(job),prepared_file_count=len(prepared['source_files']),
        prepared_sha256=sha(job/'prepared.json'),protocol_sha256=sha(trial/'protocol.json'),
        public_handoff_sha256=sha(public),case_file_sha256=sha(case),launcher_sha256=sha(__file__),
        criterion=dict(path=str(ROOT/'reports/v2d_persona_small_pilot_20261114/epic/criterion_v1.json'),
            sha256=sha(ROOT/'reports/v2d_persona_small_pilot_20261114/epic/criterion_v1.json')),
        source_clip_id=505,one_actual_episode=True,max_requests=12,max_actions=30,sim_budget_s=100,
        active_timeout_s=900,shared_lock=lock,no_retries=True,task_persona_physical_separate=True)
    plan_path=REPORT/'smoke_prepare_receipt01.json';write(plan_path,plan)
    environment=os.environ.copy();environment.update(PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
        PYTHONPATH='/home/haichao/code/PersonaRobotBench/outputs/astra_pipeline_smoke_acb9a01_20261017/python_deps')
    log=BASE/'epic505_actual01.log'
    with log.open('xb') as stream:
        process=subprocess.Popen(command,cwd=FROZEN,env=environment,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    receipt=dict(schema='epic_persona20.smoke_launch_receipt.v1',pid=process.pid,process_group=process.pid,
        launched_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),plan_path=str(plan_path),plan_sha256=sha(plan_path),
        output_root=str(out),log=str(log),new_episode=True,prior_episodes_preserved=True)
    write(REPORT/'smoke_launch_receipt01.json',receipt);print(json.dumps(receipt))


if __name__=='__main__': main()
