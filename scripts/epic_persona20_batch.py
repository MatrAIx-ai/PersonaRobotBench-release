"""Verify frozen source histories and CPU inputs, then launch the remaining19 once."""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess

from epic_persona20_prepare import ROOT,BASE,SELECTED,DRAWERS,sha,write

PRODUCER=Path('/home/haichao/code/PersonaRobotBench-epic-persona20-20261114')
STAGING=Path('/home/haichao/code/persona_pilot_staging/validation_runs/v2d_persona20_20261114')
INPUTS=BASE/'frozen_inputs02'
PYTHON='/home/haichao/code/PersonaRobotBench/.venv-isaac6-v2d/bin/python'
LOCK='/home/haichao/code/PersonaRobotBench/outputs/scale100/isaac_queue.lock'


def verify():
    captured={}
    def read(path):
        path=Path(path);captured[str(path)]=sha(path);return json.loads(path.read_bytes())
    ready=read(INPUTS/'readiness.json');rows={r['clip_id']:r for r in ready['rows']}
    if ready['selected']!=list(SELECTED):raise ValueError('Selection changed')
    for path,digest in ready['input_sha256'].items():
        if sha(path)!=digest:raise ValueError('Source input changed: '+path)
        captured[path]=digest
    old=read(BASE/'frozen_inputs01/readiness.json')
    oldrows={r['clip_id']:r for r in old['rows']}
    cases=read(INPUTS/'remaining19_cases.json')
    if [c['clip_id'] for c in cases['cases']]!=[n for n in SELECTED if n!=505]:raise ValueError('Foreign/duplicate batch case')
    prepared_batch=read(STAGING/'epic_remaining19_prepare01/batch.json')
    if [r['clip_id'] for r in prepared_batch['runs']]!=[c['clip_id'] for c in cases['cases']]:raise ValueError('Preparation inventory differs')
    proofs=[];count=0
    for row in prepared_batch['runs']:
        n=row['clip_id'];trial=Path(row['run_dir']);job=trial/'job'
        prepared=read(job/'prepared.json');protocol=read(trial/'protocol.json');metrics=read(trial/'metrics.json')
        if metrics['status']!='PREPARED' or metrics['valid_executions']!=0 or metrics['task_success'] is not None:raise ValueError('Preparation has outcome')
        if protocol['runtime']['lock_path']!=LOCK:raise ValueError('Shared lock changed')
        if sha(job/'profile_policy_input.json')!=rows[n]['public_input_sha256'] or rows[n]['public_input_sha256']!=oldrows[n]['public_input_sha256']:
            raise ValueError('Updated preparation changes public input')
        for name,digest in prepared['source_files'].items():
            path=job/name
            if sha(path)!=digest:raise ValueError('Prepared source changed: '+str(path))
            captured[str(path)]=digest;count+=1
        for name,key in [('public_input.json','public_input_sha256'),('private_criterion.json','criterion_sha256')]:
            path=INPUTS/f'clip{n}'/name
            if sha(path)!=rows[n][key]:raise ValueError('Frozen source-bound input changed')
            captured[str(path)]=rows[n][key]
        proofs.append(dict(clip_id=n,prepared_job=str(job),prepared_files=len(prepared['source_files']),
            source=prepared['source_sample'],public_sha256=rows[n]['public_input_sha256'],criterion_sha256=rows[n]['criterion_sha256']))
    numeric=read(BASE/'tap_numeric_controls03.json');native=read(BASE/'tap_native_budget01.json');drawer=read(BASE/'drawer_control_budget01.json')
    if not numeric['all_ranges_discriminate'] or not all(r['complete_preflight_accepts'] for r in native['rows']) or not drawer['one_reversal_recovery_fits']:
        raise ValueError('Nonvacuity preparation is incomplete')
    for path,h in native['source_hashes'].items():
        if sha(path)!=h:raise ValueError('Native preflight bytes changed')
    smoke=read(BASE/'actual505_score02/score.json')
    if smoke['clip_id']!=505 or smoke['task_success'] is not True or smoke['physical_quality'] is not True or smoke['valid_executions']!=1:
        raise ValueError('First own505 smoke failed execution/physical/task gate')
    for path,h in smoke['input_sha256'].items():
        if sha(path)!=h:raise ValueError('First smoke evidence changed')
    if subprocess.check_output(['git','status','--porcelain'],cwd=PRODUCER):raise ValueError('Producer dirty')
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=PRODUCER,text=True).strip()
    if not commit.startswith('40d360c8b'):raise ValueError('Producer changed')
    out=STAGING/'epic_remaining19_actual01'
    if out.exists():raise FileExistsError('Actual output already exists')
    command=[PYTHON,'scripts/persona_run/batch.py','--cases',str(INPUTS/'remaining19_cases.json'),'--output-root',str(out),
        '--no-render','--timeout','900','--archive-root',str(ROOT/'results/v2d_persona20/epic'),
        '--archive-max-file-mib','512','--archive-max-decoded-mib','512','--stop-on-error']
    for name in ('epic_persona20_batch.py','epic_persona20_prepare.py','epic_persona20_score.py','epic_persona20_controls.py'):
        captured[str(ROOT/'scripts'/name)]=sha(ROOT/'scripts'/name)
    return dict(schema='epic_persona20.remaining19_frozen_launch.v1',status='CPU_PREPARED',producer=str(PRODUCER),producer_commit=commit,
        command=command,output_root=str(out),rows=proofs,prepared_file_count=count,input_sha256=captured,
        revised_rules_frozen_before_remaining_inference=True,public_inputs_byte_identical_to_prepared=True,
        request_ceiling=11*12+8*4,active_cap_s_per_episode=900,shared_lock=LOCK,no_retries=True,
        persona_success_not_required_for_next_episode=True,scope='Fresh20 development source-history trials; no outcome inheritance.')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--launch',action='store_true');args=parser.parse_args()
    plan=verify();receipt=BASE/'remaining19_prepare_receipt01.json'
    if receipt.exists():
        if json.loads(receipt.read_text())!=plan:raise ValueError('Frozen plan changed')
    else:write(receipt,plan)
    if not args.launch:print(json.dumps(dict(status=plan['status'],files=plan['prepared_file_count'])));return
    launchpath=BASE/'remaining19_launch_receipt01.json'
    if launchpath.exists():raise FileExistsError(launchpath)
    env=os.environ.copy();env.update(PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
        PYTHONPATH='/home/haichao/code/PersonaRobotBench/outputs/astra_pipeline_smoke_acb9a01_20261017/python_deps')
    log=STAGING/'epic_remaining19_actual01.log'
    with log.open('xb') as stream:
        process=subprocess.Popen(plan['command'],cwd=PRODUCER,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    value=dict(schema='epic_persona20.remaining19_launch_receipt.v1',pid=process.pid,process_group=process.pid,
        launched_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),plan_path=str(receipt),plan_sha256=sha(receipt),
        output_root=plan['output_root'],log=str(log),selected=[r['clip_id'] for r in plan['rows']],one_actual_each=True)
    write(launchpath,value);print(json.dumps(value))


if __name__=='__main__':main()
