"""Read-only episode scoring and lossless same-episode particle retention.

This collector never creates model or simulator processes. Its optional watch
mode observes only the single separately authorized batch.
"""
import argparse
import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from epic_persona20_prepare import ROOT,BASE,DRAWERS,SELECTED,sha,write
from epic_persona20_score import FROZEN,aggregate

STAGING=Path('/home/haichao/code/persona_pilot_staging/validation_runs/v2d_persona20_20261114')
ACTUAL=STAGING/'epic_remaining19_actual01'


def retain_particles(entry,score):
    """Opaque byte copies; no NPZ interpretation or simulated reconstruction."""
    manifest_path=Path(entry['archive']['manifest_path']);manifest_hash=sha(manifest_path)
    manifest=json.loads(manifest_path.read_text());trial=Path(entry['run_dir']);number=entry['clip_id']
    if number in DRAWERS:return None
    if manifest['clip_id']!=number or Path(manifest['source_run_dir']).resolve()!=trial.resolve():raise ValueError('Foreign archive')
    records={str(Path(r['original_path']).resolve()):r for r in manifest['files']}
    sources={};original_hashes={str(manifest_path):manifest_hash,str(Path(score['result_path'])):sha(score['result_path'])}
    for filename in ('raw_flow_particles.npz','trace_particles.npz'):
        source=(trial/'job/evidence'/filename).resolve();row=records[str(source)]
        expected=row['source_sha256']
        if filename=='raw_flow_particles.npz' and score['input_sha256'].get(str(source))!=expected:
            raise ValueError('Raw particle bytes differ from scored input')
        # The renderer subset is original same-episode evidence but is not a
        # persona-scoring input. Bind it to its immutable archive independently.
        if sha(source)!=expected or sha(manifest_path.parent/row['archive_relative'])!=row['stored_sha256']:
            raise ValueError('Particle bytes differ from original archive')
        original_hashes[str(source)]=expected
        original_hashes[str(manifest_path.parent/row['archive_relative'])]=row['stored_sha256']
        sources[filename]=(source,expected)
    out=ROOT/'results/v2d_persona20/epic_particles'/ACTUAL.name/f'clip{number:04d}'/'attempt0001'
    if out.exists():
        receipt=json.loads((out/'manifest.json').read_text())
        if receipt['original_archive_sha256']!=manifest_hash:raise ValueError('Old retention binding changed')
        if len(receipt['files'])!=2 or {r['file'] for r in receipt['files']}!=set(sources):raise ValueError('Incomplete existing particle supplement')
        for row in receipt['files']:
            if sha(out/row['file'])!=row['sha256'] or sha(row['source_path'])!=row['sha256']:raise ValueError('Retained particle changed')
        for path,expected in original_hashes.items():
            if sha(path)!=expected:raise ValueError('Original retention input changed')
        return str(out/'manifest.json')
    out.mkdir(parents=True,exist_ok=False);rows=[]
    for filename,(source,expected) in sources.items():
        with source.open('rb') as reader,(out/filename).open('xb') as writer:shutil.copyfileobj(reader,writer)
        if sha(out/filename)!=expected or sha(source)!=expected:raise ValueError('Particle source changed during copy')
        rows.append(dict(file=filename,source_path=str(source),sha256=expected,bytes=source.stat().st_size))
    for path,expected in original_hashes.items():
        if sha(path)!=expected:raise ValueError('Original retention input changed')
    receipt=dict(schema='epic_persona20.lossless_particle_retention.v1',clip_id=number,source_run_dir=str(trial),
        original_archive=str(manifest_path),original_archive_sha256=manifest_hash,files=rows,
        score_path=score['result_path'],score_sha256=sha(score['result_path']),
        raw_flow_is_scored_input=True,renderer_trace_is_archive_bound_not_persona_scoring_input=True,
        original_input_sha256=original_hashes,
        additional_trial=False,new_model_calls=0,new_simulations=0,raw_arrays_or_timestamps_modified=False)
    write(out/'manifest.json',receipt);return str(out/'manifest.json')


def invalid_record(entry,out):
    """Retain invalid attempts; never turn execution errors into scored FAILs."""
    n=entry['clip_id'];runpath=Path(entry['run_dir'])/'run.json'
    if sha(runpath)!=entry['report_sha256']:raise ValueError('Invalid episode hash changed')
    run=json.loads(runpath.read_text());ready=json.loads((FROZEN/'readiness.json').read_text())
    row=next(r for r in ready['rows'] if r['clip_id']==n)
    if run['clip_id']!=n or run['valid_executions']!=0:raise ValueError('Not an own invalid attempt')
    invocations=list((Path(entry['run_dir'])/'job/inference').glob('*/invocation.json'))
    calls=len(invocations)
    value=dict(schema='epic_persona20.invalid_attempt.v1',clip_id=n,dataset='epic_kitchens',user_id=row['user_id'],
        criterion_status='FROZEN_EXPLORATORY_PROXY',execution_status=run['status'],task_success=None,
        persona_constraints_pass=None,joint_task_persona_success=None,physical_quality=None,
        valid_executions=0,model_calls=calls,result_path=str((out/'score.json').resolve()),
        reason='Invalid original episode retained without score: '+str(run.get('error') or run.get('reason') or run['status']),
        criterion_sha256=row['criterion_sha256'],source_run=str(runpath),source_run_sha256=entry['report_sha256'],
        model_call_count_scope='Retained backend invocation records, including failed attempts; no successful response inferred.',
        input_sha256={str(p):sha(p) for p in invocations},
        original_task=run.get('task_success'),original_physical=run.get('physical_quality'),archive=entry.get('archive'),
        new_model_calls_by_scorer=0,new_simulations=0)
    out.mkdir(parents=True,exist_ok=False);write(out/'score.json',value)


def once():
    launch=json.loads((BASE/'remaining19_launch_receipt01.json').read_text())
    plan=json.loads(Path(launch['plan_path']).read_text())
    if sha(launch['plan_path'])!=launch['plan_sha256']:raise ValueError('Launch plan changed')
    scorer=ROOT/'scripts/epic_persona20_score.py'
    if sha(scorer)!=plan['input_sha256'][str(scorer)]:raise ValueError('Frozen scorer changed')
    scores=[BASE/'actual505_score02/score.json'];retained=[]
    batchpath=ACTUAL/'batch.json';batchbytes=batchpath.read_bytes() if batchpath.exists() else None
    batch=json.loads(batchbytes) if batchbytes else None
    if batch:
        for entry in batch['runs']:
            n=entry['clip_id']
            if n not in SELECTED or n==505:raise ValueError('Foreign or duplicate actual case')
            out=BASE/f'actual{n}_score01';scorepath=out/'score.json'
            if entry['status'] in ('PREPARED','RUNNING','PENDING'):continue
            # The batch first publishes terminal metrics, then creates its
            # immutable archive. That intermediate state is not an audit error.
            if not entry.get('archive'):continue
            if not scorepath.exists():
                run=json.loads((Path(entry['run_dir'])/'run.json').read_text())
                if run['valid_executions']==1:
                    snapshot=BASE/f'actual{n}_batch_snapshot01.json'
                    with snapshot.open('xb') as stream:stream.write(batchbytes)
                    subprocess.run([sys.executable,str(scorer),'score','--batch',str(snapshot),'--clip',str(n),'--out',str(out)],
                        cwd=ROOT,check=True,timeout=180)
                else:invalid_record(entry,out)
            score=json.loads(scorepath.read_text())
            if score['valid_executions']==1:
                retained_path=retain_particles(entry,score)
                if retained_path:retained.append(retained_path)
            scores.append(scorepath)
    result=aggregate(scores,BASE/'sample_results.json')
    progress=dict(updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),completed=result['completed_count'],
        selected=20,particle_retention_manifests=retained,collector_sha256=sha(__file__),
        score_files={str(p):sha(p) for p in scores},batch_sha256=sha(batchpath) if batch else None,
        batch_status=batch.get('status') if batch else None,
        new_model_calls_by_collector=0,new_simulations=0)
    (BASE/'collection_progress.json').write_text(json.dumps(progress,indent=2)+'\n')
    return progress


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--watch',action='store_true');args=parser.parse_args()
    while True:
        try:result=once()
        except Exception as exc:
            error=BASE/'collection_error.json'
            if not error.exists():write(error,dict(error=repr(exc),collector_sha256=sha(__file__),raw_originals_unchanged=True))
            raise
        print(json.dumps(result),flush=True)
        if not args.watch or result['completed']==20 or result['batch_status'] not in (None,'RUNNING'):break
        time.sleep(20)


if __name__=='__main__':main()
