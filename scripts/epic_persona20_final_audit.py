"""Final hash/source/count closure of EPIC20; never launches or rescores motion."""
import argparse
import json
from pathlib import Path

from epic_persona20_prepare import ROOT,BASE,SELECTED,DRAWERS,sha,write
from epic_persona20_score import FROZEN


def rehash(mapping):
    for name,expected in mapping.items():
        if sha(name)!=expected:raise ValueError('Bound input changed: '+name)


def merge_hashes(target,source):
    for name,digest in source.items():
        if name in target and target[name]!=digest:raise ValueError('Conflicting historical hashes: '+name)
        target[name]=digest


def validate_row(row,score,run,expected):
    n=row['clip_id']
    if score['clip_id']!=n or run['clip_id']!=n or score['user_id']!=expected['user_id']:
        raise ValueError('Foreign source')
    for name in ('task_success','persona_constraints_pass','joint_task_persona_success','physical_quality','valid_executions','model_calls'):
        if row[name]!=score[name]:raise ValueError('Summary differs from score: '+name)
    if score['criterion_sha256']!=expected['criterion_sha256']:raise ValueError('Foreign criterion')
    if score['valid_executions']==1:
        if run['status']!='COMPLETED' or run['valid_executions']!=1:raise ValueError('Valid score on invalid episode')
        if score['task_success']!=run['task_success'] or score['physical_quality']!=run['physical_quality']:
            raise ValueError('Original task/physical outcome changed')
        if score['source_sample_id']!=expected['source_sample']:raise ValueError('Foreign source sample')
        persona=score['persona_constraints_pass']
        joint=score['task_success'] and persona if persona is not None else None
        if score['joint_task_persona_success']!=joint:raise ValueError('Incorrect joint outcome')
    elif run['valid_executions']!=0 or any(score[k] is not None for k in ('task_success','persona_constraints_pass','joint_task_persona_success','physical_quality')):
        raise ValueError('Invalid attempt was converted into a score')


def audit(out):
    canonical=BASE/'sample_results.json';data=json.loads(canonical.read_text());canonical_hash=sha(canonical)
    if [r['clip_id'] for r in data['rows']]!=list(SELECTED):raise ValueError('Selection/order changed')
    if any(r['execution_status']=='PENDING' for r in data['rows']):raise ValueError('Pending episodes remain')
    ready_path=FROZEN/'readiness.json';ready=json.loads(ready_path.read_text());expected={r['clip_id']:r for r in ready['rows']}
    captured={str(canonical):canonical_hash,str(ready_path):sha(ready_path)};merge_hashes(captured,ready['input_sha256'])
    unique_runs=set();rows=[]
    for row in data['rows']:
        path=Path(row['result_path']);score=json.loads(path.read_text());captured[str(path)]=sha(path)
        runpath=Path(score['source_run']);run=json.loads(runpath.read_text())
        if sha(runpath)!=score['source_run_sha256']:raise ValueError('Original episode changed')
        if str(runpath.resolve()) in unique_runs:raise ValueError('Repeated original episode')
        unique_runs.add(str(runpath.resolve()));captured[str(runpath)]=score['source_run_sha256']
        validate_row(row,score,run,expected[row['clip_id']])
        merge_hashes(captured,score.get('input_sha256',{}))
        if score['valid_executions']==1:
            copied=path.parent/'scorer.py'
            if sha(copied)!=score['scorer_sha256']:raise ValueError('Executed scorer source copy differs')
            captured[str(copied)]=score['scorer_sha256']
            verpath=runpath.parent/'job/evidence/verification.json';ver=json.loads(verpath.read_text())
            if len(ver['astra_decisions'])!=score['model_calls']:raise ValueError('Accepted request count differs')
            invocation_paths=list((runpath.parent/'job/inference').glob('*/invocation.json'))
            if len(invocation_paths)!=score['model_calls']:raise ValueError('Backend invocation count differs from accepted requests')
            for invocation_path in invocation_paths:
                invocation=json.loads(invocation_path.read_text())
                if invocation.get('backend')!='codex' or invocation.get('model')!='gpt-6-astra':raise ValueError('Unexpected actual model backend')
                captured[str(invocation_path)]=sha(invocation_path)
            archive=Path(score['archive_manifest']);manifest=json.loads(archive.read_text())
            if manifest['clip_id']!=row['clip_id'] or Path(manifest['source_run_dir']).resolve()!=runpath.parent.resolve() or manifest['status']!='ARCHIVED' or manifest['missing_evidence']:
                raise ValueError('Incomplete or foreign original archive')
            if row['clip_id'] not in DRAWERS:
                retention=ROOT/'results/v2d_persona20/epic_particles/epic_remaining19_actual01'/f"clip{row['clip_id']:04d}"/'attempt0001/manifest.json'
                receipt=json.loads(retention.read_text());captured[str(retention)]=sha(retention)
                if receipt['original_archive_sha256']!=sha(archive) or receipt['additional_trial'] is not False:raise ValueError('Foreign particle supplement')
                if len(receipt['files'])!=2 or {a['file'] for a in receipt['files']}!={'raw_flow_particles.npz','trace_particles.npz'}:raise ValueError('Incomplete particle supplement')
                merge_hashes(captured,receipt['original_input_sha256'])
                originals={str(Path(a['original_path']).resolve()):a['source_sha256'] for a in manifest['files']}
                for artifact in receipt['files']:
                    if originals.get(str(Path(artifact['source_path']).resolve()))!=artifact['sha256']:raise ValueError('Particle supplement differs from original archive')
                    captured[artifact['source_path']]=artifact['sha256'];captured[str(retention.parent/artifact['file'])]=artifact['sha256']
        rows.append(dict(clip_id=row['clip_id'],source_run=str(runpath),source_run_sha256=score['source_run_sha256'],
            score_path=str(path),score_sha256=sha(path),task_success=row['task_success'],persona_constraints_pass=row['persona_constraints_pass'],
            physical_quality=row['physical_quality'],valid_executions=row['valid_executions'],model_calls=row['model_calls']))
    rehash(captured)
    value=dict(schema='epic_persona20.final_hash_closure.v1',status='ALL20_TERMINAL_EVIDENCE_BOUND',rows=rows,
        selected_count=20,valid_count=sum(r['valid_executions'] for r in rows),persona_scored=sum(r['persona_constraints_pass'] is not None for r in rows),
        task_pass=sum(r['task_success'] is True for r in rows),persona_pass=sum(r['persona_constraints_pass'] is True for r in rows),
        physical_pass=sum(r['physical_quality'] is True for r in rows),model_calls=sum(r['model_calls'] for r in rows),
        input_sha256=captured,auditor_sha256=sha(__file__),new_model_calls=0,new_simulations=0,raw_trajectories_modified=False)
    write(out,value);return value


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    result=audit(args.out);print(json.dumps({k:v for k,v in result.items() if k not in ('rows','input_sha256')}))
