#!/usr/bin/env python3
"""Bounded CPU retargeting and explicit GPU job plans for local NTU/Gait100.

Default plan never starts simulation. Existing ten fits/replays are reused only
after source-bound validation. New attempts do not overwrite previous data.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

ROOT=Path(__file__).resolve().parents[1]
PATTERNS={'ntu120':re.compile(r'S\d{3}C\d{3}P\d{3}R\d{3}A\d{3}'),
          'gait3d':re.compile(r'\d{4}-camid\d+_videoid\d+-seq\d+')}
ASSETS=ROOT/'data/v2d/ntu_first/S018C003P008R001A061/retarget_run03/retarget_result.json'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def ref(path):
    p=Path(path).resolve();return {'path':str(p),'sha256':sha(p)}


def read(path):return json.loads(Path(path).read_text())


def write(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    pending=p.with_suffix('.pending.json');pending.write_text(json.dumps(value,indent=2)+'\n');pending.replace(p)


def validate_rows(dataset, rows):
    if len(rows)!=100 or len({r['sample_id'] for r in rows})!=100:
        raise ValueError('Require exactly 100 distinct frozen manifest rows')
    for row in rows:
        if (not PATTERNS[dataset].fullmatch(row['sample_id']) or not row.get('user_id')
                or type(row.get('num_frames')) is not int or row['num_frames']<2):
            raise ValueError('Invalid source identity/path or source frame count')
        expected=(re.search(r'P\d{3}',row['sample_id']).group() if dataset=='ntu120'
                  else row['sample_id'].split('-')[0])
        if expected!=row['user_id']:raise ValueError('Persistent user differs from original sample identity')
    return rows


def check_fit_identity_and_clock(dataset,row,fit,indices):
    import numpy as np
    if any(fit.get(k)!=row[k] for k in ('sample_id','user_id','action')):
        raise ValueError('Fit identity or semantic action differs from source row')
    if fit.get('explicit_persona')!=row.get('explicit_persona',{}):
        raise ValueError('Explicit persona changed during retarget')
    if dataset=='ntu120' and fit.get('condition')!=row.get('condition'):
        raise ValueError('Source recording condition changed')
    n=row['num_frames']
    if fit.get('status')!='PASS_KINEMATIC_RETARGET' or fit.get('source_frames')!=n or fit.get('converged_frames')!=n:
        raise ValueError('Require converged complete source sequence')
    expected=np.arange(n) if dataset=='ntu120' else np.asarray(row['source_frame_indices'])
    if not np.array_equal(indices,expected):raise ValueError('Original source frame order/gaps changed')
    if fit.get('timing_is_capture_timing') is not False or fit.get('source_timestamps_available') is not False:
        raise ValueError('Nominal playback cannot become measured capture timing')
    if fit.get('nominal_playback_fps')!=30.:raise ValueError('Preserve declared 30 Hz nominal playback')


def verify_fit(dataset,row,path):
    import numpy as np
    fit=read(path)
    if (Path(path).parent/'superseded.json').exists():raise ValueError('Superseded fit is not reusable')
    if dataset=='ntu120':
        from scale100_grounding import verify_ntu_fit
        verify_ntu_fit(row,path)
    else:
        from replay_gait3d_g1_isaac6 import load_retarget
        load_retarget(path)
        source=ROOT/row['files']['smpl_sequence_index']
        if sha(source)!=fit['source_sequence_index_sha256'] or sha(source)!=row['provenance']['sequence_index_sha256']:
            raise ValueError('Gait source sequence index binding changed')
    with np.load(fit['motion_file'],allow_pickle=False) as z:
        check_fit_identity_and_clock(dataset,row,fit,z['source_frame_indices'])
        for key in ('root_position_m','root_quaternion_wxyz','joint_positions_rad','fk_link_positions_m','fk_link_quaternions_wxyz'):
            if len(z[key])!=row['num_frames'] or not np.isfinite(z[key]).all():
                raise ValueError('Nonfinite or incomplete robot motion: '+key)
    return fit


def historical(dataset):
    p=ROOT/('reports/ntu_pilot10_isaac.json' if dataset=='ntu120' else 'reports/gait3d_pilot10_isaac.json')
    out={}
    for row in read(p)['samples']:
        if dataset=='ntu120':
            fit=ROOT/row['retarget_output']/'retarget_result.json';replay=ROOT/row['isaac_output']/'replay_evidence.json'
        else:
            fit=ROOT/next(a['path'] for a in row['artifacts'] if a['path'].endswith('/retarget_result.json'))
            replay=ROOT/next(a['path'] for a in row['artifacts'] if a['path'].endswith('/replay_evidence.json'))
        out[row['sample_id']]={'fit':fit,'replay':replay,'historical_report':p}
    return out


def verify_old_replay(dataset,row,fit,path):
    ev=read(path)
    if (ev['status']!='PASS' or ev.get('frames_written')!=row['num_frames']
            or ev.get('full_sequence_replayed') is not True
            or any(ev.get(k)!=row[k] for k in ('sample_id','user_id','action'))
            or ev.get('motion_sha256')!=fit['motion_sha256']):
        raise ValueError('Historical replay is incomplete or belongs to another source')
    if sha(path.parent/'replay.mp4')!=ev['video_sha256']:raise ValueError('Historical video hash changed')
    review=read(path.parent/'visual_review.json')
    review_valid=(review.get('status')=='PASS' if dataset=='ntu120' else
                  review.get('status')=='PASS_KINEMATIC_VISUAL_QC' and review.get('visual_review_complete') is True)
    if not review_valid or review.get('video_sha256')!=ev['video_sha256']:
        raise ValueError('Historical visual review is missing or stale')


def retarget_command(dataset,row,manifest,output):
    cmd=[str(ROOT/'.venv-direct3d/bin/python'),str(ROOT/'scripts'/('ntu_first_retarget.py' if dataset=='ntu120' else 'gait3d_g1_retarget.py'))]
    if dataset=='ntu120':cmd+=['--manifest',str(manifest),'--sample-id',row['sample_id']]
    else:cmd+=['--sequence-index',str(ROOT/row['files']['smpl_sequence_index'])]
    return cmd+['--reuse-assets-from',str(ASSETS),'--nominal-playback-fps','30','--output',str(output)]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('dataset',choices=PATTERNS)
    p.add_argument('--stage',choices=['plan','retarget'],default='plan');p.add_argument('--manifest',type=Path)
    p.add_argument('--attempt',default='current_quality_run01');p.add_argument('--max-new',type=int,default=2)
    p.add_argument('--sample-id',action='append');a=p.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_]+',a.attempt) or not 0<=a.max_new<=90:p.error('Unsafe attempt or max-new outside0..90')
    manifest=(a.manifest or ROOT/f'manifests/{a.dataset}.json').resolve();manifest_ref=ref(manifest)
    rows=validate_rows(a.dataset,read(manifest)['samples']);old=historical(a.dataset)
    if not set(old)<={r['sample_id'] for r in rows}:raise ValueError('Frozen pilot samples missing')
    selected=set(a.sample_id or [r['sample_id'] for r in rows])
    if not selected<={r['sample_id'] for r in rows}:raise ValueError('Unknown requested source sample')
    base=ROOT/'outputs/expansion100_scene_motion';base.mkdir(parents=True,exist_ok=True)
    snapshot=base/(a.dataset+'_manifest_'+manifest_ref['sha256'][:16]+'.json')
    if snapshot.exists() and sha(snapshot)!=manifest_ref['sha256']:raise ValueError('Frozen manifest snapshot hash mismatch')
    if not snapshot.exists():snapshot.write_bytes(manifest.read_bytes())
    state={'dataset':a.dataset,'stage':a.stage,'started_utc':datetime.now(timezone.utc).isoformat(),
        'manifest':ref(snapshot),'current_manifest':manifest_ref,'samples':[],'gpu_jobs':[],
        'gpu_executed':False,'new_cpu_executions':0,'primary_metric':{'name':'personalized_goal_state_task_success','status':'NOT_EVALUATED'},
        'scope':'Direct source motion only; no recovered room, object interaction or physical-success claim'}
    report=base/f'{a.dataset}_{a.attempt}_{a.stage}.json'
    for row in rows:
        sid=row['sample_id'];item={'sample_id':sid,'user_id':row['user_id'],'frames':row['num_frames'],'status':'NOT_ATTEMPTED'}
        try:
            if sid in old:
                fit=verify_fit(a.dataset,row,old[sid]['fit']);verify_old_replay(a.dataset,row,fit,old[sid]['replay'])
                item.update(status='REUSED_VERIFIED_OLD_REPLAY',retarget=ref(old[sid]['fit']),replay=ref(old[sid]['replay']))
            else:
                out=ROOT/f'data/v2d/{a.dataset}/scale100/{sid}'/a.attempt;fitpath=out/'retarget_result.json'
                if not out.exists() and a.stage=='retarget' and sid in selected and state['new_cpu_executions']<a.max_new:
                    out.parent.mkdir(parents=True,exist_ok=True);log=out.parent/(a.attempt+'_retarget.log')
                    env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='')
                    state['new_cpu_executions']+=1
                    with log.open('x') as stream:
                        subprocess.run(retarget_command(a.dataset,row,snapshot,out),cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
                if out.exists():
                    fit=verify_fit(a.dataset,row,fitpath)
                    item.update(status='PASS_CPU_TARGET_FIT_GPU_PENDING',retarget=ref(fitpath),motion_sha256=fit['motion_sha256'],cpu_retarget_seconds=fit['elapsed_seconds'])
                    replay=ROOT/f'data/isaac/{a.dataset}_scale100/{sid}'/a.attempt
                    command=[str(ROOT/'.venv-isaac6-v2d/bin/python'),str(ROOT/'scripts'/('replay_ntu_g1_isaac6.py' if a.dataset=='ntu120' else 'replay_gait3d_g1_isaac6.py')),'--retarget-result',str(fitpath),'--output',str(replay)]
                    state['gpu_jobs'].append({'sample_id':sid,'user_id':row['user_id'],'frames':row['num_frames'],'retarget':ref(fitpath),'command':command,'output':str(replay),'output_already_exists':replay.exists()})
        except Exception as exc:item.update(status='FAIL_RETAINED',error_type=type(exc).__name__,error=str(exc))
        state['samples'].append(item);write(report,state)
    if sha(manifest)!=manifest_ref['sha256']:raise ValueError('Input manifest changed during batch')
    state['counts']=dict(Counter(x['status'] for x in state['samples']))
    state['status']='PARTIAL_WITH_RETAINED_FAILURES' if state['counts'].get('FAIL_RETAINED') else 'PASS_BOUNDED_CPU_STAGE'
    write(report,state);print(json.dumps({'report':str(report),'status':state['status'],'counts':state['counts'],'new_cpu_executions':state['new_cpu_executions'],'gpu_jobs':len(state['gpu_jobs'])}))
    return int(bool(state['counts'].get('FAIL_RETAINED')))


if __name__=='__main__':raise SystemExit(main())
