#!/usr/bin/env python3
"""Explicit NTU/ARCTIC stages; plan is the default and never starts simulation.

Frozen pilot replays are hash-verified and referenced in place. New attempts and
reports live only under scale100 directories. Numeric replay never fabricates a
visual review or a primary task-success result.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def read(path):return json.loads(Path(path).read_text())


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.pending.json');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)


def checked(path,expected):
    path=Path(path)
    if sha(path)!=expected:raise ValueError(f'Artifact hash mismatch: {path.name}')
    return path


def verify_sources(row):
    for path in row['files'].values():
        if not (ROOT/path).is_file():raise ValueError('Manifest source missing')
    for item in row['provenance']['source_files']:checked(ROOT/item['local_path'],item['sha256'])
    if 'skeleton_sha256' in row['provenance']:
        checked(ROOT/row['files']['skeleton'],row['provenance']['skeleton_sha256'])


def verify_ntu_fit(row,path):
    fit=read(path)
    if any(fit.get(k)!=row[k] for k in ['sample_id','user_id','action','condition']):raise ValueError('Fit source identity/conditions mismatch')
    if fit.get('status')!='PASS_KINEMATIC_RETARGET' or fit.get('converged_frames')!=row['num_frames'] or fit.get('source_frames')!=row['num_frames']:raise ValueError('Incomplete or nonconverged fit')
    checked(ROOT/row['files']['skeleton'],fit['source_skeleton_sha256'])
    if fit['source_skeleton_sha256']!=row['provenance']['skeleton_sha256']:raise ValueError('Manifest skeleton binding mismatch')
    checked(fit['motion_file'],fit['motion_sha256'])
    checked(fit['assets']['prepared_mjcf'],fit['assets']['prepared_mjcf_sha256'])
    for a in fit['assets']['meshes']:checked(a['file'],a['sha256'])
    source=fit['provenance'];checked(source['source_record_path'],source['source_record_sha256'])
    frozen=read(source['source_record_path'])
    if any(frozen[k]!=row[k] for k in ['sample_id','user_id','action','condition','num_frames']):raise ValueError('Frozen fit row mismatch')
    return fit


def verify_arctic_fit(row,entry):
    if entry['sample_id']!=row['sample_id'] or entry['source_subject_id']!=row['user_id']:raise ValueError('ARCTIC source identity mismatch')
    if entry.get('retarget')!='PASS':raise ValueError('ARCTIC retarget did not pass')
    if len(entry.get('source_files',[]))!=2:raise ValueError('ARCTIC requires both original motion files')
    for record,key in zip(entry['source_files'],['motion','articulated_object_motion']):
        checked(record['path'],record['sha256'])
        checked(ROOT/row['files'][key],record['sha256'])
    processed=Path(entry['processed']).resolve()
    files=list(processed.rglob('*.parquet'))
    if not files:raise ValueError('No processed ARCTIC motion')
    for item in entry.get('processed_files',[]):checked(item['path'],item['sha256'])
    for name in ['urdf_fk_validation.json','object_urdf_fk_validation.json']:
        if read(Path(entry['attempt'])/name)['status']!='PASS':raise ValueError('Independent ARCTIC FK check missing')
    return entry


def verify_replay(dataset,row,fit,path,require_visual=False):
    path=Path(path);ev=read(path/'replay_evidence.json')
    frames=row['num_frames'] if dataset=='ntu120' else fit['frames']
    if ev.get('status')!='PASS' or not ev.get('full_sequence_replayed') or ev.get('frames_written')!=frames or ev.get('source_frames')!=frames:raise ValueError('Replay incomplete')
    checked(path/'replay.mp4',ev['video_sha256'])
    if dataset=='ntu120':
        if any(ev.get(k)!=row[k] for k in ['sample_id','user_id','action']):raise ValueError('Replay source identity mismatch')
        if ev['motion_sha256']!=fit['motion_sha256'] or ev['source_skeleton_sha256']!=row['provenance']['skeleton_sha256']:raise ValueError('Replay source/motion binding mismatch')
    else:
        processed=Path(fit['processed']).resolve()
        for item in ev['source_files']:
            p=checked(item['path'],item['sha256']).resolve()
            if not p.is_relative_to(processed):raise ValueError('Replay uses another source partition')
        for item in ev['urdfs'].values():checked(item['path'],item['sha256'])
    if require_visual:
        review=read(path/'visual_review.json')
        if review.get('status')!='PASS' or review.get('video_sha256')!=ev['video_sha256']:raise ValueError('Visual review missing or not bound to video')
    return ev


def previous(dataset,row):
    report=ROOT/('reports/ntu_pilot10_isaac.json' if dataset=='ntu120' else 'reports/arctic_pilot10_grounding.json')
    entry=next(r for r in read(report)['samples'] if r['sample_id']==row['sample_id'])
    if dataset=='ntu120':
        fit_path=ROOT/entry['retarget_output']/'retarget_result.json';checked(fit_path,entry['retarget_result_sha256'])
        fit=verify_ntu_fit(row,fit_path);path=ROOT/entry['isaac_output']
    else:
        fit=verify_arctic_fit(row,entry);path=Path(entry['isaac']['output'])
    ev=verify_replay(dataset,row,fit,path,True)
    if dataset=='ntu120' and ev['retarget_result_sha256']!=sha(fit_path):raise ValueError('Old replay fit binding mismatch')
    return {'sample_id':row['sample_id'],'user_id':row['user_id'],'status':'REUSED_VERIFIED_PILOT10',
            'replay':str(path),'video_sha256':ev['video_sha256'],'frames':ev['frames_written'],
            'historical_report':str(report.relative_to(ROOT)),'historical_report_sha256':sha(report),'new_execution':False}


def run(command,log):
    log.parent.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',OMNI_KIT_ACCEPT_EULA='YES')
    with log.open('x') as out:subprocess.run(command,cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT,check=True)


def qc(path,frames):
    video=path/'replay.mp4'
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(video),'-f','null','-'],check=True,capture_output=True)
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,width,height','-of','json',str(video)]))
    if int(probe['streams'][0]['nb_read_frames'])!=frames:raise ValueError('Full video frame count mismatch')
    indices=sorted({round(i*(frames-1)/8) for i in range(9)})
    sheet=path/'scale100_contact_sheet.jpg'
    if not sheet.exists():
        expression='+'.join('eq(n\\,%d)'%i for i in indices)
        subprocess.run(['ffmpeg','-v','error','-n','-i',str(video),'-vf',f'select={expression},scale=320:240,tile=3x3','-frames:v','1',str(sheet)],check=True,capture_output=True)
    result={'status':'PASS_MEDIA_NUMERIC_ONLY','video_sha256':sha(video),'decoded_frames':frames,'contact_sheet':str(sheet),'contact_sheet_sha256':sha(sheet),'inspected_frame_candidates':indices,'visual_review_complete':False}
    write(path/'scale100_media_validation.json',result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset',choices=['ntu120','arctic'])
    p.add_argument('--manifest',type=Path)
    p.add_argument('--stage',choices=['plan','retarget','replay','qc'],default='plan')
    p.add_argument('--sample-id',action='append')
    p.add_argument('--attempt',default='run01')
    args=p.parse_args()
    if not args.attempt.replace('_','').isalnum():raise ValueError('Unsafe attempt name')
    manifest=args.manifest or ROOT/f'outputs/scale100/{args.dataset}/ready_manifest.json'
    document=read(manifest);rows=document['samples'];frozen=read(ROOT/f'manifests/pilot10/{args.dataset}.json')['samples']
    if len(rows)!=100 or len({r['sample_id'] for r in rows})!=100 or document.get('sample_limit')!=100:raise ValueError('Require explicit complete 100-sample manifest')
    old={r['sample_id']:r for r in frozen}
    if any(next((r for r in rows if r['sample_id']==sid),None)!=value for sid,value in old.items()):raise ValueError('Frozen pilot rows must remain unchanged')
    if args.sample_id and not set(args.sample_id)<={r['sample_id'] for r in rows}:raise ValueError('Unknown requested sample')
    state={'dataset':args.dataset,'stage':args.stage,'manifest_sha256':sha(manifest),'samples':[],'primary_metric':{'status':'NOT_EVALUATED','value':None},'new_gpu_execution':False,'gpu_processes_started':0}
    output=ROOT/f'outputs/scale100/{args.dataset}/grounding_{args.stage}_{args.attempt}.json'
    for row in rows:
        sid=row['sample_id'];safe=sid.replace('/','__')
        item={'sample_id':sid,'user_id':row['user_id'],'status':'NOT_ATTEMPTED','new_execution':False}
        try:
            verify_sources(row)
            if sid in old:
                item=previous(args.dataset,row)
            elif args.stage!='plan' and (not args.sample_id or sid in args.sample_id):
                base=ROOT/f'data/v2d/{args.dataset}/scale100/{safe}'/args.attempt
                replay=ROOT/f'data/isaac/{args.dataset}_scale100/{safe}'/args.attempt
                if args.stage=='retarget':
                    if base.exists():raise FileExistsError('Attempt exists; inspect it or use a new --attempt')
                    if args.dataset=='ntu120':
                        run([str(ROOT/'.venv-direct3d/bin/python'),'scripts/ntu_first_retarget.py','--manifest',str(manifest),'--sample-id',sid,'--reuse-assets-from',str(ROOT/'data/v2d/ntu_first/S018C003P008R001A061/retarget_run03/retarget_result.json'),'--output',str(base)],base.parent/(args.attempt+'_retarget.log'))
                    else:
                        from arctic_pilot10 import inspect_source,verify_manifest_sources,process
                        cfg=argparse.Namespace(hmd=ROOT/'data/v2d/arctic_authorized_pilot/human_motion_data',v2d_root=ROOT.parent/'video_to_data',loader_device='cpu')
                        source=inspect_source(cfg.hmd,sid);verify_manifest_sources(source,row)
                        process(source,cfg,base)
                if args.dataset=='ntu120':
                    fit_path=base/'retarget_result.json';fit=verify_ntu_fit(row,fit_path);frames=row['num_frames']
                else:
                    fit=verify_arctic_fit(row,read(base/'result.json'));frames=fit['frames']
                item.update(status='PASS_RETARGET_ONLY',retarget=str(base),frames=frames,new_execution=args.stage=='retarget')
                if args.stage=='replay':
                    if replay.exists():raise FileExistsError('Replay attempt exists; preserve it and choose a new --attempt')
                    lockpath=ROOT/'outputs/scale100/isaac_queue.lock';lockpath.parent.mkdir(parents=True,exist_ok=True)
                    with lockpath.open('a') as lock:
                        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                        if args.dataset=='ntu120':
                            command=[str(ROOT/'.venv-isaac6-v2d/bin/python'),'scripts/replay_ntu_g1_isaac6.py','--retarget-result',str(fit_path),'--output',str(replay)]
                        else:
                            command=[str(ROOT/'.venv-direct3d/bin/python'),'scripts/run_isaac_eval.py','--v2d-root',str(ROOT.parent/'video_to_data'),'--motion',fit['processed'],'--object-urdf',fit['object_urdf'],'--python',str(ROOT/'.venv-isaac6-v2d/bin/python'),'--output',str(replay)]
                        state['new_gpu_execution']=True
                        state['gpu_processes_started']+=1
                        run(command,replay.parent/(args.attempt+'_replay.log'))
                if args.stage in ['replay','qc']:
                    ev=verify_replay(args.dataset,row,fit,replay)
                    if args.dataset=='ntu120' and ev['retarget_result_sha256']!=sha(fit_path):raise ValueError('Replay fit hash mismatch')
                    media=qc(replay,frames)
                    item.update(status='PASS_REPLAY_VISUAL_PENDING',replay=str(replay),media=media,new_execution=args.stage=='replay')
        except Exception as exc:
            item.update(status='FAIL_RETAINED',error_type=type(exc).__name__,error=str(exc))
        state['samples'].append(item);write(output,state)
    state['counts']={key:sum(r['status']==key for r in state['samples']) for key in {r['status'] for r in state['samples']}}
    state['status']='PARTIAL' if any(r['status']=='FAIL_RETAINED' for r in state['samples']) else 'PLAN_READY' if args.stage=='plan' else 'STAGE_COMPLETE_WITH_LIMITED_SCOPE'
    write(output,state);print(json.dumps({'report':str(output.relative_to(ROOT)),'status':state['status'],'counts':state['counts'],'primary_metric':state['primary_metric']}))
    return 1 if state['status']=='PARTIAL' else 0


if __name__=='__main__':raise SystemExit(main())
