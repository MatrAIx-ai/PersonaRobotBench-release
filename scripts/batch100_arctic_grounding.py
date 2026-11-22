#!/usr/bin/env python3
"""Bounded CPU ARCTIC grounding with explicit, unexecuted Isaac commands.

Reuses verified old pilot attempts and new native V2D results. No source asset
is rewritten and no GPU is started. Empty-geometry plans bind real processed
Parquet files to released identity; they do not invent an accepted replay.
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
import shlex

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
HMD=ROOT/'data/v2d/arctic_authorized_pilot/human_motion_data'
V2D=ROOT.parent/'video_to_data'
PATTERN=re.compile(r'(s\d{1,2})/([A-Za-z0-9]+)_(grab|use)_(\d{2})')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def ref(path):
    p=Path(path).resolve();return {'path':str(p),'sha256':sha(p)}


def checked(item):
    p=Path(item['path']).resolve()
    if not p.is_file() or sha(p)!=item['sha256']:raise ValueError('Missing or changed artifact: '+str(p))
    return p


def read(path):return json.loads(Path(path).read_text())


def fresh(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:json.dump(value,f,indent=2);f.write('\n')


def progress(path,value):
    """Update only a fresh run's progress file, keeping source attempts immutable."""
    path=Path(path);pending=path.with_suffix('.pending.json')
    pending.write_text(json.dumps(value,indent=2)+'\n');pending.replace(path)


def validate_rows(rows):
    if len(rows)!=100 or len({r['sample_id'] for r in rows})!=100:
        raise ValueError('Require the selected 100 unique source records')
    for row in rows:
        match=PATTERN.fullmatch(row['sample_id'])
        if not match or row.get('user_id')!=match[1] or row.get('source_subject_id')!=match[1]:
            raise ValueError('Source subject identity differs; s7 is not aliased to s07')
        if row.get('action')!=f'{match[3]} {match[2]}':raise ValueError('Released object/intent action differs')
        clock=row['provenance']['timing'];n=clock['frame_count']
        if type(n)!=int or n<2 or clock['frame_range_zero_based_half_open']!=[0,n] or clock['fps']!=30.:
            raise ValueError('Require full original array rows and declared 30Hz nominal playback')
    return rows


def verify_source(row):
    from arctic_pilot10 import inspect_source,verify_manifest_sources
    source=inspect_source(HMD,row['sample_id'])
    audit=verify_manifest_sources(source,row)
    if audit['status']!='PASS' or source['frames']!=row['provenance']['timing']['frame_count']:
        raise ValueError('Manifest must bind the actual source files and complete frame count')
    return source


def verify_attempt(row,source,attempt,record=None):
    from arctic_pilot10 import verify_loaded_source,verify_source_preservation,verify_objects
    from robotic_grounding.retarget.data_logger import ManoSharpaData
    report=read(attempt/'result.json')
    if report.get('retarget') not in ('PASS','PASS_ARRAY_SCHEMA_AND_SOURCE_PRESERVATION'):
        raise ValueError('Native hand/object retarget has not passed')
    if report.get('status') not in ('PASS',None):raise ValueError('Failed/incomplete native attempt')
    if report.get('sample_id',source['sample_id'])!=row['sample_id']:
        raise ValueError('Retarget source sample mismatch')
    for item in report['source_files']:checked(item)
    expected={str(Path(x['path']).resolve()):x['sha256'] for x in source['source_files']}
    actual={str(Path(x['path']).resolve()):x['sha256'] for x in report['source_files']}
    if expected!=actual:raise ValueError('Retarget raw source identity differs')
    files=report.get('processed_files') or (record or {}).get('processed_files')
    hand_audit_path=attempt/'urdf_fk_validation.json';hand_audit=read(hand_audit_path)
    if files is None:files=hand_audit['source_files']
    if len(files)!=1:raise ValueError('Require exactly one processed sequence Parquet')
    motion=checked(files[0])
    if motion.parent.parent.parent.resolve()!=(attempt/'processed').resolve():
        raise ValueError('Processed Parquet escapes exact attempt partition')
    actual_files=list((attempt/'processed').rglob('*.parquet'))
    if len(actual_files)!=1 or actual_files[0].resolve()!=motion:
        raise ValueError('Extra or missing sequence partition')
    if hand_audit['status']!='PASS' or {str(checked(x)):x['sha256'] for x in hand_audit['source_files']}!={str(motion):sha(motion)}:
        raise ValueError('Hand FK audit does not bind actual processed motion')
    for side in ('left','right'):
        hand=hand_audit['hands'][side]
        if hand['status']!='PASS' or hand['frames']!=source['frames']:raise ValueError('Incomplete hand FK verification')
        checked(hand['urdf']);checked(hand['retarget_mjcf'])
    loaded=ManoSharpaData.from_parquet(str(attempt/'arctic_loaded'))
    processed=ManoSharpaData.from_parquet(str(attempt/'processed'))
    if processed.sequence_id!=source['native_sequence_id'] or loaded.sequence_id!=processed.sequence_id:
        raise ValueError('Processed sequence identity differs from raw source')
    if processed.fps!=30. or processed.object_name!=source['object_name']:
        raise ValueError('Object identity or nominal source clock differs')
    source_audit=verify_loaded_source(loaded,source)
    preservation=verify_source_preservation(loaded,processed,source)
    object_audit=verify_objects(processed,Path(source['object_urdf']))
    saved_object=read(attempt/'object_urdf_fk_validation.json')
    if saved_object['status']!='PASS' or saved_object['urdf_sha256']!=sha(Path(source['object_urdf'])):
        raise ValueError('Original object FK audit invalid')
    quality=read(attempt/'quality.json')
    for side in ('left','right'):
        if quality['hands'][side]['joint_limit_violating_frames_over_1e_5_radians']!=0:
            raise ValueError('Native hand joint limits failed')
    return {'status':'PASS_CPU_SOURCE_AND_FK_BINDING','result':ref(attempt/'result.json'),
            'processed_motion':ref(motion),'source_to_loaded':source_audit,'preservation':preservation,
            'hand_fk_audit':ref(hand_audit_path),'object_fk_readback':object_audit,
            'quality':ref(attempt/'quality.json'),'source_files':source['source_files'],
            'object_urdf':ref(source['object_urdf']),
            'motion_points':np.concatenate([np.asarray(getattr(processed,f'robot_{s}_frames'))[...,:3].reshape(-1,3) for s in ('left','right')]+[np.asarray(processed.object_body_position).reshape(-1,3)])}


def make_plan(row,audit,manifest,path):
    from scene_pilot_environment import plan_environment,bounds_from_points
    from scene_pilot_attach import load_verified_plan
    plan=plan_environment(dataset='arctic',sample_id=row['sample_id'],user_id=row['user_id'],
                          motion_bounds=bounds_from_points(audit['motion_points']))
    plan.update(scene_type='identity_binding_only_no_geometry',boxes=[],support=None,floor_z_m=None,
        floor_present=False,table_present=False,room_present=False,environment_geometry_present=False,
        sample_manifest=str(manifest.resolve()),sample_manifest_sha256=sha(manifest),
        source_motion_sha256=audit['processed_motion']['sha256'],
        source_artifacts=[audit['result'],audit['processed_motion'],audit['hand_fk_audit'],audit['object_urdf']],
        limitations=['This empty compatibility plan binds source identity and processed motion; no floor, table or room is created.',
                     'Scene source reconstruction and physical interaction are not evaluated.',
                     'Frame clock is the V2D ARCTIC loader nominal 30Hz, not measured capture timestamps.',
                     'Any later PASS is kinematic replay only; personalized goal-state task success remains NOT_EVALUATED.'])
    if path.exists():
        if read(path)!=plan:raise ValueError('Refusing to replace a different identity-binding plan')
    else:fresh(path,plan)
    load_verified_plan(path,{'source_dataset':'arctic','sample_id':row['sample_id'],'user_id':row['user_id'],
                             'source_files':[audit['processed_motion']]})
    return ref(path)


def replay_command(audit,plan,output):
    return [str(ROOT/'.venv-isaac6-v2d/bin/python'),str(ROOT/'scripts/replay_v2d_isaac6.py'),
            '--v2d',str(V2D),'--motion-file',audit['processed_motion']['path'],
            '--object-urdf',audit['object_urdf']['path'],'--scene-environment',plan['path'],'--output',str(output)]


def verify_old_replay(record,audit,source):
    output=Path(record['isaac']['output']);r=read(output/'replay_evidence.json');review=read(output/'visual_review.json')
    if (r['status']!='PASS' or r.get('full_sequence_replayed') is not True
            or r['source_frames']!=source['frames'] or r['frames_written']!=source['frames']
            or r['requested_frames']!=source['frames'] or r['source_fps']!=30.):raise ValueError('Old replay is incomplete')
    if {str(checked(x)):x['sha256'] for x in r['source_files']}!={audit['processed_motion']['path']:audit['processed_motion']['sha256']}:
        raise ValueError('Old replay belongs to other processed motion')
    for item in r['urdfs'].values():checked(item)
    if sha(output/'replay.mp4')!=r['video_sha256'] or review.get('video_sha256')!=r['video_sha256']:
        raise ValueError('Old replay video/review binding changed')
    if review['status']!='PASS':raise ValueError('Old replay has no passing visual review')
    return ref(output/'replay_evidence.json')


def verify_first_two_replay(row,audit,output):
    """Reuse only the two now-executed samples with independent scoped reviews."""
    from scene_motion_tracks import load_motion_tracks
    sid=row['sample_id']
    if sid not in ('s05/box_use_01','s08/box_use_01'):raise ValueError('No scoped additional replay registered')
    replay=output/'replay_evidence.json';r=read(replay);tracks=load_motion_tracks(replay)
    if (tracks.metadata['sample_id']!=sid or tracks.metadata['user_id']!=row['user_id']
            or tracks.metadata['semantic_action']!=row['action'] or tracks.frame_count!=row['provenance']['timing']['frame_count']
            or tracks.fps!=30. or r['source_files']!=[audit['processed_motion']]):
        raise ValueError('Additional accepted replay differs from original source')
    if sha(output/'replay.mp4')!=r['video_sha256']:raise ValueError('Additional replay video changed')
    numeric_path=ROOT/'outputs/arctic100_grounding/first2_execute01.json'
    entries=[x for x in read(numeric_path)['samples'] if x['sample_id']==sid]
    if (len(entries)!=1 or not entries[0]['status'].startswith('PASS_REPLAY_')
            or entries[0]['replay']!=ref(replay) or entries[0]['video']['sha256']!=r['video_sha256']):
        raise ValueError('Missing hash-bound independent numerical/decode audit')
    review_path=ROOT/f'outputs/arctic100_grounding/{row["user_id"]}_independent_visual_review01.json';review=read(review_path)
    if (review['status']!='PASS_SCOPED_REPLAY_VISUAL_QC' or review['replay']!=ref(replay)
            or review['video_sha256']!=r['video_sha256'] or review['sample_id']!=sid):
        raise ValueError('Missing exact scoped visual review')
    return {'replay':ref(replay),'numeric_audit':ref(numeric_path),'scoped_visual_review':ref(review_path)}


def run(args):
    from arctic_pilot10 import process
    manifest=args.manifest.resolve();rows=validate_rows(read(manifest)['samples'])
    out=args.output.resolve()
    if out.exists():raise FileExistsError('Use a fresh planning directory')
    out.mkdir(parents=True);frozen=out/'manifest.json';frozen.write_bytes(manifest.read_bytes())
    code_snapshot=out/'batch_driver_snapshot.py';code_snapshot.write_bytes(Path(__file__).read_bytes())
    old={x['sample_id']:x for x in read(ROOT/'reports/arctic_pilot10_grounding.json')['samples']}
    if len(old)!=10 or not set(old)<={r['sample_id'] for r in rows}:raise ValueError('Frozen original ten not preserved')
    selected=set(args.sample_id or [r['sample_id'] for r in rows])
    if not selected<={r['sample_id'] for r in rows}:raise ValueError('Unknown requested sample')
    state={'status':'RUNNING','created_utc':datetime.now(timezone.utc).isoformat(),'manifest':ref(frozen),
           'stage':args.stage,'new_cpu_executions':0,'gpu_executed':False,'samples':[],'gpu_jobs':[],
           'primary_metric':'NOT_EVALUATED','script':ref(code_snapshot)}
    progress(out/'plan.json',state)
    for row in rows:
        sid=row['sample_id'];safe=sid.replace('/','__')
        item={'sample_id':sid,'user_id':row['user_id'],'semantic_action':row['action'],
              'explicit_persona':row.get('explicit_persona',{}),'frames':row['provenance']['timing']['frame_count'],
              'status':'NOT_SELECTED' if sid not in selected else 'NOT_ATTEMPTED'}
        state['samples'].append(item)
        if sid in selected:
            try:
                source=verify_source(row)
                attempt=Path(old[sid]['attempt']) if sid in old else ROOT/'data/v2d/arctic/scale100'/safe/args.attempt
                body=ROOT/'data/processed/humanoid_source/arctic_scale100'/safe/'body_decode_run01/source_decode.json'
                item['cached_body']=ref(body) if body.is_file() else None
                item['cached_body_status']='SOURCE_ONLY_NOT_ACCEPTED_REPLAY_BOUND' if body.is_file() else 'MISSING_NO_BODY_INFERRED'
                if not attempt.exists() and args.stage=='retarget' and state['new_cpu_executions']<args.max_new:
                    state['new_cpu_executions']+=1
                    item['status']='RUNNING_CPU_NATIVE_RETARGET';state['active_sample_id']=sid
                    progress(out/'plan.json',state);print(f'ARCTIC {sid}: CPU native retarget started',flush=True)
                    # Explicit source loader and native retarget use CPU; never invoke replay().
                    os.environ['CUDA_VISIBLE_DEVICES']=''
                    process(source,argparse.Namespace(hmd=HMD,v2d_root=V2D,loader_device='cpu'),attempt)
                if attempt.exists():
                    audit=verify_attempt(row,source,attempt,old.get(sid));plan=make_plan(row,audit,frozen,out/'plans'/f'{safe}.json')
                    item.update(status='PASS_CPU_REPLAY_PENDING',audit={k:v for k,v in audit.items() if k!='motion_points'},identity_binding_plan=plan)
                    if sid in old:
                        item.update(status='REUSED_VERIFIED_OLD_REPLAY',replay=verify_old_replay(old[sid],audit,source))
                    else:
                        output=ROOT/'data/isaac/arctic_scale100'/safe/args.attempt
                        if sid in ('s05/box_use_01','s08/box_use_01') and output.exists():
                            item.update(status='REUSED_VERIFIED_ADDITIONAL_REPLAY',**verify_first_two_replay(row,audit,output))
                        else:
                            cmd=replay_command(audit,plan,output)
                            state['gpu_jobs'].append({'dataset':'arctic','sample_id':sid,'user_id':row['user_id'],
                                'frames':source['frames'],'nominal_fps':30.,'processed_motion':audit['processed_motion'],
                                'identity_binding_plan':plan,'command':cmd,'shell_command':shlex.join(cmd),
                                'output':str(output),'output_already_exists':output.exists(),'status':'NOT_RUN',
                                'source_scene_reconstructed':False,'physical_task_success':'NOT_EVALUATED'})
                else:item.update(status='READY_SOURCE_CPU_NOT_RUN',source_files=source['source_files'])
            except Exception as exc:item.update(status='FAIL_RETAINED',error_type=type(exc).__name__,error=str(exc))
        state['active_sample_id']=None;state['counts']=dict(Counter(x['status'] for x in state['samples']))
        progress(out/'plan.json',state);print(f'ARCTIC {sid}: {item["status"]}',flush=True)
    if sha(manifest)!=sha(frozen):raise ValueError('Source manifest changed during planning')
    state['counts']=dict(Counter(x['status'] for x in state['samples']))
    state['status']='PARTIAL_WITH_RETAINED_FAILURES' if state['counts'].get('FAIL_RETAINED') else 'PASS_BOUNDED_CPU_STAGE'
    progress(out/'plan.json',state)
    print(json.dumps({'report':str(out/'plan.json'),'counts':state['counts'],'gpu_jobs':len(state['gpu_jobs']),
                      'new_cpu_executions':state['new_cpu_executions']},indent=2))
    return state


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,default=ROOT/'manifests/arctic.json')
    p.add_argument('--output',type=Path,required=True);p.add_argument('--stage',choices=('plan','retarget'),default='plan')
    p.add_argument('--attempt',default='second_quality_run01');p.add_argument('--max-new',type=int,default=0)
    p.add_argument('--sample-id',action='append');a=p.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_]+',a.attempt) or not 0<=a.max_new<=88:p.error('Invalid fresh attempt or bounded max-new')
    r=run(a);return int(bool(r['counts'].get('FAIL_RETAINED')))


if __name__=='__main__':raise SystemExit(main())
