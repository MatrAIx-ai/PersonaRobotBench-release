#!/usr/bin/env python3
"""Validate or serially run bounded ARCTIC hand/object Isaac jobs.

Default execution is CPU planning/audit only. --execute and a positive
--max-new are both required for new GPU jobs. The shared lock covers each
Isaac process; failed attempts are retained, never overwritten. Decode and
state readback remain separate from visual approval and physical task success.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time

import numpy as np

from batch100_arctic_grounding import (ROOT,V2D,checked,read,ref,sha,validate_rows,
                                      verify_source,verify_attempt,replay_command)
from scene_pilot_attach import load_verified_plan
from scene_motion_tracks import load_motion_tracks


class GPULockTimeout(TimeoutError):
    """Resource contention, distinct from a source or simulator failure."""


def acquire_gpu_lock(stream,wait_seconds,on_wait=None,poll_seconds=.25):
    if (not math.isfinite(wait_seconds) or not math.isfinite(poll_seconds)
            or wait_seconds<=0 or poll_seconds<=0):
        raise ValueError('Positive finite bounded lock wait required')
    started=time.monotonic();next_notice=started
    # A blocking syscall joins the kernel wait queue. Repeated LOCK_NB polling
    # can starve when other workers are already blocked on the same lock.
    # The inherited descriptor shares its open-file description with the parent;
    # the acquired flock therefore survives this short helper's exit. No GPU
    # process inherits this descriptor or recursively requests the lock.
    process=subprocess.Popen(['flock','-x','-E','75','-w',str(wait_seconds),str(stream.fileno())],
                             pass_fds=(stream.fileno(),),stdout=subprocess.DEVNULL,
                             stderr=subprocess.PIPE)
    acquired=False
    try:
        while process.poll() is None:
            now=time.monotonic()
            if on_wait is not None and now>=next_notice:
                on_wait(now-started);next_notice=now+5.
            # flock enforces the requested timeout. This extra bounded watchdog
            # handles a broken helper without leaving an orphan lock waiter.
            if now-started>wait_seconds+1.:
                process.kill();process.wait()
                raise GPULockTimeout(f'Shared GPU lock helper exceeded {wait_seconds:g} seconds; no new GPU job started')
            time.sleep(min(poll_seconds,.1))
        error=process.stderr.read().decode(errors='replace')
        if process.returncode==75:
            raise GPULockTimeout(f'Shared GPU remained busy for {wait_seconds:g} seconds; no new GPU job started')
        if process.returncode!=0:
            raise RuntimeError(f'GPU flock helper exited {process.returncode}: {error[:1000]}')
        acquired=True
        return time.monotonic()-started
    finally:
        if process.poll() is None:
            process.kill();process.wait()
        process.stderr.close()
        if not acquired:
            # A callback/interrupt can occur immediately after helper acquisition.
            fcntl.flock(stream,fcntl.LOCK_UN)


def save(path,payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.pending')
    tmp.write_text(json.dumps(payload,indent=2)+'\n');tmp.replace(path)


def validated_output(path,sample_id,attempt_name):
    raw=Path(path)
    if raw.is_symlink():raise ValueError('Replay output may not be a symlink')
    output=raw.resolve()
    # Resolve only the repository's intentional data-root link. Internal sample
    # aliases must not redefine the permitted destination by escaping that root.
    expected=(ROOT/'data').resolve()/'isaac/arctic_scale100'/sample_id.replace('/','__')
    if output.parent!=expected or output.name!=attempt_name:
        raise ValueError('Unexpected output directory, symlink escape, or attempt identity')
    return output


def validate_job(job,row,frozen_manifest):
    if (job.get('dataset')!='arctic' or job.get('sample_id')!=row['sample_id']
            or job.get('user_id')!=row['user_id'] or job.get('frames')!=row['provenance']['timing']['frame_count']
            or job.get('nominal_fps')!=30.):raise ValueError('Job identity/clock differs from released source')
    motion=checked(job['processed_motion']);plan_path=checked(job['identity_binding_plan']);plan=read(plan_path)
    if (Path(plan['sample_manifest']).resolve()!=frozen_manifest.resolve()
            or plan['sample_manifest_sha256']!=sha(frozen_manifest)
            or plan.get('scene_type')!='identity_binding_only_no_geometry'
            or plan.get('boxes')!=[] or plan.get('support') is not None
            or any(plan.get(k) is not False for k in ('floor_present','table_present','room_present','environment_geometry_present'))):
        raise ValueError('Require the exact frozen manifest and empty-geometry binding plan')
    load_verified_plan(plan_path,{'source_dataset':'arctic','sample_id':row['sample_id'],'user_id':row['user_id'],
                                 'source_files':[ref(motion)]})
    result_refs=[x for x in plan['source_artifacts'] if Path(x['path']).name=='result.json']
    if len(result_refs)!=1:raise ValueError('Plan must identify one original native result')
    result=checked(result_refs[0]);source=verify_source(row)
    audit=verify_attempt(row,source,result.parent)
    if audit['processed_motion']!=ref(motion):raise ValueError('Plan/replay Parquet differs from native source result')
    # Recompute hand FK from actual saved robot joints, independently of cached audit claims.
    from direct3d_validate_urdf_fk import validate
    actual_fk=validate(result.parent,V2D)
    if actual_fk['status']!='PASS':raise ValueError('Independent original-URDF hand FK failed')
    output=validated_output(job['output'],row['sample_id'],result.parent.name)
    command=replay_command(audit,ref(plan_path),output)
    # Queues contain commands for human review; do not execute arbitrary supplied argv.
    supplied=job.get('command')
    normalized=list(supplied) if isinstance(supplied,list) else []
    if normalized and '--output' in normalized:
        i=normalized.index('--output')+1;normalized[i]=str(Path(normalized[i]).resolve())
    if normalized!=command:raise ValueError('Queue command changed; use the generated full-sequence command')
    return {'source':source,'audit':audit,'hand_fk_recomputed':actual_fk,'motion':motion,
            'plan':plan_path,'output':output,'command':command}


def validate_report_header(report,row,motion,plan_path):
    n=row['provenance']['timing']['frame_count']
    if (report.get('status')!='PASS' or report.get('full_sequence_replayed') is not True
            or any(report.get(k)!=n for k in ('source_frames','frames_written','requested_frames'))
            or report.get('source_fps')!=30.
            or report.get('source_dataset')!='arctic' or report.get('sample_id')!=row['sample_id']
            or report.get('user_id')!=row['user_id'] or report.get('semantic_action')!=row['action']):
        raise ValueError('Replay is partial or differs from original identity/action/clock')
    if (report.get('physics_feasibility_evaluated') is not False
            or report.get('reconstruction_evaluated') is not False
            or report.get('primary_metric',{}).get('status')!='NOT_EVALUATED'):
        raise ValueError('Kinematic replay must not claim physics, reconstruction or task success')
    if report.get('source_files')!=[ref(motion)]:raise ValueError('Replay source artifact differs')
    scene=report.get('scene_environment',{})
    if (Path(scene.get('plan_file','')).resolve()!=plan_path.resolve()
            or scene.get('plan_sha256')!=sha(plan_path) or scene.get('plan')!=read(plan_path)):
        raise ValueError('Replay did not load the hash-bound empty geometry plan')


def verify_recorded_frames(records,motion_row,count):
    if len(records)!=count or [x.get('source_frame') for x in records]!=list(range(count)):
        raise ValueError('Frame evidence is missing, duplicated, truncated or reordered')
    maximum={'position_m':0.,'quaternion_component':0.,'reported_joint_rad':0.,'object_link_m':0.,'object_link_quaternion':0.}
    for i,record in enumerate(records):
        if set(record.get('actors',{}))!={'left','right','object'}:raise ValueError('Recorded actors differ')
        for side in ('left','right','object'):
            actual=record['actors'][side]
            if side=='object':
                from scipy.spatial.transform import Rotation
                pos=np.asarray(motion_row['object_root_position'][i],float)
                quat=Rotation.from_rotvec(motion_row['object_root_axis_angle'][i]).as_quat(scalar_first=True)
            else:
                pos=np.asarray(motion_row[f'robot_{side}_wrist_position'][i],float)
                quat=np.asarray(motion_row[f'robot_{side}_wrist_wxyz'][i],float)
            p=np.asarray(actual['position'],float);q=np.asarray(actual['orientation_wxyz'],float)
            if p.shape!=(3,) or q.shape!=(4,) or not np.isfinite(p).all() or not np.isfinite(q).all():
                raise ValueError('Invalid recorded actor pose')
            pe=float(np.abs(p-pos).max());qe=float(min(np.abs(q-quat).max(),np.abs(q+quat).max()))
            reported=np.array([actual['position_error_m'],actual['quaternion_error'],actual['joint_error_rad']],float)
            if not np.isfinite(reported).all() or np.any(reported<0) or np.max(reported)>1e-3 or max(pe,qe)>1e-3:
                raise ValueError('Per-frame actor readback exceeds the unchanged original 1e-3 gate')
            maximum['position_m']=max(maximum['position_m'],pe);maximum['quaternion_component']=max(maximum['quaternion_component'],qe)
            maximum['reported_joint_rad']=max(maximum['reported_joint_rad'],float(reported[2]))
        obj=record.get('object_link_fk',{})
        if obj.get('names')!=motion_row['object_body_names']:raise ValueError('Moving object links absent/misnamed')
        errors=np.asarray([obj['maximum_position_error_m'],obj['maximum_quaternion_error']],float)
        if not np.isfinite(errors).all() or np.any(errors<0) or np.max(errors)>1e-3:
            raise ValueError('Per-frame articulated object FK failed')
        maximum['object_link_m']=max(maximum['object_link_m'],float(errors[0]))
        maximum['object_link_quaternion']=max(maximum['object_link_quaternion'],float(errors[1]))
    return maximum


def full_decode_and_samples(video,count,fps,motion_row,qc):
    import cv2
    from PIL import Image,ImageDraw
    # Explicit strict ffmpeg decode as well as independently counted OpenCV frames.
    subprocess.run(['ffmpeg','-nostdin','-v','error','-xerror','-i',str(video),'-f','null','-'],
                   check=True,capture_output=True,timeout=300)
    selected=set(np.linspace(0,count-1,5).astype(int).tolist())
    angles=np.asarray(motion_row['object_articulation']);selected.update([int(angles.argmin()),int(angles.argmax())])
    for side in ('left','right'):
        names=motion_row[f'{side}_robot_frame_task_names'];tips=[i for i,n in enumerate(names) if 'tip' in n]
        errors=np.asarray(motion_row[f'robot_{side}_frame_task_errors'])
        if not tips or errors.shape[0]!=count:raise ValueError('Missing source hand quality traces')
        selected.add(int(errors[:,tips].max(axis=1).argmax()))
    qc.mkdir(parents=True,exist_ok=False);capture=cv2.VideoCapture(str(video))
    if not capture.isOpened():raise ValueError('Video not readable')
    actual_fps=capture.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(actual_fps) or abs(actual_fps-fps)>1e-5:raise ValueError('Video FPS differs')
    images=[];index=0
    try:
        while True:
            ok,bgr=capture.read()
            if not ok:break
            if index in selected:
                p=qc/f'frame_{index:06d}.jpg'
                if not cv2.imwrite(str(p),bgr):raise RuntimeError('Could not write selected frame')
                images.append({'source_frame':index,**ref(p)})
            index+=1
    finally:capture.release()
    if index!=count:raise ValueError('Decoded video frame count differs from complete source')
    tw,th,lh=480,360,28;canvas=Image.new('RGB',(tw*3,(th+lh)*((len(images)+2)//3)),(22,24,29));draw=ImageDraw.Draw(canvas)
    for i,item in enumerate(images):
        x,y=(i%3)*tw,(i//3)*(th+lh)
        draw.text((x+8,y+6),f'source frame {item["source_frame"]}',fill='white')
        with Image.open(item['path']) as frame:canvas.paste(frame.convert('RGB').resize((tw,th)),(x,y+lh))
    sheet=qc/'contact_sheet.jpg';canvas.save(sheet,quality=95)
    return {'status':'PASS_FULL_DECODE_NUMERIC_ONLY','decoded_frames':index,'fps':actual_fps,
            'strict_ffmpeg_decode':'PASS','images':images,'contact_sheet':ref(sheet),
            'selection_rule':'Five temporal samples, object articulation extrema, maximum per-hand fingertip task residual',
            'visual_review_complete':False}


def verify_replay(row,inputs,qc_dir):
    import pyarrow.parquet as pq
    output=inputs['output'];evidence=output/'replay_evidence.json';report=read(evidence)
    validate_report_header(report,row,inputs['motion'],inputs['plan'])
    for value in report['urdfs'].values():checked(value)
    if report['urdfs']['object']!=inputs['audit']['object_urdf']:raise ValueError('Replay used a different object URDF')
    video=output/'replay.mp4'
    if sha(video)!=report['video_sha256']:raise ValueError('Video changed from replay evidence')
    records=[json.loads(line) for line in (output/'frame_evidence.jsonl').read_text().splitlines()]
    motion=pq.ParquetFile(inputs['motion']).read().to_pylist()
    if len(motion)!=1:raise ValueError('Expected one original sequence')
    recorded=verify_recorded_frames(records,motion[0],report['source_frames'])
    tracks=load_motion_tracks(evidence)
    if (tracks.frame_count!=report['source_frames'] or tracks.fps!=30.
            or tracks.metadata['explicit_persona']!=row.get('explicit_persona',{})):
        raise ValueError('Accepted-motion loader identity/persona/clock readback differs')
    media=full_decode_and_samples(video,report['source_frames'],30.,motion[0],qc_dir)
    result={'status':'PASS_REPLAY_NUMERIC_VISUAL_PENDING','replay':ref(evidence),'video':ref(video),
            'frame_evidence':ref(output/'frame_evidence.jsonl'),'maximum_readback_errors':recorded,
            'source_bound_loader':'PASS','hand_fk_independent_recomputed':inputs['hand_fk_recomputed'],
            'object_fk_independent_recomputed':inputs['audit']['object_fk_readback'],
            'media':media,'physical_interaction_success':None,'primary_metric':'NOT_EVALUATED'}
    review=output/'visual_review.json'
    if review.exists():
        r=read(review)
        if r.get('status')=='PASS' and r.get('video_sha256')==report['video_sha256']:
            result.update(status='PASS_REPLAY_WITH_SCOPED_VISUAL_REVIEW',visual_review=ref(review))
    return result


def run_process(command,log,timeout):
    env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',
             OMNI_KIT_ACCEPT_EULA='YES',ISAACSIM_ACCEPT_EULA='Y')
    with log.open('x') as stream:
        process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        try:return process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGTERM)
            try:process.wait(timeout=10)
            except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait(timeout=10)
            raise


def run(args):
    if args.report.exists():raise FileExistsError('Use a fresh audit/report path; preserve earlier failures')
    plan=read(args.queue);manifest=checked(plan['manifest']);rows={r['sample_id']:r for r in validate_rows(read(manifest)['samples'])}
    jobs=plan['gpu_jobs']
    if len(jobs)>90 or len({j['sample_id'] for j in jobs})!=len(jobs):raise ValueError('Duplicate/oversized GPU queue')
    state={'status':'RUNNING' if args.execute else 'PLAN','queue':ref(args.queue),'manifest':ref(manifest),
        'started_utc':datetime.now(timezone.utc).isoformat(),'new_gpu_executions':0,'samples':[],
        'source_environment_reconstructed':False,'physical_interaction_evaluated':False,
        'primary_metric':{'name':'personalized_goal_state_task_success','status':'NOT_EVALUATED','value':None},'script':ref(__file__)}
    for job in jobs:
        sid=job['sample_id'];row=rows[sid];item={'sample_id':sid,'user_id':row['user_id'],'status':'NOT_ATTEMPTED'}
        state['samples'].append(item)
        try:
            inputs=validate_job(job,row,manifest);output=inputs['output']
            item.update(command=inputs['command'],frames=row['provenance']['timing']['frame_count'],source_preflight='PASS')
            if not output.exists() and args.execute and state['new_gpu_executions']<args.max_new:
                output.parent.mkdir(parents=True,exist_ok=True)
                lockpath=ROOT/'outputs/scale100/isaac_queue.lock';lockpath.parent.mkdir(parents=True,exist_ok=True)
                with lockpath.open('a') as lock:
                    item.update(status='WAITING_FOR_SHARED_GPU_LOCK',lock_wait_timeout_seconds=args.timeout_seconds)
                    save(args.report,state)
                    def waiting(elapsed):
                        item['lock_wait_seconds']=elapsed;save(args.report,state)
                    item['lock_wait_seconds']=acquire_gpu_lock(lock,args.timeout_seconds,waiting)
                    if output.exists():raise FileExistsError('Another worker created this attempt')
                    # Recheck source/plan/job under the actual shared execution lock.
                    inputs=validate_job(job,row,manifest)
                    log=output.parent/(output.name+'_arctic_queue.log');started=time.monotonic()
                    state['new_gpu_executions']+=1;item.update(status='RUNNING',log=str(log));save(args.report,state)
                    code=run_process(inputs['command'],log,args.timeout_seconds)
                    item.update(returncode=code,wall_seconds=time.monotonic()-started)
                    if code:raise RuntimeError('Isaac failed; retained output/log must not be overwritten')
            if output.exists():
                item.update(verify_replay(row,inputs,args.report.parent/(args.report.stem+'_qc')/sid.replace('/','__')))
            else:item['status']='READY_NOT_EXECUTED'
        except GPULockTimeout as exc:
            item.update(status='BLOCKED_SHARED_GPU_LOCK_TIMEOUT',error_type=type(exc).__name__,error=str(exc),
                        failure_kind='resource_contention_not_source_failure')
            state['status']='STOPPED_GPU_LOCK_TIMEOUT';save(args.report,state);return 2
        except Exception as exc:
            item.update(status='FAIL_RETAINED',error_type=type(exc).__name__,error=str(exc))
            state['status']='STOPPED_AFTER_FAILURE';save(args.report,state);return 1
        save(args.report,state);print(f'ARCTIC {sid}: {item["status"]}',flush=True)
    if sha(args.queue)!=state['queue']['sha256']:raise ValueError('Queue changed during audit/execution')
    state.update(status='BOUNDED_QUEUE_COMPLETE' if args.execute else 'PLAN_AUDIT_COMPLETE',
                 finished_utc=datetime.now(timezone.utc).isoformat(),counts=dict(Counter(x['status'] for x in state['samples'])))
    save(args.report,state);return 0


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--queue',type=Path,required=True)
    p.add_argument('--report',type=Path,required=True);p.add_argument('--execute',action='store_true')
    p.add_argument('--max-new',type=int,default=0);p.add_argument('--timeout-seconds',type=int,default=900)
    a=p.parse_args()
    if not 0<=a.max_new<=90 or not 30<=a.timeout_seconds<=3600:p.error('Bound max-new to0..90 and timeout to30..3600')
    return run(a)


if __name__=='__main__':raise SystemExit(main())
