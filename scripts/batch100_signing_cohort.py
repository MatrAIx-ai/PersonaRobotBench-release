#!/usr/bin/env python3
"""Plan or explicitly execute bounded signing cohorts through independent lanes.

No GPU work without --execute. Vision and Isaac workers have separate lane locks
on the existing validated GPU queue paths; CPU hand/IK does not acquire GPU locks.
Failed attempts are immutable; unknown/system failures stop all cohort workers.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from datetime import datetime,timezone
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import batch100_signing as one

ROOT=Path(__file__).resolve().parents[1]
ORDER=['prepare','scene-depth','body','finalize','hand','replay','humanoid','humanoid-inferred','neutral-render']
LANES={'vision':['prepare','scene-depth','body','finalize'],'cpu':['hand','humanoid','humanoid-inferred'],'isaac':['replay','neutral-render']}
PILOTS={'autsl':'reports/autsl_pilot10.json','wlasl':'reports/wlasl_pilot10_isaac.json'}
FIRST={'autsl':['signer0_sample515','signer2_sample387'],'wlasl':['17712','17710']}
GOOD={'PASS_STAGE_ONLY','PARTIAL_MODEL_INFERRED_COMPLETION'}

def utc():return datetime.now(timezone.utc).isoformat()
def fresh(p,value):one.fresh_json(p,value)
def checked(ref):return one.checked(ref)
def read(p):return json.loads(Path(p).read_text())

@contextmanager
def lock(path, blocking=False):
    """Nonblocking advisory lock; release on process exit, never delete lockfile."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+') as handle:
        try:fcntl.flock(handle,fcntl.LOCK_EX if blocking else fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:yield False;return
        try:yield True
        finally:fcntl.flock(handle,fcntl.LOCK_UN)

@contextmanager
def stage_gpu_lock(stage, lockroot=None, blocking=True):
    """Only an actual GPU subprocess owns a global queue lock; never idle/adopt."""
    lane='vision' if stage in ('scene-depth','body','finalize') else 'isaac' if stage in ('replay','neutral-render') else None
    if lane is None:
        yield True
    else:
        with lock((lockroot or ROOT/'outputs/scale100')/f'{lane}_queue.lock',blocking=blocking) as acquired:
            yield acquired


def run_subprocess(command,cwd,env,stream,timeout,terminate_grace=10):
    """Bound a process group, including its children; timeout never resumes work."""
    if timeout<=0:raise ValueError('Positive stage timeout required')
    process=subprocess.Popen(command,cwd=cwd,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    try:
        return process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:os.killpg(process.pid,signal.SIGTERM)
        except ProcessLookupError:pass
        try:process.wait(timeout=terminate_grace)
        except subprocess.TimeoutExpired:pass
        # Even if the parent exited on TERM, its child may have ignored TERM.
        try:os.killpg(process.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        process.wait()
        raise TimeoutError(f'Stage exceeded {timeout}s; process group terminated')
    except BaseException:
        try:os.killpg(process.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        process.wait()
        raise

def plan_cohort(output,datasets,attempt,allow_inferred=False,root=ROOT):
    if output.exists():raise FileExistsError('Preserve existing plan')
    if not re.fullmatch(r'attempt[0-9]{2,}',attempt):raise ValueError('Use attemptNN')
    rows=[];manifests=[];exclusions={}
    for ds in datasets:
        manifest=root/'manifests'/f'{ds}.json';data=read(manifest);pilot=root/PILOTS[ds]
        originals=read(pilot)['samples'];old={r['sample_id'] for r in originals}
        if len(old)!=10:raise ValueError('Require exact old10 exclusion list')
        first=set(FIRST[ds]);exclude=old|first
        samples=data['samples']
        if len(samples)!=100 or len({s['sample_id'] for s in samples})!=100:raise ValueError('Require frozen100 unique source rows')
        if not exclude<={s['sample_id'] for s in samples} or len(exclude)!=12:raise ValueError('Old10/new2 exclusions mismatch')
        exclusions[ds]={'old10':sorted(old),'reviewed_new2':sorted(first),'pilot_report':one.artifact(pilot)}
        manifests.append(one.artifact(manifest))
        for sample in samples:
            if sample['sample_id'] in exclude:continue
            _,verified,source=one.selected_sample(ds,sample['sample_id'])
            rows.append({'dataset':ds,'sample_id':verified['sample_id'],'user_id':verified['user_id'],
                'semantic_action':verified['action'],'explicit_persona':verified.get('explicit_persona',{}),
                'condition':verified.get('condition',{}),'attempt':attempt,'source_video':one.artifact(source),
                'source_frame_count':one.probe_source(source)['frame_count_from_header_not_full_decode'],
                'paths':{k:str(v) for k,v in one.sample_paths(ds,verified['sample_id'],attempt).items()},
                'offscreen_upper_policy':'explicit_model_inference' if allow_inferred else 'reject'})
    result={'schema':'bounded_signing_cohort_v1','status':'PLAN_ONLY','created_utc':utc(),'datasets':datasets,'samples':rows,
        'sample_count':len(rows),'counts_by_dataset':{ds:sum(s['dataset']==ds for s in rows) for ds in datasets},
        'source_manifests':manifests,'excluded_completed_samples':exclusions,'stage_driver':one.artifact(one.__file__),
        'cohort_driver':one.artifact(__file__),'execution_authorized_by_this_plan':False,
        'stages':ORDER,'lanes':LANES,'physics_task_success':'NOT_EVALUATED','scene_geometry_generated':False,
        'limitations':['GPU execution requires explicit --execute; plan alone does not run any model.',
          'Only each actual GPU subprocess owns its existing vision_queue.lock or isaac_queue.lock; adoption, CPU preparation and idle watch do not hold a global GPU lock. Cohort-local worker locks prevent duplicates. Root validated one vision plus one Isaac concurrently.',
          'Strict offscreen failure stays on disk. Optional model-inferred rerun is separate and remains PARTIAL, with unchanged 20mm/0.2rad fit gates.',
          'No automatic semantic correctness, source room, foreground mask, contact, balance or visual-review PASS.',
          'Existing artifacts are reused only with their successful original invocation, exact output/log hashes and source identity binding; unrecorded outputs remain blocked.']}
    fresh(output,result);return result

def state_paths(state,row,stage):
    base=state/row['dataset']/row['sample_id'];return base/f'{stage}.json',base/f'{stage}.claim.json',base/f'{stage}.log'

def records_for(state,row):
    result={}
    for stage in ORDER:
        path,claim,_=state_paths(state,row,stage)
        if path.exists():
            record=read(path)
            if record['status'] in GOOD and record.get('output_report'):checked(record['output_report'])
            result[stage]=record
        elif claim.exists():
            c=read(claim)
            try:os.kill(c['pid'],0)
            except ProcessLookupError:raise RuntimeError(f'Interrupted stage claim retained; manual audit required: {claim}')
            result[stage]={'status':'RUNNING'}
    return result

def ready_stage(records,lane,allow_inferred):
    """Pure dependency decision, with failed strict fitting retained separately."""
    for stage in LANES[lane]:
        if stage in records:continue
        if stage=='prepare':return stage
        if stage=='humanoid-inferred':
            strict=records.get('humanoid',{})
            if allow_inferred and strict.get('failure_kind')=='OFFSCREEN_UPPER_TARGET':return stage
            continue
        if stage=='neutral-render':
            fit=records.get('humanoid',{})
            inferred=records.get('humanoid-inferred',{})
            if fit.get('status') in GOOD or inferred.get('status') in GOOD:return stage
            continue
        dep={'scene-depth':'prepare','body':'scene-depth','finalize':'body','hand':'finalize','replay':'hand','humanoid':'replay'}[stage]
        if records.get(dep,{}).get('status') in GOOD:return stage
    return None

def failure_kind(stage,result,log):
    if stage in ('humanoid','humanoid-inferred') and result.get('target_fit_gate',{}).get('passed') is False:return 'SOURCE_TARGET_FIT_FAILED'
    if stage=='humanoid' and 'Upper limb target outside image; cannot use this bounded full-clip route' in log:return 'OFFSCREEN_UPPER_TARGET'
    # Only explicit per-source observations are recoverable. Unknown errors,
    # invalid hashes, NaNs, missing dependencies and OOM stop the whole cohort.
    if stage=='body' and 'No reliable person detection in frame' in log:return 'SOURCE_PERSON_NOT_DETECTED'
    if stage=='body' and 'Person track discontinuity in frame' in log:return 'SOURCE_PERSON_TRACK_DISCONTINUITY'
    return 'SYSTEM_OR_UNCLASSIFIED_FAILURE'

def stage_spec(row,stage,records):
    paths={k:Path(v) for k,v in row['paths'].items()};ds=row['dataset'];sid=row['sample_id']
    if stage=='humanoid-inferred':
        config_path=paths['humanoid'].parent/'humanoid_inferred_config02.json'
        config=read(paths['humanoid_config']);config['offscreen_upper_target_policy']='explicit_model_inference'
        if config.get('wrist_position_gate_m')!=.02 or config.get('wrist_rotation_gate_rad')!=.2:raise ValueError('Never relax fit gates')
        fresh(config_path,config)
        target=paths['humanoid'].parent/'humanoid_inferred02'
        command=[str(ROOT/'.venv-direct3d/bin/python'),str(ROOT/'scripts/humanoid_source_retarget.py'),'--config',str(config_path),'--output',str(target)]
        return command,target/'retarget_evidence.json',target,None
    if stage=='neutral-render' and records.get('humanoid-inferred',{}).get('status') in GOOD:
        fit=checked(records['humanoid-inferred']['output_report']);target=paths['neutral-render'].parent/'humanoid_inferred02_neutral'
        command=[str(ROOT/'.venv-isaac6-v2d/bin/python'),str(ROOT/'scripts/render_humanoid_motion_only.py'),'--humanoid-evidence',str(fit),'--output',str(target)]
        return command,target/'render_evidence.json',target,None
    python=ROOT/('.venv-direct3d' if stage in ('hand','replay','humanoid') else '.venv-scene-tools')/'bin/python'
    command=[str(python),str(ROOT/'scripts/batch100_signing.py'),'--dataset',ds,'--sample',sid,'--attempt',row['attempt'],'--stage',stage]
    target=paths['source'] if stage=='prepare' else paths[stage]
    filename={'prepare':'selected_cameras_1.json','replay':'replay_evidence.json','humanoid':'retarget_evidence.json','neutral-render':'render_evidence.json'}.get(stage,'result.json')
    return command,target/filename,target,paths['logs']/f'{stage}_invocation.json'

def validate_output(stage,result,row,invocation):
    if stage not in ('prepare','finalize'):
        identity=(result.get('sample_id'),str(result.get('user_id')),result.get('semantic_action',result.get('action')))
        if identity!=(row['sample_id'],str(row['user_id']),row['semantic_action']):raise ValueError('Stage output identity differs')
    if invocation is not None:
        record=read(invocation)
        if record.get('status')!='PASS_STAGE_ONLY' or record.get('sample_id')!=row['sample_id'] or record.get('stage')!=stage:raise ValueError('Stage driver did not pass for this sample/stage')
        checked(record['output_report']);checked(record['log'])
    if stage=='finalize':
        body=Path(row['paths']['body'])/'result.json'
        if result.get('source_result_sha256')!=one.sha256(body):raise ValueError('Final MHR source body changed')
    if stage in ('humanoid','humanoid-inferred'):
        if result.get('target_fit_gate',{}).get('passed') is not True:raise ValueError('Humanoid target-fit gate failed')
        if stage=='humanoid-inferred':
            # Generic report status only describes endpoint fitting. Overall
            # source observability remains PARTIAL in this queue's own record.
            if result['status'] not in ('PASS_KINEMATIC_TARGET_FIT','PARTIAL_MODEL_INFERRED_COMPLETION'):
                raise ValueError('Inferred endpoint fit did not pass')
            if not result.get('config'):raise ValueError('Inferred fit requires explicit bound inference config')
            config=read(checked(result['config']))
            if (config.get('offscreen_upper_target_policy')!='explicit_model_inference'
                    or config.get('wrist_position_gate_m')!=.02 or config.get('wrist_rotation_gate_rad')!=.2):
                raise ValueError('Inferred fit requires explicit unchanged config gates')
            diag=result.get('diagnostics',{})
            if (diag.get('offscreen_upper_policy')!='explicit model-inferred target; not image-observed'
                    or not diag.get('upper_limb_frames_with_offscreen_inference')):
                raise ValueError('Inferred fit must disclose actual offscreen targets')
    if stage=='neutral-render':
        if result.get('status') not in ('PASS_PENDING_VISUAL_INSPECTION','PASS'):raise ValueError('Render failed')
        if (not result.get('full_source_sequence_rendered') or result['frames_written']!=result['source_frames']):raise ValueError('Not a full source render')
    if stage=='replay':
        if result.get('status')!='PASS' or not result.get('full_sequence_replayed') or result['frames_written']!=result['source_frames']:raise ValueError('Incomplete hand replay')

def adopt_existing_success(state,row,stage):
    """Reuse only a real same-stage success invocation, never naked output files."""
    invocation=Path(row['paths']['logs'])/f'{stage}_invocation.json'
    if not invocation.exists():return False
    previous=read(invocation)
    if previous.get('status')!='PASS_STAGE_ONLY':return False
    report=checked(previous['output_report']);checked(previous['log'])
    paths={k:Path(v) for k,v in row['paths'].items()}
    target=paths['source'] if stage=='prepare' else paths[stage]
    name={'prepare':'selected_cameras_1.json','replay':'replay_evidence.json','humanoid':'retarget_evidence.json','neutral-render':'render_evidence.json'}.get(stage,'result.json')
    if report!=(target/name).resolve():raise ValueError('Existing invocation belongs to other output directory')
    _,sample,_=one.selected_sample(row['dataset'],row['sample_id'])
    descriptor=read(paths['source']/'selected_cameras_1.json')
    if descriptor['source_sample']!=sample:raise ValueError('Existing stage released persona/identity row differs')
    if descriptor['views'][0]['video_sha256']!=row['source_video']['sha256']:raise ValueError('Existing stage source video differs')
    checked({'path':descriptor['source_manifest'],'sha256':descriptor['source_manifest_sha256']})
    validate_output(stage,read(report),row,invocation)
    record_path,_,_=state_paths(state,row,stage)
    fresh(record_path,{'status':'PASS_STAGE_ONLY','stage':stage,'dataset':row['dataset'],'sample_id':row['sample_id'],
        'user_id':row['user_id'],'semantic_action':row['semantic_action'],'source_video':row['source_video'],
        'output_report':one.artifact(report),'reused_original_invocation':one.artifact(invocation),
        'reuse_scope':'verified original successful stage; no inference rerun','original_stage_driver_sha256':previous['script']['sha256'],
        'visual_review':'PENDING' if stage in ('replay','neutral-render') else 'NOT_APPLICABLE','primary_metric':'NOT_EVALUATED'})
    return True

def execute_one(plan,plan_path,state,row,stage,records,stage_timeout=3600):
    record_path,claim,log=state_paths(state,row,stage);claim.parent.mkdir(parents=True,exist_ok=True)
    try:fresh(claim,{'pid':os.getpid(),'started_utc':utc(),'stage':stage,'plan':one.artifact(plan_path)})
    except FileExistsError:return False
    started=time.monotonic();returncode=None;output=None;kind=None
    try:
        for ref in plan['source_manifests']:checked(ref)
        checked(plan['stage_driver']);checked(plan['cohort_driver']);checked(row['source_video'])
        if stage not in ('humanoid-inferred',) and adopt_existing_success(state,row,stage):
            print(json.dumps({'sample':row['sample_id'],'stage':stage,'status':'REUSED_VERIFIED_ORIGINAL_STAGE'}),flush=True)
            return True
        command,output,target,invocation=stage_spec(row,stage,records)
        if target.exists():raise FileExistsError(f'Untracked existing stage preserved: {target}')
        env=os.environ.copy();env.update(OMP_NUM_THREADS='4',OMNI_KIT_ACCEPT_EULA='YES')
        with stage_gpu_lock(stage) as acquired:
            if not acquired:raise RuntimeError('Global GPU stage lock unavailable')
            with log.open('x') as stream:
                returncode=run_subprocess(command,ROOT,env,stream,stage_timeout)
        result=read(output) if output.exists() else {}
        if returncode!=0:raise RuntimeError('Stage process returned nonzero')
        validate_output(stage,result,row,invocation)
        status='PARTIAL_MODEL_INFERRED_COMPLETION' if stage=='humanoid-inferred' else 'PASS_STAGE_ONLY'
    except Exception as error:
        result=read(output) if output is not None and output.is_file() else {}
        text=log.read_text(errors='replace') if log.exists() else ''
        # Child driver logs the underlying model exception in its own stage log.
        child=Path(row['paths']['logs'])/f'{stage}.log'
        if child.exists():text+='\n'+child.read_text(errors='replace')
        kind=failure_kind(stage,result,text);status='FAIL';error_message=f'{type(error).__name__}: {error}'
    record={'status':status,'stage':stage,'dataset':row['dataset'],'sample_id':row['sample_id'],'user_id':row['user_id'],
        'semantic_action':row['semantic_action'],'plan':one.artifact(plan_path),'source_video':row['source_video'],
        'returncode':returncode,'stage_timeout_seconds':stage_timeout,'wall_seconds':time.monotonic()-started,'finished_utc':utc(),
        'output_report':one.artifact(output) if output is not None and output.is_file() else None,
        'log':one.artifact(log) if log.exists() else None,'failure_kind':kind,
        'visual_review':'PENDING' if stage in ('replay','neutral-render') else 'NOT_APPLICABLE','primary_metric':'NOT_EVALUATED'}
    if status=='FAIL':record['error']=error_message
    fresh(record_path,record)
    if kind=='SYSTEM_OR_UNCLASSIFIED_FAILURE':
        stop=state/'STOP_SYSTEM_FAILURE.json'
        try:fresh(stop,{'record':one.artifact(record_path),'status':'STOPPED_REQUIRES_REVIEW','created_utc':utc()})
        except FileExistsError:pass
    print(json.dumps({'sample':row['sample_id'],'stage':stage,'status':status,'failure_kind':kind}),flush=True)
    return True

def execute(plan_path,state,lane,max_actions,watch,idle_timeout,stage_timeout=3600):
    plan=read(plan_path)
    if plan['schema']!='bounded_signing_cohort_v1' or plan['sample_count']>176:raise ValueError('Invalid bounded plan')
    state.mkdir(parents=True,exist_ok=True)
    binding=state/'plan_binding.json';ref=one.artifact(plan_path)
    if binding.exists():
        if read(binding)!=ref:raise ValueError('State belongs to another plan')
    else:
        try:fresh(binding,ref)
        except FileExistsError:
            if read(binding)!=ref:raise ValueError('Concurrent different plan')
    completed=0;last=time.monotonic()
    lane_lock=state/f'{lane}_worker.lock'
    with lock(lane_lock) as acquired:
        if not acquired:raise RuntimeError(f'{lane} worker already running')
        while completed<max_actions:
            if (state/'STOP_SYSTEM_FAILURE.json').exists():raise RuntimeError('Cohort stopped after system/unknown failure; inspect retained evidence')
            candidate=None
            for row in plan['samples']:
                records=records_for(state,row);stage=ready_stage(records,lane,row['offscreen_upper_policy']=='explicit_model_inference')
                if stage:candidate=(row,stage,records);break
            did=False
            if candidate:
                did=execute_one(plan,plan_path,state,*candidate,stage_timeout=stage_timeout)
            if did:completed+=1;last=time.monotonic();continue
            if not watch or time.monotonic()-last>=idle_timeout:break
            time.sleep(2)
    return completed

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True);p.add_argument('--dataset',action='append',choices=['autsl','wlasl'])
    p.add_argument('--attempt',default='attempt01');p.add_argument('--allow-explicit-model-inference',action='store_true')
    p.add_argument('--execute',action='store_true');p.add_argument('--lane',choices=LANES);p.add_argument('--state',type=Path)
    p.add_argument('--stage-timeout-seconds',type=int,default=3600);p.add_argument('--max-actions',type=int,default=1);p.add_argument('--watch',action='store_true');p.add_argument('--idle-timeout-seconds',type=int,default=600)
    a=p.parse_args()
    if a.execute:
        if not a.lane or not a.state or not 1<=a.max_actions<=2000 or a.stage_timeout_seconds<=0:p.error('Execution requires --lane, --state and bounded positive --max-actions')
        print(json.dumps({'actions_executed':execute(a.plan.resolve(),a.state.resolve(),a.lane,a.max_actions,a.watch,a.idle_timeout_seconds,a.stage_timeout_seconds)}))
    else:
        result=plan_cohort(a.plan.resolve(),a.dataset or ['autsl','wlasl'],a.attempt,a.allow_explicit_model_inference)
        print(json.dumps({'status':'PLAN_ONLY','samples':result['sample_count'],'path':str(a.plan)}))
if __name__=='__main__':main()
