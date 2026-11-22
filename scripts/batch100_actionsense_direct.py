#!/usr/bin/env python3
"""Plan98 remaining AS native/C01 clips; explicitly run isolated staged workers.

Released63-segment sensor motions drive hands and humanoid in the original
native world. C01epochs preserve the selected source interval; RGB inference
and camera registration are unnecessary for this neutral motion route.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import time
from batch100_signing import artifact,checked,fresh_json as fresh
from batch100_signing_cohort import lock,stage_gpu_lock,run_subprocess
from actionsense_exo_batch100 import validate_acquisition
from actionsense_direct_native_quality import quality_summary

ROOT=Path(__file__).resolve().parents[1]
FIRST={'S00_split2_label002','S02_split2_label002'}
STAGES=['native-fit','prepare-hands','replay','humanoid','neutral-render']
LANES={'cpu':['native-fit','prepare-hands','humanoid'],'isaac':['replay','neutral-render']}
DEPENDENCIES=dict(zip(STAGES[1:],STAGES[:-1]));GOOD='PASS_TECHNICAL_STAGE_ONLY'
SCRIPTS=['actionsense_direct_native','actionsense_native_camera','actionsense_repair_motion',
    'replay_actionsense_direct_native_isaac6','actionsense_direct_native_humanoid',
    'actionsense_native_humanoid','actionsense_native_humanoid_continuity','humanoid_source_retarget',
    'render_actionsense_direct_native','render_humanoid_motion_only','batch100_signing_cohort','actionsense_direct_native_quality','batch100_actionsense_direct']

def read(p):return json.loads(Path(p).read_text())
def utc():return datetime.now(timezone.utc).isoformat()

def paths_for(sid):
    source=ROOT/'data/v2d/actionsense100'/sid/'exo_attempt01'
    native=ROOT/'data/processed/actionsense_direct_native'/sid/'batch100_attempt01'
    prepared=ROOT/'data/processed/actionsense_direct_native'/sid/'batch100_isaac_preparation01'
    return {'source':source,
        'native-fit':native,'prepare-hands':prepared,'replay':ROOT/'data/isaac/actionsense_direct_native'/sid/'batch100_attempt01',
        'humanoid':ROOT/'data/processed/actionsense_direct_native_humanoid'/sid/'batch100_attempt01',
        'neutral-render':ROOT/'data/isaac/actionsense_direct_native_humanoid'/sid/'batch100_attempt01',
        'config':ROOT/'outputs/actionsense_direct_native/batch100'/f'{sid}_config01.json'}

def make_plan(path):
    if path.exists():raise FileExistsError('Previous plan retained')
    manifest=ROOT/'manifests/actionsense.json';samples=read(manifest)['samples']
    if len(samples)!=100 or len({s['sample_id'] for s in samples})!=100 or not FIRST<={s['sample_id'] for s in samples}:raise ValueError('Need the exact100unique source cohort')
    rows=[]
    for sample in samples:
        sid=sample['sample_id']
        if sid in FIRST:continue
        paths=paths_for(sid);input_evidence=paths['source']/'input_evidence.json'
        source=validate_acquisition(input_evidence,manifest,sample)
        native_ref=source['native_clock_alignment']['native_extraction'];native=read(checked(native_ref))
        if any(native[k]!=sample[k] for k in ('sample_id','user_id','action')):raise ValueError('Native/exo identity differs')
        view=source['views'][0]
        rows.append({'sample_id':sid,'user_id':sample['user_id'],'semantic_action':sample['action'],
            'explicit_persona':sample.get('explicit_persona',{}),'temporary_condition':sample.get('condition',{}),
            'source_descriptor':artifact(paths['source']/'selected_cameras_1.json'),'source_input_evidence':artifact(input_evidence),
            'source_video':{'path':view['video_file'],'sha256':view['video_sha256']},
            'native_extraction':native_ref,'native_motion':source['native_clock_alignment']['native_npz'],
            'source_frames':source['frame_count'],'source_fps':source['source_fps'],
            'source_frame_range_half_open':view['source_frame_range_half_open'],'timestamp_clock':'unix_epoch',
            'paths':{k:str(v) for k,v in paths.items()},'source_environment_status':'NOT_PROCESSED','task_object_status':'NOT_RECONSTRUCTED'})
    report={'schema':'actionsense_direct_native_cohort_v1','status':'PLAN_ONLY','created_utc':utc(),'manifest':artifact(manifest),
        'excluded_reviewed_first2':sorted(FIRST),'first2_camera_route_evidence':artifact(ROOT/'reports/actionsense_native_humanoid_first2.json'),
        'direct_equivalence':artifact(ROOT/'outputs/actionsense_direct_native/first2_equivalence01.json'),
        'samples':rows,'sample_count':len(rows),'total_camera_frames':sum(s['source_frames'] for s in rows),
        'scripts':{name:artifact(ROOT/'scripts'/f'{name}.py') for name in SCRIPTS},'stages':STAGES,'lanes':LANES,
        'fit_gates':{'wrist_position_m':.02,'wrist_rotation_rad':.2,'engineering_joint_speed_cap_rad_s':6.,'all_source_frames_converged':True},
        'overall_source_status':'PARTIAL_NATIVE_SENSOR_DERIVED_ROBOT_HANDS','primary_metric':'NOT_EVALUATED',
        'finger_fidelity_status':'PARTIAL_NATIVE_FINGER_FIDELITY_UNVALIDATED',
        'gpu_launched_by_plan':False,'no_paid_api':True,
        'limitations':['Every source row remains subject/action/epoch/hash bound; original native sensor world retained without scaling.',
            'No MoGe/SAM inference or camera registration is used. Native origins approximate anatomy; raw sensor anomalies remain disclosed.',
            'Each stage retains native finger direction IK error and regularization deviation. Wrist target fit and smoothness cannot upgrade finger fidelity to PASS.',
            'Only actual GPU subprocesses own the shared vision/Isaac queue lock. Worker/idle and CPU stages do not reserve the GPU.',
            'An explicit6rad/s engineering bound is additional to manufacturer limits and does not certify dynamics or hardware safety.',
            'Native hand/IK failures keep evidence and block dependent stages for that source; unknown/system errors stop allAS workers.',
            'Actual actor identity and source/render appearance still require per-clip visual review; numerical fitting is not a visual identity check.',
            'Neutral fullbody motion is not a completed source scene. Foreground masks, environment geometry/completion and task objects are separate unprocessed work.']}
    fresh(path,report);return report

def state_path(state,row,stage,suffix='json'):return state/row['sample_id']/f'{stage}.{suffix}'

def load_records(state,row):
    records={}
    for stage in STAGES:
        record=state_path(state,row,stage);claim=state_path(state,row,stage,'claim.json')
        if record.exists():
            value=read(record)
            if value['status']==GOOD:checked(value['output_report'])
            records[stage]=value
        elif claim.exists():
            try:os.kill(read(claim)['pid'],0)
            except ProcessLookupError:raise RuntimeError(f'Interrupted stage retained; manual review required: {claim}')
            records[stage]={'status':'RUNNING'}
    return records

def ready(records,lane):
    for stage in LANES[lane]:
        if stage in records:continue
        if stage not in DEPENDENCIES or records.get(DEPENDENCIES[stage],{}).get('status')==GOOD:return stage
    return None

def command(row,stage):
    p={k:Path(v) for k,v in row['paths'].items()};overlay=None
    if stage=='native-fit':env,script,args='.venv-direct3d','actionsense_direct_native',['--source',p['source'],'--native-evidence',checked(row['native_extraction']),'--output',p[stage]]
    elif stage=='prepare-hands':env,script,args='.venv-direct3d','replay_actionsense_direct_native_isaac6',['--native-evidence',p['native-fit']/'native_evidence.json','--prepare-only','--output',p[stage]]
    elif stage=='replay':env,script,args='.venv-isaac6-v2d','replay_actionsense_direct_native_isaac6',['--prepared',p['prepare-hands']/'preparation.json','--output',p[stage]]
    elif stage=='humanoid':
        from actionsense_direct_native_humanoid import make_config
        make_config(p['replay']/'replay_evidence.json',p['native-fit']/'native_evidence.json',p['config'])
        env,script,args='.venv-direct3d','actionsense_direct_native_humanoid',['--config',p['config'],'--output',p[stage]]
    elif stage=='neutral-render':env,script,args='.venv-isaac6-v2d','render_actionsense_direct_native',['--humanoid-evidence',p['humanoid']/'retarget_evidence.json','--output',p[stage]]
    else:raise ValueError('Unknown stage')
    report=p[stage]/{'native-fit':'native_evidence.json','prepare-hands':'preparation.json','replay':'replay_evidence.json','humanoid':'retarget_evidence.json','neutral-render':'render_evidence.json'}[stage]
    return [str(ROOT/env/'bin/python'),str(ROOT/'scripts'/f'{script}.py'),*map(str,args)],report,overlay

def validate(stage,report,row):
    identity=(report.get('sample_id'),report.get('user_id'),report.get('semantic_action',report.get('action')))
    if identity!=(row['sample_id'],row['user_id'],row['semantic_action']):raise ValueError('Output sample/user/action mismatch')
    count=report.get('source_frames',report.get('frame_count',report.get('frames')))
    if isinstance(count,list):count=len(count)
    if count!=row['source_frames']:raise ValueError('Output frame coverage differs from complete C01 interval')
    expected={'native-fit':'PARTIAL_NATIVE_SENSOR_DERIVED_ROBOT_HANDS',
        'prepare-hands':'PASS_CPU_DIRECT_NATIVE_HAND_PREPARATION','replay':'PASS','humanoid':'PASS_KINEMATIC_TARGET_FIT','neutral-render':'PASS_PENDING_VISUAL_INSPECTION'}
    if report.get('status')!=expected[stage]:raise ValueError('Expected explicit stage-only technical result')
    if stage=='native-fit':
        if report.get('coordinate_frame')!='released_native_sensor_world' or report.get('camera_registration_performed') is not False:raise ValueError('Native frame or camera claims changed')
        if any(report['hands'][s]['status']!='DERIVED_ROBOT_DIAGNOSTIC' for s in ('left','right')):raise ValueError('Native hand fitting failed')
    if stage=='humanoid':
        if not report['target_fit_gate']['passed'] or report['diagnostics']['converged_frames']!=row['source_frames']:raise ValueError('Humanoid target fit failed')
        d=report['diagnostics']['engineering_joint_speed_constraints']
        if d['predeclared_cap_rad_s']!=6. or d['violating_interval_joint_count']:raise ValueError('Engineering speed bound failed')
    if stage in ('replay','neutral-render'):
        full='full_sequence_replayed' if stage=='replay' else 'full_source_sequence_rendered'
        if not report.get(full) or report['frames_written']!=row['source_frames']:raise ValueError('Preview is not a full source replay')

def classify(stage,result,text):
    if stage=='prepare-hands' and 'ValueError: Capture epoch/CFR disagreement exceeds the unchanged 1ms limit' in text:return 'SOURCE_NON_CFR_CLOCK'
    if stage=='native-fit' and 'ValueError: Expected unit native wxyz orientations' in text:return 'SOURCE_NATIVE_NONUNIT_ORIENTATION'
    if stage=='native-fit' and result.get('status')=='FAIL_NATIVE_HAND_DIAGNOSTIC' and any(v.get('status')=='FAIL_HAND_DIAGNOSTIC' for v in result.get('hands',{}).values()):return 'SOURCE_HAND_FIT_FAILED'
    if stage=='humanoid' and result.get('target_fit_gate',{}).get('passed') is False:return 'SOURCE_HUMANOID_FIT_FAILED'
    return 'SYSTEM_OR_UNCLASSIFIED_FAILURE'

def perform(plan,plan_path,state,row,stage,timeout):
    claim=state_path(state,row,stage,'claim.json');fresh(claim,{'pid':os.getpid(),'created_utc':utc(),'plan':artifact(plan_path)})
    output=None;returncode=None;started=time.monotonic();log=state_path(state,row,stage,'log')
    try:
        checked(plan['manifest'])
        for ref in plan['scripts'].values():checked(ref)
        for name in ('source_descriptor','source_video','native_extraction','native_motion'):checked(row[name])
        target=Path(row['paths'][stage])
        if target.exists():raise FileExistsError(f'Untracked previous attempt preserved: {target}')
        argv,output,overlay=command(row,stage);env=os.environ.copy();env.update(OMP_NUM_THREADS='4',OMNI_KIT_ACCEPT_EULA='YES')
        if overlay:env['PYTHONPATH']=str(ROOT/overlay)
        with stage_gpu_lock(stage) as acquired:
            if not acquired:raise RuntimeError('GPU queue lock unavailable')
            with log.open('x') as stream:returncode=run_subprocess(argv,ROOT,env,stream,timeout)
        result=read(output) if output.exists() else {}
        if returncode!=0:raise RuntimeError('Stage process returned nonzero')
        validate(stage,result,row);status=GOOD;kind=None
    except Exception as error:
        result=read(output) if output is not None and output.exists() else {}
        kind=classify(stage,result,log.read_text(errors='replace') if log.exists() else '')
        status='FAIL';error_message=f'{type(error).__name__}: {error}'
    native_path=Path(row['paths']['native-fit'])/'native_evidence.json'
    source_quality=quality_summary(native_path) if native_path.exists() else None
    record={'status':status,'stage':stage,'sample_id':row['sample_id'],'user_id':row['user_id'],'semantic_action':row['semantic_action'],
        'source_descriptor':row['source_descriptor'],'native_extraction':row['native_extraction'],'plan':artifact(plan_path),
        'output_report':artifact(output) if output is not None and output.exists() else None,'returncode':returncode,
        'log':artifact(log) if log.exists() else None,'failure_kind':kind,'wall_seconds_including_queue_wait':time.monotonic()-started,
        'stage_timeout_seconds':timeout,'source_overall_status':'PARTIAL_NATIVE_SENSOR_DERIVED_ROBOT_HANDS',
        'native_source_quality':source_quality,
        'visual_review':'PENDING' if stage in ('replay','neutral-render') else 'NOT_APPLICABLE','primary_metric':'NOT_EVALUATED'}
    if status=='FAIL':record['error']=error_message
    record_path=state_path(state,row,stage);fresh(record_path,record)
    if kind=='SYSTEM_OR_UNCLASSIFIED_FAILURE':
        try:fresh(state/'STOP_SYSTEM_FAILURE.json',{'status':'STOPPED_REQUIRES_REVIEW','record':artifact(record_path)})
        except FileExistsError:pass
    print(json.dumps({'sample_id':row['sample_id'],'stage':stage,'status':status,'failure_kind':kind}),flush=True)

def execute(plan_path,state,lane,maximum,watch,idle_timeout,stage_timeout):
    plan=read(plan_path)
    if plan['schema']!='actionsense_direct_native_cohort_v1' or plan['sample_count']!=98:raise ValueError('Require frozen remaining98 plan')
    state.mkdir(parents=True,exist_ok=True);binding=state/'plan_binding.json';ref=artifact(plan_path)
    if binding.exists():
        if read(binding)!=ref:raise ValueError('State belongs to another plan')
    else:
        try:fresh(binding,ref)
        except FileExistsError:
            if read(binding)!=ref:raise ValueError('Concurrent incompatible plan')
    count=0;last=time.monotonic()
    with lock(state/f'{lane}_worker.lock') as acquired:
        if not acquired:raise RuntimeError('Duplicate cohort lane worker')
        while count<maximum:
            if (state/'STOP_SYSTEM_FAILURE.json').exists():raise RuntimeError('System failure retained; all AS workers stopped for inspection')
            candidate=None
            for row in plan['samples']:
                stage=ready(load_records(state,row),lane)
                if stage:candidate=(row,stage);break
            if candidate:perform(plan,plan_path,state,*candidate,stage_timeout);count+=1;last=time.monotonic();continue
            if not watch or time.monotonic()-last>=idle_timeout:break
            time.sleep(2)
    return count

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True);p.add_argument('--execute',action='store_true')
    p.add_argument('--lane',choices=LANES);p.add_argument('--state',type=Path);p.add_argument('--max-actions',type=int,default=1)
    p.add_argument('--watch',action='store_true');p.add_argument('--idle-timeout-seconds',type=int,default=1800);p.add_argument('--stage-timeout-seconds',type=int,default=3600)
    a=p.parse_args()
    if a.execute:
        if not a.lane or not a.state or not 1<=a.max_actions<=1000 or a.stage_timeout_seconds<=0:p.error('Require explicit lane/state, bounded positive action count and timeout')
        print(execute(a.plan.resolve(),a.state.resolve(),a.lane,a.max_actions,a.watch,a.idle_timeout_seconds,a.stage_timeout_seconds))
    else:
        result=make_plan(a.plan.resolve());print(json.dumps({'status':result['status'],'samples':result['sample_count'],'source_frames':result['total_camera_frames']}))
if __name__=='__main__':main()
