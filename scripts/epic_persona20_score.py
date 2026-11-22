"""Read-only scoring of new EPIC20 episodes against frozen development criteria.

Original task and native physical verdicts remain separate and immutable. Every
measured input is bound to the same episode's action archive before scoring.
"""
import argparse
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from epic_persona_pilot_score import Inputs,substantial_reversals,original_task_checks
from epic_persona20_prepare import SELECTED,DRAWERS,BASE,sha,write

FROZEN=BASE/'frozen_inputs02'


def low_motion(times,positions,start,end,fraction=.1,hz=30.,phases=None,excluded=()):
    times=np.asarray(times,float);positions=np.asarray(positions,float)
    if (len(times)<2 or positions.shape!=(len(times),3) or not np.isfinite(times).all()
            or not np.isfinite(positions).all() or np.any(np.diff(times)<=0)
            or not math.isfinite(start) or not math.isfinite(end) or end<=start
            or start<times[0]-1e-8 or end>times[-1]+1e-8):
        raise ValueError('Finite monotonic measured work window required')
    grid=np.arange(start,end+1e-9,1/hz)
    if len(grid)<3:return dict(status='UNMEASURABLE_SHORT_WINDOW',fraction=None)
    points=np.column_stack([np.interp(grid,times,positions[:,i]) for i in range(3)])
    speed=np.linalg.norm(np.diff(points,axis=0),axis=1)*hz
    original_speed_count=len(speed)
    if excluded:
        if phases is None or len(phases)!=len(times):raise ValueError('Phase inventory required for controller-only exclusions')
        if set(excluded)!={'flow_settle'}:raise ValueError('Only mandatory flow_settle may be excluded')
        mask=np.array([p in excluded for p in phases],int);prefix=np.r_[0,np.cumsum(mask)]
        left=np.searchsorted(times,grid[:-1],side='right');right=np.searchsorted(times,grid[1:],side='right')
        speed=speed[(prefix[right]-prefix[left])==0]
    if len(speed)<2:return dict(status='UNMEASURABLE_SHORT_INCLUDED_WINDOW',fraction=None)
    reference=float(np.percentile(speed,95))
    if reference<=1e-7:return dict(status='UNMEASURABLE_NO_MOTION',fraction=None,p95_speed_m_s=reference)
    return dict(status='MEASURED',fraction=float(np.mean(speed<=fraction*reference)),p95_speed_m_s=reference,
        relative_speed_fraction=fraction,speed_threshold_m_s=fraction*reference,derived_samples=len(grid),
        included_speed_samples=len(speed),excluded_speed_samples=original_speed_count-len(speed),excluded_phases=list(excluded),
        work_window_s=[start,end],resample_hz=hz)


def drawer_score(positions,events,parameters):
    measured=substantial_reversals(positions,parameters['hysteresis_fraction'],parameters['minimum_measurable_progress_m'])
    closes=[e['index'] for e in events if e.get('result',{}).get('status')=='success' and e['action']['skill']=='close_step']
    if 'maximum_full_returns' in parameters:
        initial=float(positions[0]);span=max(positions)-initial;count=0;armed=False
        for value in positions:
            if value-initial>=parameters['minimum_measurable_progress_m']:armed=True
            elif armed and value-initial<=parameters['closed_fraction_of_achieved_span']*span:
                count+=1;armed=False
        passed=None if measured['count'] is None else count<=parameters['maximum_full_returns']
        return dict(persona_constraints_pass=passed,measured=measured,full_return_count=count,
            closed_band_upper_m=initial+parameters['closed_fraction_of_achieved_span']*span,
            accepted_close_step_indices=closes,partial_returns_allowed=True)
    passed=None if measured['count'] is None else (measured['count']<=parameters['maximum_macro_reverse_strokes']
        and len(closes)<=parameters['maximum_accepted_close_actions'])
    return dict(persona_constraints_pass=passed,measured=measured,accepted_close_step_indices=closes,
        sensitivity=[substantial_reversals(positions,x,parameters['minimum_measurable_progress_m']) for x in parameters['sensitivity_fractions']])


def evaluate(batch_path,number,out):
    out=Path(out)
    if out.exists():raise FileExistsError(out)
    inputs=Inputs();batch_path=Path(batch_path).resolve()
    batch=inputs.json(batch_path,sha(batch_path));entry=next(r for r in batch['runs'] if r['clip_id']==number)
    if number not in SELECTED:raise ValueError('Unselected source')
    readiness_path=FROZEN/'readiness.json';ready=inputs.json(readiness_path,sha(readiness_path))
    frozen=next(r for r in ready['rows'] if r['clip_id']==number)
    criterion_path=FROZEN/f'clip{number}/private_criterion.json'
    criterion=inputs.json(criterion_path,frozen['criterion_sha256'])
    annotations=inputs.json(FROZEN/'source_annotations.json',ready['source_annotations_sha256'])
    histories=[r for r in annotations['rows'] if r['clip_id'] in criterion['supports']]
    if not histories or any(r['clip_id']==number or r['user_id']!=frozen['user_id'] for r in histories):raise ValueError('Invalid own-source history boundary')
    trial=Path(entry['run_dir']).resolve();runpath=trial/'run.json'
    run=inputs.json(runpath,entry['report_sha256'])
    if run['clip_id']!=number or entry['clip_id']!=number:raise ValueError('Foreign episode')
    if run.get('valid_executions')!=1 or run.get('status')!='COMPLETED':raise ValueError('Episode is not a valid completed execution')
    archive_path=Path(entry['archive']['manifest_path'])
    archive=inputs.json(archive_path,sha(archive_path))
    if (archive['clip_id']!=number or Path(archive['source_run_dir']).resolve()!=trial
            or archive['status']!='ARCHIVED' or archive['missing_evidence']):raise ValueError('Incomplete/foreign action archive')
    records={str(Path(x['original_path']).resolve()):x for x in archive['files']}
    def raw(path):
        path=Path(path).resolve();record=records[str(path)]
        data=inputs.raw(path,record['source_sha256'])
        inputs.raw(archive_path.parent/record['archive_relative'],record['stored_sha256'])
        return data
    def read(path):return json.loads(raw(path))
    job=trial/'job';ev=job/'evidence'
    ver=read(ev/'verification.json');scene=read(ev/'scene.json');events=read(ev/'execution_events.json')
    prepared=read(job/'prepared.json');profile=read(job/'profile_policy_input.json')
    if hashlib.sha256(raw(job/'profile_policy_input.json')).hexdigest()!=frozen['public_input_sha256']:
        #505 uses exactly the existing pilot public file, whose canonical JSON
        #was reserialized for readiness; compare complete objects too.
        expected=json.loads((FROZEN/f'clip{number}/public_input.json').read_bytes())
        if number!=505 or profile!=expected:raise ValueError('Policy did not receive the frozen public history')
    for payload in (ver,scene,prepared):
        source=payload['source_sample']
        if source['number']!=number or source['sample_id']!=frozen['source_sample'] or source['user_id']!=frozen['user_id']:
            raise ValueError('Native source identity differs')
    if ver.get('status')!='EXECUTED' or ver.get('error') or events!=ver['loop']['events']:
        raise ValueError('Incomplete or inconsistent native decisions/events')
    decisions=ver['astra_decisions']
    issued={(d['request_id'],json.dumps(a,sort_keys=True)) for d in decisions for a in d['actions']}
    if any((e['request_id'],json.dumps(e['action'],sort_keys=True)) not in issued for e in events):raise ValueError('Unrequested native action')
    requests={}
    for path in (job/'spool').glob('*/requests/*.json'):
        request=read(path);requests[request['request_id']]=(path,request)
    if set(requests)!={d['request_id'] for d in decisions}:raise ValueError('Model request count differs')
    for decision in decisions:
        path,request=requests[decision['request_id']]
        if sha(path)!=decision['request_sha256'] or request['task']['profile_memory_context']!=profile:
            raise ValueError('Actual request lacks exact public history')
        if request['task']['source_sample']['sample_id']!=frozen['source_sample']:
            raise ValueError('Foreign public request')
    mechanism_key='native_articulated_mechanism_audit' if number in DRAWERS else 'native_tap507_mechanism_audit'
    mechanism=read(run['evidence'][mechanism_key]);hashfield='input_sha256' if number in DRAWERS else 'evidence_sha256'
    for name,h in mechanism[hashfield].items():
        if records[str((ev/name).resolve())]['source_sha256']!=h:raise ValueError('Physical audit/raw binding changed')
        #All task/physical raw inputs are rehashed, without replay or mutation.
        raw(ev/name)
    physical=mechanism['status']=='PASS'
    if physical!=run['physical_quality']:raise ValueError('Original physical result differs')
    config=read(ev/'checker_config.json');data=read(ev/'checker_input.json')
    if config['sample']!={'dataset':'epic_kitchens','sample_id':frozen['source_sample']}:
        raise ValueError('Foreign original checker')
    original_checks=None
    if number in DRAWERS:
        rule_name='success_check/rules/test_joint_position.py'
        rule=inputs.raw(job/rule_name,prepared['source_files'][rule_name])
        original_checks=original_task_checks(rule,config,data)
        if original_checks!={c['name']:c['passed'] for c in ver['task_checker']['checks']} or all(original_checks.values())!=run['task_success']:
            raise ValueError('Original task reproduction differs')
    elif mechanism['task_checker']!=ver['task_checker'] or mechanism['task_success']!=run['task_success']:
        raise ValueError('Original independently reconstructed flow checker differs')
    hz=480 if number in DRAWERS else 240
    times=[];positions=[];phases=[];drawer=[float(scene['initial_q'])] if number in DRAWERS else []
    with gzip.GzipFile(fileobj=io.BytesIO(raw(ev/'native_steps.jsonl.gz'))) as stream:
        for line in stream:
            row=json.loads(line)
            if row['kind']=='contact':continue
            if row['kind']!='step' or row['step']!=len(times)+1 or abs(row['t']-(len(times)+1)/hz)>1e-8:
                raise ValueError('Incomplete full-rate native clock')
            times.append(row['t'])
            phases.append(row['phase'])
            if number in DRAWERS:
                if not math.isfinite(row['furniture_position']):raise ValueError('Nonfinite drawer position')
                drawer.append(row['furniture_position'])
            else:
                tool_index=row['body_paths'].index('/World/NativeContactTool')
                positions.append(row['positions_m'][tool_index])
    expected_count=mechanism['full_rate_samples'] if number in DRAWERS else mechanism['native_steps']
    if len(times)!=expected_count or abs(times[-1]-ver['final_sim_seconds'])>1e-8:raise ValueError('Truncated native evidence')
    params=criterion['parameters']
    if number in DRAWERS:details=drawer_score(drawer,events,params)
    else:
        if not events:raise ValueError('Missing actual events')
        start=min(e['start_s'] for e in events);end=max(e['end_s'] for e in events)
        if end<=start:details=dict(persona_constraints_pass=None,measured=dict(status='UNMEASURABLE_NO_EXECUTED_WINDOW',fraction=None))
        else:
            metric=low_motion(times,positions,start,end,params['robot_relative_speed_fraction'],params['resample_hz'],phases,params['excluded_controller_phases'])
            low,high=params['range'];passed=None if metric['fraction'] is None else low<=metric['fraction']<=high
            details=dict(persona_constraints_pass=passed,measured=metric,source_range=[low,high],
                sensitivity=[low_motion(times,positions,start,end,a,params['resample_hz'],phases,params['excluded_controller_phases']) for a in params['sensitivity_fractions']],
                full_work_window_diagnostic=low_motion(times,positions,start,end,params['robot_relative_speed_fraction'],params['resample_hz']),
                policy_observe_holds_included=True,mandatory_flow_settling_excluded_from_primary=True,cross_modal_detector_equivalence_claim=False)
    passed=details['persona_constraints_pass'];inputs.verify()
    result=dict(schema='epic_persona20.actual_development_score.v1',clip_id=number,dataset='epic_kitchens',user_id=frozen['user_id'],
        source_sample_id=frozen['source_sample'],criterion_status=criterion.get('criterion_status','FROZEN_EXPLORATORY_PROXY'),execution_status='COMPLETED',
        task_success=run['task_success'],persona_constraints_pass=passed,
        joint_task_persona_success=(run['task_success'] and passed) if passed is not None else None,
        physical_quality=physical,valid_executions=1,model_calls=len(decisions),result_path=str((out/'score.json').resolve()),
        reason='Source-history-conditioned actual episode; independent exploratory consistency score.' if passed is not None else 'Style not measurable from executed motion.',
        criterion_sha256=frozen['criterion_sha256'],criterion=criterion,source_run=str(runpath),source_run_sha256=entry['report_sha256'],
        actual_public_history_verified=True,private_criterion_not_in_policy=True,causal_personalization_demonstrated=False,
        original_persona_result_unchanged=run.get('persona_success'),details=details,
        original_task_checks_reproduced=original_checks,physical_checks=mechanism['checks'],
        full_rate_samples=len(times),measurement_hz=hz,final_sim_seconds=times[-1],
        executed_skills=[e['action']['skill'] for e in events],model_rationales=[d.get('rationale') for d in decisions],
        archive_manifest=str(archive_path),archive_status=archive['status'],input_sha256=inputs.hashes,
        scorer_sha256=sha(__file__),new_model_calls_by_scorer=0,new_simulations=0,raw_trajectories_modified=False)
    out.mkdir(parents=True);(out/'scorer.py').write_bytes(Path(__file__).read_bytes());write(out/'score.json',result);return result


def aggregate(scores,out):
    ready=json.loads((FROZEN/'readiness.json').read_text());by_id={r['clip_id']:r for r in ready['rows']}
    measured={}
    for path in scores:
        data=json.loads(Path(path).read_text());n=data['clip_id']
        if n not in SELECTED or n in measured:raise ValueError('Unknown or duplicated actual score')
        if data['criterion_sha256']!=by_id[n]['criterion_sha256']:raise ValueError('Foreign criterion score')
        measured[n]=data
    rows=[]
    keys=('clip_id','dataset','user_id','criterion_status','execution_status','task_success','persona_constraints_pass',
          'joint_task_persona_success','physical_quality','valid_executions','model_calls','result_path','reason')
    for n in SELECTED:
        if n in measured:rows.append({k:measured[n][k] for k in keys})
        else:rows.append(dict(clip_id=n,dataset='epic_kitchens',user_id=by_id[n]['user_id'],criterion_status='FROZEN_EXPLORATORY_PROXY',
            execution_status='PENDING',task_success=None,persona_constraints_pass=None,joint_task_persona_success=None,
            physical_quality=None,valid_executions=0,model_calls=0,result_path=None,reason='Fresh actual episode not yet scored; no outcome inherited.'))
    result=dict(schema='epic_persona20.sample_results.v1',selected_count=20,rows=rows,
        completed_count=len(measured),new_model_calls=sum(r['model_calls'] for r in rows),
        original_results_unchanged=True,scope='Development source-history consistency; no causal personalization or stable-preference proof.')
    Path(out).write_text(json.dumps(result,indent=2)+'\n');return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='mode',required=True)
    score=sub.add_parser('score');score.add_argument('--batch',type=Path,required=True);score.add_argument('--clip',type=int,required=True);score.add_argument('--out',type=Path,required=True)
    summary=sub.add_parser('aggregate');summary.add_argument('--scores',nargs='*',type=Path,default=[]);summary.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    result=evaluate(args.batch,args.clip,args.out) if args.mode=='score' else aggregate(args.scores,args.out)
    print(json.dumps({k:v for k,v in result.items() if k in ('clip_id','task_success','persona_constraints_pass','physical_quality','model_calls','completed_count')}))
