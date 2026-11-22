#!/usr/bin/env python3
"""Follow immutable repaired-hand PASS records with fresh CFR/VFR replay stages.

One worker checkpoints serial samples. Only the actual Isaac subprocess holds
the shared GPU lock. Source-clock finalization is mandatory for VFR samples;
no old hand video or unsuccessful robust fit can enter this pipeline.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import time

import batch_actionsense_robust_fingers as cpu
import batch_actionsense_vfr as vfr
from actionsense_repair_motion import artifact, verified
from batch100_signing_cohort import lock, run_subprocess

ROOT=cpu.ROOT
SCHEMA='actionsense_robust_replay_cohort_v1'
GOOD='PASS_TECHNICAL_STAGE_PENDING_VISUAL_REVIEW'
CFR_STAGES=['prepare','hands-raster','humanoid','humanoid-raster']
GPU={'hands-raster','humanoid-raster'}


def read(path):return cpu.read(path)


def paths(sid):
    processed=ROOT/'data/processed/actionsense_robust_fingers'/sid/'batch100_downstream01'
    rendered=ROOT/'data/isaac/actionsense_robust_fingers'/sid/'batch100_replay01'
    return {'prepare':str(processed/'prepare'),'humanoid':str(processed/'humanoid'),
        'config':str(processed/'humanoid_config.json'),
        **{side+'-'+stage:str(rendered/side/stage) for side in ('hands','humanoid')
           for stage in ('raster','retime','finalize')}}


def source_binding_matches(ref, expected):
    return verified(ref)==verified(expected) and ref['sha256']==expected['sha256']


def pilot_vfr_proof():
    from finalize_actionsense_vfr import load_accepted_tracks
    p=ROOT/'reports/actionsense_robust_vfr_first1.json';report=read(p)
    if report.get('status')!='PASS_ONE_ROBUST_SOURCE_EPOCH_HAND_AND_HUMANOID_REPLAY':
        raise ValueError('Actual robust VFR pilot is not complete')
    refs=[artifact(p)]
    for row in report['routes']:
        tracks=load_accepted_tracks(verified(row['evidence']));review=read(verified(row['visual_review']))
        if (tracks.metadata['sample_id']!='S00_split2_label016' or tracks.frame_count!=175
                or not review.get('actual_visual_inspection') or not review.get('status','').startswith('PASS_SAMPLED')):
            raise ValueError('VFR pilot actual/source/visual prerequisite failed')
        if not source_binding_matches(review['vfr_evidence'],row['evidence']):
            raise ValueError('VFR visual review binds a different output')
        refs.extend([row['evidence'],row['visual_review']])
    return refs


def make_plan(path, cpu_plan_path, cpu_state):
    if Path(path).exists():raise FileExistsError('Preserve previous replay plan')
    upstream=read(cpu_plan_path)
    if upstream.get('schema')!=cpu.SCHEMA or upstream.get('status')!='FROZEN_CPU_PLAN':
        raise ValueError('Require the frozen new robust CPU plan')
    for ref in upstream['scripts'].values():verified(ref)
    prerequisites=cpu.validate_pilots()+pilot_vfr_proof()
    rows=[]
    for source in upstream['samples']:
        if source['disposition']!='PENDING_ROBUST_FIT':continue
        row={k:source[k] for k in ('sample_id','user_id','semantic_action','explicit_persona','temporary_condition',
                                 'baseline','source_frames','clock')}
        row.update(cpu_record=str(cpu_state/source['sample_id']/'repair.json'),
                   expected_native_report=str(Path(source['output'])/'native_evidence.json'),paths=paths(source['sample_id']))
        rows.append(row)
    scripts=sorted(set(cpu.BOUND_SCRIPTS+vfr.SCRIPTS+['replay_actionsense_robust_cohort',
        'actionsense_direct_native_humanoid','render_actionsense_direct_native','replay_actionsense_direct_native_isaac6']))
    plan={'schema':SCHEMA,'status':'FROZEN_REPLAY_PLAN','created_utc':cpu.utc(),
        'cpu_plan':artifact(cpu_plan_path),'cpu_state':str(cpu_state.resolve()),'manifest':upstream['manifest'],
        'samples':rows,'sample_count':len(rows),'scripts':{n:artifact(ROOT/'scripts'/f'{n}.py') for n in scripts},
        'first_two_cfr_and_first_vfr_prerequisites':prerequisites,
        'gpu_launched_by_plan':False,'primary_metric':'NOT_EVALUATED',
        'limitations':['Only new independently validated robust PASS inputs are consumed; failed source IDs remain in the original100 catalog.',
            'VFR raster videos are not accepted until lossless source-epoch PTS and actual-epoch USD/FK finalization pass.',
            'Every final replay remains PARTIAL sensor/robot correspondence and awaits actual visual review.',
            'No source environment, task objects, contact dynamics, balance or personalized task success is produced.']}
    if len(rows)!=88:raise ValueError('Unexpected remaining CPU cohort')
    cpu.fresh(path,plan);return plan


def consume_cpu_record(plan,row):
    """Never identify a source by sample ID alone: the repaired motion hash matters."""
    p=Path(row['cpu_record'])
    if not p.exists():return None
    record=read(p)
    if (record.get('plan')!=plan['cpu_plan'] or record.get('baseline')!=row['baseline']
            or record.get('sample_id')!=row['sample_id'] or record.get('user_id')!=row['user_id']):
        raise ValueError('CPU repair record changed source or frozen plan binding')
    if record['status']=='FAIL_SOURCE_ROBOT_DIRECTION_OR_CONTINUITY_FIT':return {'source_failure':True}
    if record['status']!='PASS_REPAIRED_HAND_ENGINEERING_GATES':
        raise ValueError('Unclassified/unsuccessful CPU record cannot enter GPU workflow')
    source=verified(record['output_report'])
    if source!=Path(row['expected_native_report']).resolve():raise ValueError('CPU record references a different attempt')
    check=cpu.verify_repair(source,verified(row['baseline']))
    if not check['passed'] or check['clock']!=row['clock']:
        raise ValueError('CPU pass does not satisfy independently checked source/clock/gates')
    return {'native_evidence':artifact(source),'cpu_record':artifact(p),'independent_hand_check':check}


def command(row,stage):
    if row['clock']['route']=='VFR':return vfr.command(row,stage)
    p={k:Path(v) for k,v in row['paths'].items()};env='.venv-direct3d'
    if stage=='prepare':
        script='replay_actionsense_direct_native_isaac6';args=['--native-evidence',verified(row['native_evidence']),'--prepare-only']
    elif stage=='hands-raster':
        env='.venv-isaac6-v2d';script='replay_actionsense_direct_native_isaac6';args=['--prepared',vfr.stage_report(p,'prepare')]
    elif stage=='humanoid':
        from actionsense_direct_native_humanoid import make_config
        make_config(vfr.stage_report(p,'hands-raster'),verified(row['native_evidence']),p['config'])
        script='actionsense_direct_native_humanoid';args=['--config',p['config']]
    elif stage=='humanoid-raster':
        env='.venv-isaac6-v2d';script='render_actionsense_direct_native';args=['--humanoid-evidence',vfr.stage_report(p,'humanoid')]
    else:raise ValueError('Unknown CFR stage')
    return [str(ROOT/env/'bin/python'),str(ROOT/'scripts'/f'{script}.py'),*map(str,args),'--output',str(p[stage])]


def validate(stage,path,row):
    result=read(path);count=row['source_frames'];variable=row['clock']['route']=='VFR'
    if variable:vfr.validate(stage,result,row)
    elif stage!='prepare':
        if (result.get('sample_id'),result.get('user_id'),result.get('semantic_action',result.get('action'))) != (
                row['sample_id'],row['user_id'],row['semantic_action']):
            raise ValueError('Replay stage source identity mismatch')
        expected={'hands-raster':'PASS','humanoid':'PASS_KINEMATIC_TARGET_FIT','humanoid-raster':'PASS_PENDING_VISUAL_INSPECTION'}
        if result.get('status')!=expected[stage] or result.get('source_frames')!=count:
            raise ValueError('Complete successful stage result required')
    if stage=='prepare':
        module=__import__('replay_actionsense_native_vfr' if variable else 'replay_actionsense_direct_native_isaac6')
        module.load_prepared(path)
        if not source_binding_matches(result['source_evidence'],row['native_evidence']):
            raise ValueError('Prepared hand states came from another original/old bad-hand source')
    elif stage=='hands-raster':
        if variable:
            from replay_actionsense_native_vfr import load_raster_tracks
            tracks=load_raster_tracks(path)
        else:
            from replay_actionsense_direct_native_isaac6 import load_direct_native_replay
            tracks=load_direct_native_replay(path)
        if not source_binding_matches(tracks.metadata['direct_native_evidence'],row['native_evidence']):
            raise ValueError('Actual hand replay is not the new repaired source')
    elif stage=='humanoid':
        module=__import__('actionsense_native_vfr_humanoid' if variable else 'actionsense_direct_native_humanoid')
        tracks=module.load_humanoid_tracks(path)
        if not source_binding_matches(result['inputs']['direct_native_source'],row['native_evidence']):
            raise ValueError('Humanoid uses another source hand fit')
        expected_accepted=vfr.stage_report(row['paths'],'hands-finalize' if variable else 'hands-raster')
        if not source_binding_matches(result['inputs']['accepted_replay'],artifact(expected_accepted)):
            raise ValueError('Humanoid points to an older replay')
        speed=result['diagnostics']['engineering_joint_speed_constraints']
        if (not result['target_fit_gate']['passed'] or result['target_fit_gate']['wrist_position_max_m']!=.02
                or result['target_fit_gate']['wrist_rotation_max_rad']!=.2
                or speed['predeclared_cap_rad_s']!=6. or speed['violating_interval_joint_count']):
            raise ValueError('Unchanged wrist/speed gate failed')
    elif stage=='humanoid-raster':
        if not source_binding_matches(result['humanoid_retarget_evidence'],artifact(vfr.stage_report(row['paths'],'humanoid'))):
            raise ValueError('Rendered movie uses a different/old humanoid motion')
        check=result['usd_export_verification']
        if (result.get('frames_written')!=count or not result.get('full_source_sequence_rendered')
                or check.get('status')!='PASS_USD_TIME_SAMPLES_AND_FK' or check.get('time_samples_per_link')!=count):
            raise ValueError('Full saved humanoid animation/FK not verified')
        verified({'path':result['animated_usd'],'sha256':result['animated_usd_sha256']})
        verified({'path':result['video'],'sha256':result['video_sha256']})
    elif stage.endswith('-finalize'):
        from finalize_actionsense_vfr import load_accepted_tracks
        tracks=load_accepted_tracks(path);side=stage.split('-')[0]
        if (not source_binding_matches(result['raster_evidence'],artifact(vfr.stage_report(row['paths'],side+'-raster')))
                or not source_binding_matches(result['video_retime_evidence'],artifact(vfr.stage_report(row['paths'],side+'-retime')))):
            raise ValueError('VFR finalization references different raster/clock evidence')
    elif stage.endswith('-retime'):
        side=stage.split('-')[0]
        expected_video=Path(row['paths'][side+'-raster'])/'replay.mp4'
        expected_motion=Path(row['paths']['prepare'])/'prepared_hands.npz' if side=='hands' else Path(row['paths']['humanoid'])/'humanoid_motion.npz'
        refs={verified(r) for r in result['source_artifacts']}
        if expected_video.resolve() not in refs or expected_motion.resolve() not in refs:
            raise ValueError('VFR retiming uses different source pixels or clock')
        for key in ('video','frame_clock','output_probe'):verified(result[key])
    return result


def known_humanoid_failure(result,row):
    gate=result.get('target_fit_gate',{})
    return (result.get('sample_id')==row['sample_id'] and result.get('user_id')==row['user_id']
        and result.get('semantic_action')==row['semantic_action']
        and gate.get('passed') is False and gate.get('wrist_position_max_m')==.02
        and gate.get('wrist_rotation_max_rad')==.2
        and result.get('inputs',{}).get('direct_native_source')==row['native_evidence'])


def validate_completed(plan,plan_path,state,original):
    """Recheck finished work once per worker start, including every saved stage."""
    path=state/original['sample_id']/'sample.json';report=read(path)
    loaded=consume_cpu_record(plan,original)
    if loaded is None or loaded.get('source_failure'):
        raise ValueError('Completed replay lost its successful repaired source')
    row={**original,**loaded};expected_plan=artifact(plan_path)
    for key,value in [('sample_id',row['sample_id']),('user_id',row['user_id']),('route',row['clock']['route']),
                      ('source_frames',row['source_frames']),('plan',expected_plan),
                      ('native_evidence',row['native_evidence']),('cpu_record',row['cpu_record'])]:
        if report.get(key)!=value:raise ValueError('Completed sample binding changed: '+key)
    failed=report.get('status')=='FAIL_SOURCE_HUMANOID_FIT'
    if not failed and report.get('status')!='PASS_FULL_KINEMATIC_REPLAY_PENDING_VISUAL_REVIEW':
        raise ValueError('Unrecognized completed sample status')
    order=vfr.ORDER if row['clock']['route']=='VFR' else CFR_STAGES
    if failed:order=order[:order.index('humanoid')+1]
    expected_records=[state/row['sample_id']/(stage+'.json') for stage in order]
    if report.get('stages')!=[artifact(p) for p in expected_records]:
        raise ValueError('Completed sample stage list/hash changed')
    for stage,p in zip(order,expected_records):
        record=read(p)
        for key,value in [('stage',stage),('sample_id',row['sample_id']),('user_id',row['user_id']),
                          ('plan',expected_plan),('native_evidence',row['native_evidence']),('cpu_record',row['cpu_record'])]:
            if record.get(key)!=value:raise ValueError('Completed stage binding changed: '+key)
        output=verified(record['output_report'])
        if output!=vfr.stage_report(row['paths'],stage).resolve():raise ValueError('Completed stage points to a different output')
        if record.get('log'):verified(record['log'])
        if failed and stage=='humanoid':
            if (record.get('status')!='FAIL' or record.get('failure_kind')!='SOURCE_HUMANOID_FIT_FAILED'
                    or not known_humanoid_failure(read(output),row)):
                raise ValueError('Completed failure lost its unchanged source-fit failure evidence')
        else:
            if record.get('status')!=GOOD or record.get('failure_kind') is not None:
                raise ValueError('Completed stage was not a successful technical stage')
            validate(stage,output,row)
    final_hands=artifact(vfr.stage_report(row['paths'],'hands-finalize' if row['clock']['route']=='VFR' else 'hands-raster'))
    final_body=None if failed else artifact(vfr.stage_report(row['paths'],'humanoid-finalize' if row['clock']['route']=='VFR' else 'humanoid-raster'))
    if report.get('final_hands')!=final_hands or report.get('final_humanoid')!=final_body:
        raise ValueError('Completed final artifact reference changed')
    return {'sample_id':row['sample_id'],'status':'PASS_COMPLETED_CHAIN_REVALIDATION',
            'sample_record':artifact(path),'stages_revalidated':len(order),'retained_failure':failed}


def migrate_completed(old_plan_path,new_plan_path,old_state,new_state,old_script_snapshot,report_path):
    """Copy only validated stage records; all actual generated outputs stay put."""
    old,new=read(old_plan_path),read(new_plan_path)
    if new_state.exists():raise FileExistsError('Use a fresh controlled migration state')
    changed={k for k in set(old)|set(new) if old.get(k)!=new.get(k)}
    if changed!={'created_utc','scripts'}:raise ValueError('Migration changed source cohort, prerequisites or paths')
    changed_scripts={k for k in set(old['scripts'])|set(new['scripts']) if old['scripts'].get(k)!=new['scripts'].get(k)}
    if changed_scripts!={'replay_actionsense_robust_cohort'}:raise ValueError('Only the orchestrator change is allowed')
    archived=artifact(old_script_snapshot)
    if archived['sha256']!=old['scripts']['replay_actionsense_robust_cohort']['sha256']:
        raise ValueError('Old orchestrator snapshot differs from original plan')
    for name,ref in old['scripts'].items():
        if name!='replay_actionsense_robust_cohort':verified(ref)
    for ref in new['scripts'].values():verified(ref)
    if read(old_state/'plan_binding.json')!=artifact(old_plan_path):raise ValueError('Old state plan binding changed')
    completed=sorted(p.parent.name for p in old_state.glob('*/sample.json'))
    if completed!=['S00_split2_label002','S00_split2_label024']:
        raise ValueError('Only the two completed bounded pilots may migrate')
    old_records=[];before=[]
    for sid in completed:
        row=next(r for r in old['samples'] if r['sample_id']==sid)
        validate_completed(old,old_plan_path,old_state,row)
        sample=read(old_state/sid/'sample.json')
        if sample['status']!='PASS_FULL_KINEMATIC_REPLAY_PENDING_VISUAL_REVIEW':
            raise ValueError('Pilot migration requires successful full technical replay')
        before.extend([ref for ref in (sample['final_hands'],sample['final_humanoid']) if ref])
        for stage_ref in sample['stages']:
            stage_path=verified(stage_ref);record=read(stage_path)
            before.append(record['output_report']);old_records.append(stage_ref)
    new_state.mkdir(parents=True);cpu.fresh(new_state/'plan_binding.json',artifact(new_plan_path))
    migrated=[]
    for sid in completed:
        old_sample_path=old_state/sid/'sample.json';sample=read(old_sample_path);new_refs=[]
        for old_ref in sample['stages']:
            record=read(verified(old_ref));record['plan']=artifact(new_plan_path)
            record['migration']={'original_stage_record':old_ref,'reason':'Orchestrator-only completed-chain revalidation; no computation repeated'}
            path=new_state/sid/(record['stage']+'.json');cpu.fresh(path,record);new_refs.append(artifact(path))
        sample['plan']=artifact(new_plan_path);sample['stages']=new_refs
        sample['migration']={'original_sample_record':artifact(old_sample_path),'source_and_generated_outputs_modified':False}
        cpu.fresh(new_state/sid/'sample.json',sample)
        row=next(r for r in new['samples'] if r['sample_id']==sid)
        migrated.append(validate_completed(new,new_plan_path,new_state,row))
    for ref in before:verified(ref)
    report={'status':'PASS_CONTROLLED_TWO_COMPLETED_PILOT_MIGRATION','created_utc':cpu.utc(),
        'old_plan':artifact(old_plan_path),'new_plan':artifact(new_plan_path),'old_orchestrator_snapshot':archived,
        'old_state':str(old_state),'new_state':str(new_state),'changed_plan_fields':sorted(changed),
        'changed_script_keys':sorted(changed_scripts),'changed_record_fields':['plan','migration','sample.stages'],
        'source_inputs_and_output_paths_unchanged':True,'generated_output_hashes_unchanged':before,
        'old_stage_records_preserved':old_records,'samples':migrated,'gpu_or_solver_computation_repeated':False}
    cpu.fresh(report_path,report);return report


def perform(plan,plan_path,state,row,stage,timeout):
    base=state/row['sample_id'];base.mkdir(parents=True,exist_ok=True)
    rec=base/(stage+'.json');claim=base/(stage+'.claim.json');log=base/(stage+'.log')
    if claim.exists() or Path(row['paths'][stage]).exists():raise RuntimeError('Incomplete attempt retained; explicit review required')
    for ref in [plan['cpu_plan'],plan['manifest'],row['cpu_record'],row['native_evidence'],*plan['scripts'].values()]:verified(ref)
    cpu.fresh(claim,{'plan':artifact(plan_path),'cpu_record':row['cpu_record'],'native_evidence':row['native_evidence'],'created_utc':cpu.utc()})
    start=time.monotonic();code=None;kind=None;error=None;output=vfr.stage_report(row['paths'],stage)
    try:
        argv=command(row,stage);env=os.environ.copy();env.update(OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',OMNI_KIT_ACCEPT_EULA='YES')
        context=lock(ROOT/'outputs/scale100/isaac_queue.lock',blocking=True) if stage in GPU else nullcontext(True)
        with context as acquired:
            if not acquired:raise RuntimeError('GPU stage lock unavailable')
            with log.open('x') as stream:code=run_subprocess(argv,ROOT,env,stream,timeout)
        if code!=0:raise RuntimeError('Stage process failed')
        result=validate(stage,output,row);status=GOOD
    except Exception as exc:
        result=read(output) if output.exists() else {};status='FAIL';error=f'{type(exc).__name__}: {exc}'
        known=stage=='humanoid' and known_humanoid_failure(result,row)
        kind='SOURCE_HUMANOID_FIT_FAILED' if known else 'SYSTEM_OR_UNCLASSIFIED_FAILURE'
    record={'status':status,'stage':stage,'sample_id':row['sample_id'],'user_id':row['user_id'],
        'plan':artifact(plan_path),'cpu_record':row['cpu_record'],'native_evidence':row['native_evidence'],
        'output_report':artifact(output) if output.exists() else None,'returncode':code,
        'log':artifact(log) if log.exists() else None,'wall_seconds_including_queue_wait':time.monotonic()-start,
        'failure_kind':kind,'error':error,'primary_metric':'NOT_EVALUATED','visual_review':'PENDING',
        'scope':'Technical source-bound kinematic replay only; residual finger direction error remains in bound repaired source.'}
    cpu.fresh(rec,record)
    if kind=='SYSTEM_OR_UNCLASSIFIED_FAILURE':
        cpu.fresh(state/'STOP_SYSTEM_FAILURE.json',{'status':'STOPPED_REQUIRES_REVIEW','record':artifact(rec)})
    print(json.dumps({'sample_id':row['sample_id'],'stage':stage,'status':status,'failure_kind':kind}),flush=True)
    return record


def execute(plan_path,state,maximum,selected,route,watch,idle_timeout,timeout):
    plan=read(plan_path)
    if plan.get('schema')!=SCHEMA or plan.get('status')!='FROZEN_REPLAY_PLAN':raise ValueError('Require frozen replay plan')
    for ref in [plan['cpu_plan'],*plan['scripts'].values(),*plan['first_two_cfr_and_first_vfr_prerequisites']]:verified(ref)
    rows=[r for r in plan['samples'] if (not selected or r['sample_id'] in selected) and (not route or r['clock']['route']==route)]
    if selected and set(selected)!={r['sample_id'] for r in rows}:raise ValueError('Selected sample not in this route/cohort')
    state.mkdir(parents=True,exist_ok=True);binding=state/'plan_binding.json'
    if not binding.exists():cpu.fresh(binding,artifact(plan_path))
    if read(binding)!=artifact(plan_path):raise ValueError('State belongs to another frozen replay plan')
    count=0;last=time.monotonic()
    with lock(state/'worker.lock') as acquired:
        if not acquired:raise RuntimeError('Replay worker already running')
        completed=set()
        try:
            for original in plan['samples']:
                if (state/original['sample_id']/'sample.json').exists():
                    validate_completed(plan,plan_path,state,original);completed.add(original['sample_id'])
        except Exception as exc:
            stop=state/'STOP_SYSTEM_FAILURE.json'
            if not stop.exists():cpu.fresh(stop,{'status':'STOPPED_REQUIRES_REVIEW','phase':'completed_record_revalidation',
                'plan':artifact(plan_path),'error':f'{type(exc).__name__}: {exc}'})
            raise
        while count<maximum:
            if (state/'STOP_SYSTEM_FAILURE.json').exists():raise RuntimeError('Replay stopped on retained unknown failure')
            if (Path(plan['cpu_state'])/'STOP_SYSTEM_FAILURE.json').exists():raise RuntimeError('Upstream CPU cohort stopped on unknown failure')
            candidate=None;waiting_for_cpu=False
            for original in rows:
                if original['sample_id'] in completed:continue
                new=consume_cpu_record(plan,original)
                if new is None:
                    waiting_for_cpu=True;continue
                if new.get('source_failure'):continue
                candidate={**original,**new};break
            if candidate is None:
                if not waiting_for_cpu or not watch or time.monotonic()-last>=idle_timeout:break
                time.sleep(2);continue
            row=candidate;stages=vfr.ORDER if row['clock']['route']=='VFR' else CFR_STAGES;failed=False;records=[]
            for stage in stages:
                if (state/'STOP_SYSTEM_FAILURE.json').exists():raise RuntimeError('Replay stopped on retained unknown failure')
                p=state/row['sample_id']/(stage+'.json')
                if p.exists():
                    record=read(p)
                    if (record['plan']!=artifact(plan_path) or record['native_evidence']!=row['native_evidence']
                            or record['cpu_record']!=row['cpu_record']):raise ValueError('Stage checkpoint bound to other repaired motion')
                    if record['status']==GOOD:validate(stage,verified(record['output_report']),row)
                else:record=perform(plan,plan_path,state,row,stage,timeout)
                records.append(artifact(p))
                if record['status']!=GOOD:failed=True;break
            if (state/'STOP_SYSTEM_FAILURE.json').exists():raise RuntimeError('Replay stopped on retained unknown failure')
            cpu.fresh(state/row['sample_id']/'sample.json',{'status':'FAIL_SOURCE_HUMANOID_FIT' if failed else 'PASS_FULL_KINEMATIC_REPLAY_PENDING_VISUAL_REVIEW',
                'sample_id':row['sample_id'],'user_id':row['user_id'],'route':row['clock']['route'],'source_frames':row['source_frames'],
                'plan':artifact(plan_path),'native_evidence':row['native_evidence'],'cpu_record':row['cpu_record'],'stages':records,
                'final_hands':artifact(vfr.stage_report(row['paths'],'hands-finalize' if row['clock']['route']=='VFR' else 'hands-raster')),
                'final_humanoid':None if failed else artifact(vfr.stage_report(row['paths'],'humanoid-finalize' if row['clock']['route']=='VFR' else 'humanoid-raster')),
                'primary_metric':'NOT_EVALUATED','source_environment_reconstructed':False,'visual_review':'PENDING'})
            completed.add(row['sample_id'])
            count+=1;last=time.monotonic()
    return count


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--cpu-plan',type=Path,default=ROOT/'outputs/actionsense_finger_diagnosis/cohort100_plan01.json')
    p.add_argument('--cpu-state',type=Path,default=ROOT/'outputs/actionsense_finger_diagnosis/cohort_state01')
    p.add_argument('--execute',action='store_true');p.add_argument('--state',type=Path);p.add_argument('--max-samples',type=int,default=1)
    p.add_argument('--sample-id',action='append');p.add_argument('--route',choices=('CFR','VFR'));p.add_argument('--watch',action='store_true')
    p.add_argument('--idle-timeout-seconds',type=int,default=900);p.add_argument('--stage-timeout-seconds',type=int,default=900)
    p.add_argument('--migrate-from-plan',type=Path);p.add_argument('--migrate-from-state',type=Path)
    p.add_argument('--archived-script',type=Path);p.add_argument('--migration-report',type=Path)
    a=p.parse_args()
    if a.migrate_from_plan:
        if a.execute or not all((a.migrate_from_state,a.archived_script,a.migration_report,a.state)):
            p.error('Migration needs old plan/state/script, new state and report; no execution')
        r=migrate_completed(a.migrate_from_plan.resolve(),a.plan.resolve(),a.migrate_from_state.resolve(),
            a.state.resolve(),a.archived_script.resolve(),a.migration_report.resolve());print(r['status'])
    elif a.execute:
        if not a.state or not 1<=a.max_samples<=88 or not 1<=a.stage_timeout_seconds<=1800:p.error('Explicit state and bounded sample/stage limit required')
        print(execute(a.plan.resolve(),a.state.resolve(),a.max_samples,a.sample_id,a.route,a.watch,a.idle_timeout_seconds,a.stage_timeout_seconds))
    else:
        r=make_plan(a.plan.resolve(),a.cpu_plan.resolve(),a.cpu_state.resolve());print(json.dumps({'status':r['status'],'samples':r['sample_count']}))


if __name__=='__main__':main()
