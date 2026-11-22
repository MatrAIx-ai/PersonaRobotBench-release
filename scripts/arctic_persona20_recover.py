#!/usr/bin/env python3
"""Recover only postexecution CPU audit of an already closed native episode.

Original memory-aborted attempt stays untouched. No model, Isaac app, replay,
motor write or new trajectory is created. Complete motion must be proven from
the original gzip, callbacks, planner termination and every authorized action.
"""
import argparse
import gzip
import json
from pathlib import Path
import resource
import shutil
import sys
import numpy as np
import arctic_persona_pilot as common


def recover(plan_path,expected,out):
    common.require(common.sha(plan_path)==expected and not out.exists(),'Exact original plan and fresh recovery required')
    plan=json.loads(plan_path.read_text())
    for row in plan['inputs']:common.verify(row)
    guard_path=plan_path.parent/'outer_guard/guard.json';guard=json.loads(guard_path.read_text())
    common.require(guard['status']=='guard_stopped' and guard['stop_reason']=='memory_cap' and not guard['cleanup']['remaining'],'Expected fully cleaned memory-stop only')
    original=Path(plan['output_root']);runs=[p for p in original.glob('001_*') if p.is_dir()];common.require(len(runs)==1,'Ambiguous original run')
    run=runs[0];native=run/'arctic';episode=native/'episode';job=native/'job'
    common.require(not (run/'run.json').exists() and not (episode/'verification.json').exists(),'Do not reinterpret a scored or otherwise terminal native verdict')
    planner_paths=list((job/'spool').glob('*/status.json'));common.require(len(planner_paths)==1,'Missing single planner terminal state')
    planner=json.loads(planner_paths[0].read_text())
    common.require(planner=={'decisions':plan['max_decisions'],'status':'decision_budget_exhausted'},'Planner did not close its full decision budget')
    before={str(p.resolve()):common.artifact(p) for p in run.rglob('*') if p.is_file()}
    out.mkdir(parents=True)
    # Compile native frozen producer bytes through the released origin verifier.
    sys.path.insert(0,str(Path(plan['producer_root'])/'scripts'))
    import arctic_frozen_route as route
    selection=json.loads((native/'frozen_producer.json').read_text())
    manifest,helper=route.verify_producer(selection['manifest']['path'],selection['manifest']['sha256'])
    native_root=Path(manifest['producer_root'])
    sys.path[:]=[str(native_root/'scripts'),str(native_root),*sys.path]
    recorder=helper.OriginRecorder(manifest,out/'cpu_executed_modules.json')
    helper.reject_preloaded(recorder);sys.meta_path.insert(0,helper.OriginFinder(recorder))
    import audit_arctic_g1_astra as auditor
    import arctic_g1_astra_run as worker
    import arctic_g1_grasp_sensors as sensors
    from arctic_trace_io import TraceTail
    contract,candidate,task=worker.load_job(job)
    common.require(contract['number']==plan['source'],'Foreign source in original job')
    audit=auditor.audit(job,episode)
    common.write(out/'exact_original_inference_audit.json',audit)
    common.require(audit['model_calls']==plan['max_decisions'],'Original model call inventory incomplete')
    # The exact audit above authenticates every request, actual response and every
    # motor target. Stream full-rate raw frames again to avoid retaining the SDK.
    tail=TraceTail();initial=None;first=last=None;count=invalid=sleeping=0
    geometry_path=common.verify(plan['geometry']);g=json.loads(geometry_path.read_text());criterion=common.verify(plan['persona_criterion']);c=json.loads(criterion.read_text())
    for ref in g['inputs']:common.verify(ref)
    common.require(c['clip_id']==plan['source'] and c['query_id']==plan['source_id'],'Criterion source differs')
    left=[];right=[];centers=[];times=[];errors=[];force=[];limits={};phases={}
    mounts=g['spec']['hand_mounts'];parts=[g['object_geometry'][x] for x in ('bottom','top')]
    with gzip.open(episode/'trace.jsonl.gz','rt') as stream:
        for line in stream:
            f=json.loads(line);count+=1
            common.require(last is None or f['t']>last['t'],'Raw clock not monotone')
            first=f if first is None else first;last=f;tail.append(f)
            if f['phase']=='initial_settle':initial=f
            invalid+=not f['contact_measurements_valid'];sleeping+=any(f['object_sleep_states'].values())
            poses,violations=common.poses(g,f['joint_names'],f['joint_positions'])
            for n in violations:limits[n]=limits.get(n,0)+1
            left.append(poses[mounts['left']['wrist_body']][:3,3]);right.append(poses[mounts['right']['wrist_body']][:3,3])
            errors.append(float(np.linalg.norm(np.asarray(f['bodies'][mounts['right']['palm_body']]['position_m'])-poses[mounts['right']['palm_body']][:3,3])))
            positions=[]
            for b,p in zip(g['spec']['object_bodies'],parts):
                a=f['bodies'][b];m=common.matrix(a['position_m'],a['quaternion_wxyz']);positions.append(m[:3,:3]@p['centroid_m']+m[:3,3])
            centers.append(sum(p['area_m2']*v for p,v in zip(parts,positions))/sum(p['area_m2'] for p in parts))
            times.append(f['t']);force.append(f['hand_contact_force_N']);phases[f['phase']]=phases.get(f['phase'],0)+1
    common.require(initial is not None and invalid==sleeping==0,'Invalid, sleeping or incomplete original measurement')
    events=json.loads((episode/'autonomous_events.json').read_text())
    common.require(events[-1]['request_id'].endswith('-019') and last['t']==events[-1]['end_s'],'Motion ends before original last action')
    common.require(last['observed_physics_step_callbacks']==round(last['t']/candidate['physics_dt_s']),'Final callback clock mismatch')
    raw=sensors.score_trace(contract['sensor_binding'],initial,tail,run_id='episode')
    common.require(raw['telemetry']==json.loads((episode/'telemetry.json').read_text()) and raw['binding']==json.loads((episode/'binding.json').read_text()),'Pre-abort telemetry/binding differ from exact original raw rescore')
    common.write(out/'original_task_physical_rescore.json',raw)
    values,dl,dr=common.balance(left,right,centers);value=float(np.median(values));passed=common.classify(value,c['frozen_bounds_inclusive'])
    task_pass=raw['strict_task_outcome']=='PASS';physical_pass=raw['physical_quality']['status']=='PASS'
    np.savez_compressed(out/'measured_geometry.npz',t_s=times,left_wrist_m=left,right_wrist_m=right,object_surface_centroid_m=centers,right_proximity_share=values,right_palm_fk_residual_m=errors)
    # Retain all original action/request/response/trace bytes, including the bad
    # attempt's native source snapshots. Nothing in the original tree is written.
    files=[]
    for name,ref in before.items():
        source=common.verify(ref);relative=source.relative_to(run.resolve());target=out/'original_attempt'/relative;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,target);common.require(common.sha(target)==ref['sha256'],'Original copy mismatch')
        files.append({'source':ref,'stored_relative':str(target.relative_to(out)),'stored_sha256':common.sha(target)})
    for ref in before.values():common.verify(ref)
    inputs={'original_plan':common.artifact(plan_path),'original_resource_abort':common.artifact(guard_path),'original_trace':common.artifact(episode/'trace.jsonl.gz'),
        'original_planner_terminal':common.artifact(planner_paths[0]),'original_events':common.artifact(episode/'autonomous_events.json'),
        'criterion':common.artifact(criterion),'geometry':common.artifact(geometry_path),'exact_cpu_auditor':common.artifact(out/'exact_original_inference_audit.json'),
        'raw_rescore':common.artifact(out/'original_task_physical_rescore.json'),'code':common.artifact(__file__)}
    common.write(out/'original_attempt_archive_manifest.json',{'schema':'arctic.persona20.recovered_original_measurements/1','original_attempt_path':str(run.resolve()),'files':files,
        'inputs':inputs,'original_attempt_modified':False,'original_guard_error_preserved':True})
    eps=c['fit_crosscheck_max_wrist_difference_m']+max(errors)
    result={'schema':'arctic.persona20.recovered_actual_score/1','clip_id':plan['source'],'source_id':plan['source_id'],
        'execution_status':'RECOVERED_POSTEXECUTION_AUDIT_ONLY','original_execution_status':'ERROR_MEMORY_CAP_DURING_TERMINAL_AUDIT',
        'motion_completed_once':True,'valid_executions_recovered':1,'original_run_marked_completed':False,'new_model_calls':0,'new_simulations':0,'original_model_calls':audit['model_calls'],
        'task_success':task_pass,'physical_quality':physical_pass,'persona_constraints_pass':passed,'joint_task_persona_success':task_pass and passed,
        'feature_value':value,'frozen_bounds_inclusive':c['frozen_bounds_inclusive'],'full_trace_rows':count,'rows_dropped':0,'invalid_contact_rows':invalid,'sleeping_rows':sleeping,
        'phase_counts_all_included':phases,'native_joint_excursions_no_clamping':limits,'right_palm_fk_max_m':max(errors),
        'source_fit_and_fk_sensitivity_interval':[float(np.median(np.maximum(dl-eps,0)/(np.maximum(dl-eps,0)+dr+eps))),float(np.median((dl+eps)/(dl+eps+np.maximum(dr-eps,0))))],
        'left_right_swap_numeric_control':{'value':float(np.median(1-values)),'pass':common.classify(float(np.median(1-values)),c['frozen_bounds_inclusive']),'not_physical_execution':True},
        'motion_diagnostics':{'seconds':[times[0],times[-1]],'right_wrist_path_m':float(np.linalg.norm(np.diff(right,axis=0),axis=1).sum()),'left_wrist_path_m':float(np.linalg.norm(np.diff(left,axis=0),axis=1).sum()),
            'object_centroid_path_m':float(np.linalg.norm(np.diff(centers,axis=0),axis=1).sum()),'selected_contact_positive_rows':int(np.count_nonzero(np.asarray(force)>0)),
            'left_wrist_distance_min_median_max_m':np.quantile(dl,[0,.5,1]).tolist(),'right_wrist_distance_min_median_max_m':np.quantile(dr,[0,.5,1]).tolist()},
        'cpu_peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'inputs':inputs,'archive':common.artifact(out/'original_attempt_archive_manifest.json'),
        'limitations':c['limitations']+['Original process was interrupted during terminal audit after motion closed. This separately recorded CPU recovery is not an uninterrupted completed worker or a new policy trial.',
            'Ratio consistency alone does not establish stable identity, manipulation or personalization causality. Task, physical and motion/contact diagnostics remain separate.']}
    common.write(out/'summary.json',result)
    print(json.dumps({k:result[k] for k in ('clip_id','execution_status','task_success','physical_quality','persona_constraints_pass','feature_value','full_trace_rows','cpu_peak_rss_bytes')}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True);p.add_argument('--plan-sha256',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();recover(a.plan.resolve(),a.plan_sha256,a.out.resolve())
