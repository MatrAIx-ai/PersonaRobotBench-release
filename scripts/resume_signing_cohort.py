#!/usr/bin/env python3
"""Migrate a stopped queue after the specific inferred-status validator fix.

Never edit old state, its STOP marker, failed record, or underlying model output.
Revalidate the already computed native report/FK; no inference/GPU runs here.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import shutil
from batch100_signing_cohort import ORDER,GOOD,read,checked,fresh,validate_output,records_for,utc
from batch100_signing import artifact
from humanoid_source_retarget import load_humanoid_tracks

KNOWN_SAMPLE='12318';KNOWN_STAGE='humanoid-inferred'
KNOWN_ERROR='ValueError: Inferred fit must retain PARTIAL status'

def migrate(old,new,plan):
    old,new,plan=map(lambda p:Path(p).resolve(),(old,new,plan))
    if new.exists():raise FileExistsError('Use a fresh migration destination')
    old_plan=checked(read(old/'plan_binding.json'));before=read(old_plan);after=read(plan)
    for key in ('schema','datasets','samples','sample_count','source_manifests','excluded_completed_samples','stage_driver'):
        if before[key]!=after[key]:raise ValueError('Resume cannot change cohort/source policy: '+key)
    checked(after['cohort_driver']);checked(after['stage_driver'])
    for ref in after['source_manifests']:checked(ref)
    stop=read(old/'STOP_SYSTEM_FAILURE.json');failed=checked(stop['record']);record=read(failed)
    if (record.get('sample_id')!=KNOWN_SAMPLE or record.get('stage')!=KNOWN_STAGE or record.get('error')!=KNOWN_ERROR
            or record.get('failure_kind')!='SYSTEM_OR_UNCLASSIFIED_FAILURE' or record.get('returncode')!=0):
        raise ValueError('Resume adapter only addresses the exact reviewed status mismatch')
    row=next(r for r in after['samples'] if r['dataset']=='wlasl' and r['sample_id']==KNOWN_SAMPLE)
    evidence=checked(record['output_report']);result=read(evidence)
    validate_output(KNOWN_STAGE,result,row,None)
    tracks=load_humanoid_tracks(evidence)
    if tracks.frame_count!=row['source_frame_count'] or tracks.metadata['sample_id']!=KNOWN_SAMPLE:raise ValueError('Independent full source/FK verification mismatch')
    copies=[]
    for sample in after['samples']:
        states=records_for(old,sample)
        if any(r['status']=='RUNNING' for r in states.values()):raise ValueError('Old worker still running; wait for a consistent state snapshot')
        for stage,value in states.items():
            source=old/sample['dataset']/sample['sample_id']/f'{stage}.json'
            for key in ('output_report','log','source_video'):
                if value.get(key):checked(value[key])
            if value.get('failure_kind')=='SYSTEM_OR_UNCLASSIFIED_FAILURE' and source!=failed:raise ValueError('Additional system failure requires separate review')
            copies.append(source)
    new.mkdir(parents=True)
    fresh(new/'plan_binding.json',artifact(plan));migrated=[]
    for source in copies:
        dest=new/source.relative_to(old);dest.parent.mkdir(parents=True,exist_ok=True)
        if source==failed:
            corrected={**record,'status':'PARTIAL_MODEL_INFERRED_COMPLETION','failure_kind':None,
                'previous_failed_queue_record':artifact(source),'previous_error_preserved':record['error'],
                'revalidation_utc':utc(),'revalidation_scope':'generic status describes endpoint fit, not source observability; explicit offscreen inference config and original gates/FK independently verified',
                'inference_rerun':False,'full_frame_fk_checked':tracks.frame_count,'error':None,
                'resume_plan':artifact(plan),'primary_metric':'NOT_EVALUATED'}
            fresh(dest,corrected)
        else:shutil.copy2(source,dest)
        migrated.append({'original':artifact(source),'new':artifact(dest),'bytes_identical':source.read_bytes()==dest.read_bytes()})
    report={'status':'PASS_CPU_REVALIDATED_RESUME_STATE','created_utc':utc(),'old_plan':artifact(old_plan),'new_plan':artifact(plan),
        'old_stop_preserved':artifact(old/'STOP_SYSTEM_FAILURE.json'),'old_failed_record_preserved':artifact(failed),
        'underlying_fit_preserved':artifact(evidence),'independent_fk_source_frames':tracks.frame_count,
        'queue_records':migrated,'migrated_records':len(migrated),'new_gpu_or_inference_jobs':0,
        'changed_record_count':sum(not r['bytes_identical'] for r in migrated),'script':artifact(__file__),
        'primary_metric':'NOT_EVALUATED','source_observability':'PARTIAL_MODEL_INFERRED_COMPLETION'}
    fresh(new/'resume_evidence.json',report);return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--old-state',type=Path,required=True);p.add_argument('--new-state',type=Path,required=True);p.add_argument('--plan',type=Path,required=True)
    a=p.parse_args();r=migrate(a.old_state,a.new_state,a.plan);print(json.dumps({'status':r['status'],'records':r['migrated_records'],'changed':r['changed_record_count'],'fk_frames':r['independent_fk_source_frames']}))
