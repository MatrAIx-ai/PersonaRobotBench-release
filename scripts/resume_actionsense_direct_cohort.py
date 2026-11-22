#!/usr/bin/env python3
"""Preserve stopped AS state and classify the reviewed non-CFR capture clock.

No source clock or gate changes, retries, renderer work or GPU jobs. The affected
source remains FAIL for this CFR route; other compatible samples may continue.
"""
from __future__ import annotations
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import shutil
import numpy as np
from batch100_actionsense_direct import read,checked,fresh,artifact,lock,utc,validate,load_records,GOOD

KNOWN_SAMPLE='S00_split2_label016'


def clock_failure(native_evidence):
    r=read(checked(native_evidence))
    with np.load(checked(r['motion']),allow_pickle=False) as z:
        ns=z['source_camera_epoch_ns'];times=z['timestamps_seconds'];ids=z['source_frame_indices']
    if (ns.dtype.kind not in 'iu' or len(ns)!=r['frames'] or not np.all(np.diff(ns)>0)
            or not np.array_equal(times,(ns-ns[0])/1e9) or not np.all(np.diff(ids)==1)):
        raise ValueError('Not the reviewed valid-epoch/non-CFR compatibility failure')
    error=float(abs(times-np.arange(len(times))/22.).max())
    if error<=.001:
        raise ValueError('Source actually passes unchanged1ms gate; cannot mark non-CFR')
    return {'source_evidence':native_evidence,'motion':r['motion'],'frames':len(ns),
        'max_abs_epoch_to_nominal_s':error,'original_gate_s':.001,'source_frame_ids_consecutive':True,
        'source_epochs_unchanged':True,'gate_relaxed':False}


def migrate(old,new,plan):
    old,new,plan=map(lambda p:Path(p).resolve(),(old,new,plan))
    if new.exists():raise FileExistsError('Use a fresh resume state')
    old_plan=checked(read(old/'plan_binding.json'));before=read(old_plan);after=read(plan)
    for key in ('schema','manifest','samples','sample_count','stages','lanes','fit_gates'):
        if before[key]!=after[key]:raise ValueError('Resume cannot change source cohort or gates: '+key)
    for ref in after['scripts'].values():checked(ref)
    failed=checked(read(old/'STOP_SYSTEM_FAILURE.json')['record']);record=read(failed)
    if (record.get('sample_id')!=KNOWN_SAMPLE or record.get('stage')!='prepare-hands'
            or record.get('status')!='FAIL' or record.get('failure_kind')!='SYSTEM_OR_UNCLASSIFIED_FAILURE'
            or record.get('returncode')!=1 or record.get('output_report') is not None):
        raise ValueError('Only the reviewed source capture clock failure can migrate')
    if 'ValueError: Capture epoch/CFR disagreement exceeds the unchanged 1ms limit' not in checked(record['log']).read_text():
        raise ValueError('Original failure log does not match the reviewed source error')
    proof=clock_failure(record['native_source_quality']['source_evidence'])
    copies=[]
    with ExitStack() as stack:
        for lane in after['lanes']:
            if not stack.enter_context(lock(old/f'{lane}_worker.lock')):
                raise ValueError('Old queue still running; cannot snapshot state')
        for row in after['samples']:
            records=load_records(old,row)
            if any(v['status']=='RUNNING' for v in records.values()):raise ValueError('Old claimed stage not finished')
            for stage,value in records.items():
                path=old/row['sample_id']/f'{stage}.json'
                for key in ('log','output_report'):
                    if value.get(key):checked(value[key])
                if value['status']==GOOD:validate(stage,read(checked(value['output_report'])),row)
                elif value.get('failure_kind')=='SYSTEM_OR_UNCLASSIFIED_FAILURE' and path!=failed:
                    raise ValueError('Additional unknown failure requires independent review')
                copies.append(path)
        new.mkdir(parents=True)
        fresh(new/'plan_binding.json',artifact(plan));rows=[]
        for path in copies:
            dest=new/path.relative_to(old);dest.parent.mkdir(parents=True,exist_ok=True)
            if path==failed:
                corrected={**record,'failure_kind':'SOURCE_NON_CFR_CLOCK',
                    'previous_queue_record':artifact(path),'revalidation':proof,'resume_plan':artifact(plan),
                    'resumed_source_status':'BLOCKED_PENDING_DISTINCT_TIMESTAMP_PRESERVING_VFR_ROUTE',
                    'source_retimed':False,'new_inference_or_gpu_jobs':0}
                fresh(dest,corrected)
            else:shutil.copy2(path,dest)
            rows.append({'original':artifact(path),'new':artifact(dest),'bytes_identical':path.read_bytes()==dest.read_bytes()})
        result={'status':'PASS_PRESERVED_NON_CFR_SOURCE_FAILURE_RESUME','created_utc':utc(),
            'old_plan':artifact(old_plan),'new_plan':artifact(plan),'old_stop_preserved':artifact(old/'STOP_SYSTEM_FAILURE.json'),
            'old_failed_record_preserved':artifact(failed),'source_clock_diagnosis':proof,'records':rows,
            'migrated_records':len(rows),'changed_record_count':sum(not r['bytes_identical'] for r in rows),
            'script':artifact(__file__),'new_gpu_or_inference_jobs':0,'source_gate_relaxed':False,
            'underlying_source_or_outputs_modified':False,'primary_metric':'NOT_EVALUATED'}
        fresh(new/'resume_evidence.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--old-state',type=Path,required=True)
    p.add_argument('--new-state',type=Path,required=True);p.add_argument('--plan',type=Path,required=True)
    a=p.parse_args();r=migrate(a.old_state,a.new_state,a.plan);print(json.dumps({'status':r['status'],'records':r['migrated_records'],'changed':r['changed_record_count']}))
