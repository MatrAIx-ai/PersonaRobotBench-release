#!/usr/bin/env python3
"""Preserve stopped AS state and classify the reviewed nonunit sensor orientation.

No normalization, source repair, gate changes, retries or GPU jobs. The affected
source remains FAIL; other sensor-compatible samples may continue.
"""
from __future__ import annotations
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import shutil
import numpy as np
from batch100_actionsense_direct import read,checked,fresh,artifact,lock,utc,validate,load_records,GOOD

KNOWN_SAMPLE='S02_split2_label016'


def orientation_failure(extraction_evidence):
    report=read(checked(extraction_evidence))
    with np.load(checked(report['output']),allow_pickle=False) as z:
        q=z['segment_orientations_wxyz'];names=z['segment_names'].tolist()
    if q.ndim!=3 or q.shape[1:]!=(63,4) or not np.isfinite(q).all():
        raise ValueError('Not the reviewed finite native orientation failure')
    norms=np.linalg.norm(q,axis=-1);bad=~np.isclose(norms,1,atol=1e-4)
    if not bad.any():raise ValueError('Source passes original unit quaternion gate')
    return {'extraction':extraction_evidence,'motion':report['output'],
        'nonunit_quaternions':int(bad.sum()),'zero_quaternions':int((norms<1e-12).sum()),
        'max_norm_error':float(abs(norms-1).max()),
        'affected_segments':{names[i]:int(bad[:,i].sum()) for i in range(63) if bad[:,i].any()},
        'normalized_or_filled':False,'source_values_unchanged':True,'gate_relaxed':False}


def migrate(old,new,plan):
    old,new,plan=map(lambda p:Path(p).resolve(),(old,new,plan))
    if new.exists():raise FileExistsError('Use a fresh resume state')
    old_plan=checked(read(old/'plan_binding.json'));before=read(old_plan);after=read(plan)
    for key in ('schema','manifest','samples','sample_count','stages','lanes','fit_gates'):
        if before[key]!=after[key]:raise ValueError('Resume cannot change source cohort or gates: '+key)
    for ref in after['scripts'].values():checked(ref)
    failed=checked(read(old/'STOP_SYSTEM_FAILURE.json')['record']);record=read(failed)
    if (record.get('sample_id')!=KNOWN_SAMPLE or record.get('stage')!='native-fit'
            or record.get('status')!='FAIL' or record.get('failure_kind')!='SYSTEM_OR_UNCLASSIFIED_FAILURE'
            or record.get('returncode')!=1 or record.get('output_report') is not None):
        raise ValueError('Only the reviewed source quaternion failure can migrate')
    if 'ValueError: Expected unit native wxyz orientations' not in checked(record['log']).read_text():
        raise ValueError('Original failure log does not match the reviewed source error')
    proof=orientation_failure(record['native_extraction'])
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
                corrected={**record,'failure_kind':'SOURCE_NATIVE_NONUNIT_ORIENTATION',
                    'previous_queue_record':artifact(path),'revalidation':proof,'resume_plan':artifact(plan),
                    'resumed_source_status':'BLOCKED_NATIVE_ORIENTATION_QUALITY_UNCHANGED',
                    'source_normalized_or_filled':False,'new_inference_or_gpu_jobs':0}
                fresh(dest,corrected)
            else:shutil.copy2(path,dest)
            rows.append({'original':artifact(path),'new':artifact(dest),'bytes_identical':path.read_bytes()==dest.read_bytes()})
        result={'status':'PASS_PRESERVED_NATIVE_ORIENTATION_FAILURE_RESUME','created_utc':utc(),
            'old_plan':artifact(old_plan),'new_plan':artifact(plan),'old_stop_preserved':artifact(old/'STOP_SYSTEM_FAILURE.json'),
            'old_failed_record_preserved':artifact(failed),'source_orientation_diagnosis':proof,'records':rows,
            'migrated_records':len(rows),'changed_record_count':sum(not r['bytes_identical'] for r in rows),
            'script':artifact(__file__),'new_gpu_or_inference_jobs':0,'source_gate_relaxed':False,
            'underlying_source_or_outputs_modified':False,'primary_metric':'NOT_EVALUATED'}
        fresh(new/'resume_evidence.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--old-state',type=Path,required=True)
    p.add_argument('--new-state',type=Path,required=True);p.add_argument('--plan',type=Path,required=True)
    a=p.parse_args();r=migrate(a.old_state,a.new_state,a.plan);print(json.dumps({'status':r['status'],'records':r['migrated_records'],'changed':r['changed_record_count']}))
