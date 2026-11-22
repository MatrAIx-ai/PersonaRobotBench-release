#!/usr/bin/env python3
"""Sequential bounded native sensor acquisition for an existing <=100 cohort."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from actionsense_native_interval import ROOT, artifact, checked, extract_interval, select_sample


def verify_existing(report_path, manifest, sample):
    r=json.loads(Path(report_path).read_text())
    if (r.get('status')!='ACQUIRED_NATIVE_INTERVAL_RELIABILITY_UNVERIFIED'
            or any(r[k]!=sample[k] for k in ('sample_id','user_id','action'))
            or r.get('target_clock')!='released_native_position_epoch' or r.get('camera_alignment') is not None
            or r.get('existing_body_reproduction',{}).get('passed') is not True):
        raise ValueError('Existing extraction does not match native-clock contract')
    if checked(r['source_manifest'])!=Path(manifest).resolve():raise ValueError('Existing manifest differs')
    checked(r['existing_body_export']); checked(r['output'])
    checked(r['script']); checked(r['range_reader_implementation'])
    if r['source_url']!=sample['provenance']['xsens']['source_url']:raise ValueError('Existing source recording differs')
    # Revalidate arrays, per-recording label mapping, clock and original body.
    import numpy as np
    from actionsense_native_interval import verify_released_body, segment_names
    _,meta,_,times,joints,_=select_sample(manifest,sample['sample_id'])
    with np.load(r['output']['path'],allow_pickle=False) as z:
        labels=z['segment_names'].tolist();native=z['target_native_epoch_s']
        source_rows=z['segment_positions_cm_native_row_indices']
        first,last=meta['source_frame_range_half_open']
        selection=np.where((source_rows>=first)&(source_rows<last))[0]
        if not np.array_equal(source_rows[selection],np.arange(first,last)):raise ValueError('Native selected rows differ')
        if not np.array_equal(z['segment_positions_cm_epoch_s'][selection],native):raise ValueError('Native clocks differ')
        verify_released_body(native,z['segment_positions_cm'][selection],times,joints,meta['source_epoch_range_half_open'][0])
        if labels!=segment_names(r['streams']['segment_positions_cm']['attributes'],3)[:len(labels)]:
            raise ValueError('Per-recording segment mapping differs')
    return r


def batch(manifest, base, progress, final):
    manifest,base,progress,final=map(lambda p:Path(p).resolve(),(manifest,base,progress,final))
    if final.exists():raise FileExistsError('Final evidence already exists; do not overwrite')
    samples=json.loads(manifest.read_text())['samples']
    if not 1<=len(samples)<=100 or len({s['sample_id'] for s in samples})!=len(samples):
        raise ValueError('Require at most100 unique existing rows')
    started=time.perf_counter();rows=[]
    report={'schema_version':1,'status':'RUNNING_SOURCE_ACQUISITION_ONLY','manifest':artifact(manifest),
        'started_utc':datetime.now(timezone.utc).isoformat(),'script':artifact(__file__),
        'extractor':artifact(ROOT/'scripts/actionsense_native_interval.py'),
        'selected_samples':len(samples),'rows':rows,'gpu_jobs':0,'paid_api_calls':0,
        'concurrency':1,'per_sample_transfer_cap_bytes':64*1024**2,
        'camera_registration_established':False,'humanoid_replay_produced':False,
        'physical_task_success':'NOT_EVALUATED'}
    progress.parent.mkdir(parents=True,exist_ok=True)
    def save_progress():
        tmp=progress.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2)+'\n');tmp.replace(progress)
    for sample in samples:
        tick=time.perf_counter();sid=sample['sample_id'];out=base/sid/'attempt01';evidence=out/'extraction.json'
        row={k:sample[k] for k in ('sample_id','user_id','action')}
        reused=evidence.is_file()
        try:
            result=verify_existing(evidence,manifest,sample) if reused else extract_interval(manifest,sid,out)
            if not reused:verify_existing(evidence,manifest,sample)
            row.update(status='PASS_NATIVE_SOURCE_BINDING_ONLY',reused_verified_existing=reused,
                evidence=artifact(evidence),output=result['output'],body_segments=result['body_segments'],
                finger_segments=result['finger_segments'],target_clock=result['target_clock'],
                camera_alignment=result['camera_alignment'],source_url=result['source_url'],
                actual_downloaded_this_run_bytes=0 if reused else result['http']['received_bytes'],
                original_extraction_download_bytes=result['http']['received_bytes'],
                extraction_seconds=result['elapsed_seconds'],
                quaternion_norm_max_deviation=result.get('quaternion_norm_max_deviation'),
                hand_numerical_diagnostics=result.get('hand_numerical_diagnostics'),
                source_reliability_status='UNVERIFIED_RELEASED_GLOVE_SENSOR_ESTIMATES')
        except Exception as e:
            row.update(status='FAIL',error=f'{type(e).__name__}: {e}',output_directory=str(out),
                       failed_output_preserved=True,reused_verified_existing=False)
        row['batch_elapsed_seconds']=time.perf_counter()-tick;rows.append(row)
        report.update(completed_samples=len(rows),passed=sum(r['status'].startswith('PASS') for r in rows),
                      failed=sum(r['status']=='FAIL' for r in rows))
        save_progress();print(f'{len(rows)}/{len(samples)} {sid} {row["status"]} {row["batch_elapsed_seconds"]:.2f}s',flush=True)
    report.update(status='PASS_SOURCE_ACQUISITION_ONLY_RELIABILITY_UNVERIFIED' if report['failed']==0 else 'PARTIAL_SOURCE_ACQUISITION',
        completed_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.perf_counter()-started,
        total_actual_downloaded_this_run_bytes=sum(r.get('actual_downloaded_this_run_bytes',0) for r in rows),
        total_output_npz_bytes=sum(r.get('output',{}).get('bytes',0) for r in rows),
        limitations=['Only native source intervals are acquired; no robot/scene/replay progress is implied.',
            'Recorded sensor variation/finiteness does not prove tracking accuracy. Preserve unreliable hands.',
            'The old176-frame C01 sample remains separate: it has a different camera-target contract.',
            'All100 source intervals are8seconds; remote reads remain bounded and no fullsession is retained.',
            'Some heading metadata lists63names when data has23segments; truncate only to actual released data width.',
            'Target timing is actual native body position epoch, never a synthetic22fps camera grid.'])
    final.parent.mkdir(parents=True,exist_ok=True)
    with final.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
    save_progress();return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,default=ROOT/'manifests/actionsense.json')
    p.add_argument('--base',type=Path,default=ROOT/'data/pilot/actionsense/native100')
    p.add_argument('--progress',type=Path,default=ROOT/'outputs/expansion100_actionsense_native/progress.json')
    p.add_argument('--final',type=Path,default=ROOT/'reports/expansion100_actionsense_native_stage02.json')
    a=p.parse_args();r=batch(a.manifest,a.base,a.progress,a.final)
    raise SystemExit(0 if r['failed']==0 else 1)


if __name__=='__main__':main()
