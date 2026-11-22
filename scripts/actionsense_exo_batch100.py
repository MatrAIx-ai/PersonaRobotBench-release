#!/usr/bin/env python3
"""Acquire up to100 indexed C01 intervals sequentially with per-clip limits.

No source identity replacement, whole-session download, GPU inference, scene
alignment or manifest mutation. Existing successful intervals are hash-verified;
failed attempts remain failed and are never silently retried or overwritten.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from actionsense_exo_interval import ROOT, artifact, checked, choose_coverage, sha256, timestamp_matrix
from actionsense_hand_sensor import nearest_alignment


def validate_acquisition(path, manifest, sample):
    path=Path(path).resolve();r=json.loads(path.read_text())
    if (r.get('status')!='PASS_PREPARED_EXACT_RELEASED_C01_INTERVAL'
            or any(r.get(k)!=sample[k] for k in ('sample_id','user_id','action'))
            or r.get('timestamp_clock')!='unix_epoch' or r.get('full_local_clip_decoded') is not True):
        raise ValueError('Require a successful exact-identity epoch-bound source input')
    if Path(r['source_manifest']).resolve()!=Path(manifest).resolve() or r['source_manifest_sha256']!=sha256(manifest):
        raise ValueError('Source manifest binding changed')
    checked(r['script']);checked(r['official_index'])
    descriptor=path.with_name('selected_cameras_1.json')
    if json.loads(descriptor.read_text())!=r:raise ValueError('Prepared descriptor and evidence differ')
    interval=sample['provenance']['xsens']['source_epoch_range_half_open']
    if r['source_epoch_interval_half_open']!=interval:raise ValueError('Sample source interval changed')
    selected,a,ns,first,last=choose_coverage(r['recording_candidates'],*interval)
    if len(r['views'])!=1:raise ValueError('Need one real C01 view')
    v=r['views'][0]
    if (v['camera_id']!='C01' or v['source_url']!=selected['video_url']
            or v['source_frame_range_half_open']!=[first,last]
            or f'_experiment_{sample["user_id"]}/' not in v['source_url']):
        raise ValueError('Selected camera coverage/participant mismatch')
    for field in ['video','selected_timestamps','timestamps']:
        checked({'path':v[field+'_file'],'sha256':v[field+'_sha256']})
    with np.load(v['selected_timestamps_file'],allow_pickle=False) as z:
        if not (np.array_equal(z['source_epoch_seconds'],a[first:last,0])
                and np.array_equal(z['source_nanoseconds'],a[first:last,1])
                and np.array_equal(z['source_frame_index'],np.arange(first,last))):
            raise ValueError('Selected frame clock differs from official timestamps')
    if r['frame_count']!=last-first or int(v['video_probe']['nb_read_frames'])!=last-first:
        raise ValueError('Clip frame coverage differs')
    http=r['video_http']
    if (http['read_bytes']>128*1024**2 or http['max_read_bytes']!=128*1024**2
            or http.get('server_closed') is not True or http.get('errors')
            or http.get('bind_address')!='127.0.0.1' or http.get('cookie_or_auth_headers_recorded') is not False):
        raise ValueError('Bounded loopback acquisition contract failed')
    align=r.get('native_clock_alignment')
    if not align or align.get('spatial_camera_to_xsens_alignment_established') is not False or align.get('poses_resampled') is not False:
        raise ValueError('Require explicit native clock-only alignment')
    native_report=json.loads(checked(align['native_extraction']).read_text())
    if any(native_report[k]!=sample[k] for k in ('sample_id','user_id','action')):
        raise ValueError('Native motion belongs to a different sample')
    with np.load(checked(align['native_npz']),allow_pickle=False) as z:
        times=z['segment_positions_cm_epoch_s']
        nearest,errors=nearest_alignment(times,ns[first:last].astype(float)/1e9)
    with np.load(checked(align['mapping']),allow_pickle=False) as z:
        if not (np.array_equal(z['camera_epoch_ns'],ns[first:last])
                and np.array_equal(z['camera_source_frame_indices'],np.arange(first,last))
                and np.array_equal(z['native_position_array_nearest_indices'],nearest)
                and np.array_equal(z['native_minus_camera_time_error_s'],errors)):
            raise ValueError('Native/camera nearest-time mapping differs')
    return r


def batch(manifest,base,progress,final,logs):
    manifest,base,progress,final,logs=map(lambda p:Path(p).resolve(),(manifest,base,progress,final,logs))
    if final.exists():raise FileExistsError('Final report preserved; use a new final path')
    samples=json.loads(manifest.read_text())['samples']
    if not 1<=len(samples)<=100 or len({s['sample_id'] for s in samples})!=len(samples):
        raise ValueError('Require a unique bounded manifest cohort')
    start=time.perf_counter();rows=[]
    report={'schema_version':1,'status':'RUNNING_SOURCE_C01_ACQUISITION_ONLY','manifest':artifact(manifest),
        'script':artifact(__file__),'extractor':artifact(ROOT/'scripts/actionsense_exo_interval.py'),
        'started_utc':datetime.now(timezone.utc).isoformat(),'selected_samples':len(samples),'rows':rows,
        'gpu_jobs':0,'paid_api_calls':0,'per_clip_application_read_cap_bytes':128*1024**2,
        'per_timestamp_download_cap_bytes':8*1024**2,'concurrency':1,
        'spatial_registration':'NOT_ATTEMPTED','foreground_masks':'NOT_ATTEMPTED',
        'source_scene_geometry':'NOT_ATTEMPTED','table_object_reconstruction':'NOT_ATTEMPTED',
        'humanoid_replay':'NOT_ATTEMPTED','personalized_goal_state_task_success':'NOT_EVALUATED'}
    progress.parent.mkdir(parents=True,exist_ok=True);logs.mkdir(parents=True,exist_ok=True)
    def persist():
        tmp=progress.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2)+'\n');tmp.replace(progress)
    for sample in samples:
        tick=time.perf_counter();sid=sample['sample_id'];output=base/sid/'exo_attempt01'
        evidence=output/'input_evidence.json';reused=evidence.exists()
        row={k:sample[k] for k in ('sample_id','user_id','action')}
        try:
            if not reused:
                logfile=logs/f'{sid}.log'
                if logfile.exists():raise FileExistsError('Prior acquisition log preserved')
                command=[sys.executable,str(ROOT/'scripts/actionsense_exo_interval.py'),'--manifest',str(manifest),
                         '--sample',sid,'--output',str(output)]
                with logfile.open('x') as stream:
                    result=subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,timeout=360)
                row['process_returncode']=result.returncode;row['log']=artifact(logfile)
                if result.returncode!=0:raise RuntimeError(f'Acquisition exited{result.returncode}; inspect retained evidence/log')
            r=validate_acquisition(evidence,manifest,sample);v=r['views'][0];align=r['native_clock_alignment']
            row.update(status='PASS_C01_NATIVE_CLOCK_BOUND_SOURCE_ONLY',reused_verified_existing=reused,
                evidence=artifact(evidence),descriptor=artifact(evidence.with_name('selected_cameras_1.json')),
                source_url=v['source_url'],source_frame_range_half_open=v['source_frame_range_half_open'],
                timestamp_clock=r['timestamp_clock'],selected_first_epoch_ns=v['selected_first_epoch_ns'],
                selected_last_epoch_ns=v['selected_last_epoch_ns'],source_fps=r['source_fps'],frames=r['frame_count'],
                video=artifact(v['video_file']),video_bytes=r['output_video_bytes'],
                selected_timestamps=artifact(v['selected_timestamps_file']),native_clock_alignment=align,
                original_application_read_bytes=r['video_http']['read_bytes'],
                actual_application_read_this_run_bytes=0 if reused else r['video_http']['read_bytes'],
                actual_timestamp_download_this_run_bytes=0 if reused else sum(c['downloaded_this_run_bytes'] for c in r['recording_candidates']),
                spatial_registration='NOT_ATTEMPTED',mask_or_scene_objects='NOT_ATTEMPTED',
                extraction_seconds=r['elapsed_seconds'])
        except Exception as exc:
            row.update(status='FAIL',error=f'{type(exc).__name__}: {exc}',output_directory=str(output),
                evidence=artifact(evidence) if evidence.exists() else None,failed_output_preserved=True,
                alternative_user_or_video_substituted=False)
        row['batch_elapsed_seconds']=time.perf_counter()-tick;rows.append(row)
        report.update(completed_samples=len(rows),passed=sum(r['status'].startswith('PASS') for r in rows),
                      failed=sum(r['status']=='FAIL' for r in rows))
        persist();print(f'{len(rows)}/{len(samples)} {sid} {row["status"]} {row["batch_elapsed_seconds"]:.2f}s',flush=True)
    report.update(status='PASS_C01_SOURCE_INPUTS_ONLY' if not report['failed'] else 'PARTIAL_C01_SOURCE_INPUTS_ONLY',
        completed_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.perf_counter()-start,
        video_frames=sum(r.get('frames',0) for r in rows),video_bytes=sum(r.get('video_bytes',0) for r in rows),
        actual_application_read_this_run_bytes=sum(r.get('actual_application_read_this_run_bytes',0) for r in rows),
        actual_timestamp_download_this_run_bytes=sum(r.get('actual_timestamp_download_this_run_bytes',0) for r in rows),
        limitations=['Source stage only;100 clips are not100 scenes or robot replays.',
            'Source identity/action/persona remain in per-clip source_sample copied from released manifest.',
            'No full AVI retained; cap is application reads, not an exact wire-byte meter.',
            'Missing/ambiguous epoch coverage or range/clock failure staysFAIL; no unrelated video substitution.',
            'Equal epoch clocks do not establish camera extrinsics, measured geometry or hardware synchronization accuracy.',
            'All source pixels were H264-transcoded; precise original released frame indices/epoch timestamps are retained.'])
    final.parent.mkdir(parents=True,exist_ok=True)
    with final.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
    persist();return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,default=ROOT/'manifests/actionsense.json')
    p.add_argument('--base',type=Path,default=ROOT/'data/v2d/actionsense100')
    p.add_argument('--progress',type=Path,default=ROOT/'outputs/expansion100_actionsense_exo/progress100.json')
    p.add_argument('--final',type=Path,default=ROOT/'reports/expansion100_actionsense_exo_stage02.json')
    p.add_argument('--logs',type=Path,default=ROOT/'outputs/expansion100_actionsense_exo/logs100')
    a=p.parse_args();r=batch(a.manifest,a.base,a.progress,a.final,a.logs)
    raise SystemExit(0 if r['failed']==0 else 1)


if __name__=='__main__':main()
