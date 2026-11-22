#!/usr/bin/env python3
"""Authenticate a closed native passive probe and expose its measured baseline.

This is an auxiliary engineering readback, never a successful task/model trial.
"""
import argparse
import gzip
import json
from pathlib import Path
import sys
import numpy as np


def review(folder,producer,number):
    sys.path.insert(0,str(producer/'scripts'))
    import arctic_frozen_control_launcher as frozen
    read=lambda p:json.loads(Path(p).read_text())
    plan=read(folder/'plan.json');m=folder/'producer_manifest.json'
    assert frozen.artifact(m)==plan['manifest']
    manifest=frozen.read_manifest(m,plan['manifest']['sha256'])
    job_path=folder/'no_action_job/job.json';job=read(job_path)
    frozen.verify_receipt(manifest,folder/'executed_origins.json',job)
    guard_path=folder/'guard01/guard.json';guard=read(guard_path)
    assert guard['status']=='exited' and guard['child_exit_code']==0 and guard['stop_reason'] is None
    episode=folder/'no_action_episode';report_path=episode/'verification.json';report=read(report_path)
    assert report['number']==number and report['mode']=='no_action' and report['model_calls']==0
    assert report['physical_execution_completed'] and report['job']==frozen.artifact(job_path)
    assert job['candidate_spec']==plan['candidate']
    trace=episode/'trace.jsonl.gz';assert frozen.artifact(trace)['sha256']==report['trace_sha256']
    baseline=None;count=0;maximum=0.;previous=-float('inf')
    with gzip.open(trace,'rt') as stream:
        for line in stream:
            row=json.loads(line);count+=1
            assert row['t']>previous and row['contact_measurements_valid'] and not any(row['object_sleep_states'].values())
            previous=row['t']
            if row['t']<1.-1e-6:continue
            bodies={k:v for k,v in row['bodies'].items() if k.startswith('/World/Object/')}
            assert len(bodies)==2
            if baseline is None:baseline=(row['t'],bodies)
            for k,b in bodies.items():
                for field in ('position_m','quaternion_wxyz'):
                    maximum=max(maximum,float(np.max(np.abs(np.asarray(b[field])-baseline[1][k][field]))))
    assert count==report['trace_frames'] and baseline is not None and abs(baseline[0]-1)<1e-6
    stationary=maximum<1e-4
    result=dict(status=('PASS_OWN_OBJECT_PASSIVE_NATIVE_READBACK_ONLY' if stationary else 'STATIC_TRANSFER_REJECTED_OBJECT_NOT_SETTLED'),number=number,raw_rows=count,all_rows_valid_awake=True,
      baseline_time_s=baseline[0],body_poses=baseline[1],max_after_one_second_pose_component_change=maximum,
      guard=frozen.artifact(guard_path),verification=frozen.artifact(report_path),trace=frozen.artifact(trace),job=frozen.artifact(job_path),
      executed_origins=frozen.artifact(folder/'executed_origins.json'),author=frozen.artifact(__file__),model_calls=0,
      original_task=report['strict_task_outcome'],physical_quality=report['physical_quality']['status'],qualification=False,
      static_transfer_admitted=stationary,static_pose_component_limit=1e-4,
      static_limit_scope='Conservative CPU static-transfer screen only; original native task and physical checker unchanged',
      source_persona_outcome='NOT_VALIDATED')
    out=folder/'passive_readback_review.json'
    with out.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(dict(status=result['status'],number=number,rows=count,maximum_pose_component_change=maximum)))
    if not stationary:raise SystemExit(2)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--folder',type=Path,required=True);p.add_argument('--producer',type=Path,required=True);p.add_argument('--number',type=int,required=True)
    a=p.parse_args();review(a.folder.resolve(),a.producer.resolve(),a.number)
