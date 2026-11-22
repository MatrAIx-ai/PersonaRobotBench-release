#!/usr/bin/env python3
"""Finish the frozen ActionSense20 cohort after its first real smoke is scored.

Sequential and resumable: completed results and launched attempts are never
replaced. A valid model FAIL is retained; an interface/provider failure stops
new launches. The native runner owns the shared GPU lock and active timeout.
"""
import argparse
import json
from pathlib import Path
import time

import actionsense_persona20 as pilot
from actionsense_persona20_runtime import install_compatible_command
from actionsense_persona20_pacing_v2 import score as score_pacing
from actionsense_persona20_archive import bundle,verify as verify_bundle


def run(cohort):
    install_compatible_command()
    cohort=Path(cohort).resolve()
    smoke=pilot.read(cohort/'clip101/persona_result_v2.json')
    pilot.require(smoke['status']=='SCORED' and smoke['actual_request_context_exact'],
                  'First real source-conditioned smoke must be fully scored')
    selection=pilot.read(cohort/'selection.json')
    for row in selection['cases']:
        path=Path(row['plan']);out=path.parent;plan=pilot.read(path)
        pilot.verify(plan)
        result=out/'persona_result.json'
        if result.exists():
            if not(out/'persona_result_v2.json').exists():score_pacing(path)
            retained=pilot.ROOT/f'results/v2d_persona20/actionsense/clip{plan["clip_id"]}_attempt01'
            if not retained.exists():bundle(path,retained)
            else:verify_bundle(retained)
            print(json.dumps(dict(clip_id=row['clip_id'],status='PRESERVED_EXISTING_RESULT')),flush=True)
            continue
        pilot.require((out/'preflight.json').exists(),'Finish CPU preflight before bulk')
        launch=out/'launch.json'
        if not launch.exists():
            receipt=pilot.execute(path)
            print(json.dumps(dict(clip_id=row['clip_id'],status='LAUNCHED_ONCE',pid=receipt['pid'])),flush=True)
        actual=Path(plan['actual_run']);batch=actual.parent/'batch.json'
        # Native timeout excludes shared-lock queue wait; this outer waiter does
        # not fabricate a result or rerun an expired/failed native attempt.
        deadline=time.monotonic()+8*3600
        while True:
            state=pilot.read(batch) if batch.exists() else {}
            if state.get('completed_cases',0) and state.get('status')=='COMPLETED':break
            if time.monotonic()>deadline:raise RuntimeError('No terminal batch record within8h; inspect original attempt, no retry')
            time.sleep(5)
        native=pilot.read(actual/'run.json')
        if native.get('status')!='COMPLETED' or native.get('valid_executions')!=1:
            blocked=out/'batch_stop.json'
            if not blocked.exists():pilot.write(blocked,dict(status='STOPPED_ON_INTERFACE_FAILURE',clip_id=row['clip_id'],run=pilot.artifact(actual/'run.json'),reason=native.get('reason')))
            raise RuntimeError('Native episode not valid; remaining cases not launched')
        pilot.score(path)
        result=score_pacing(path)
        print(json.dumps({k:result[k] for k in ('clip_id','status','task_success','persona_constraints_pass','physical_quality','model_calls')}),flush=True)
        pilot.require(result['status']=='SCORED','Persona feature unmeasurable; inspect before another launch')
        bundle(path,pilot.ROOT/f'results/v2d_persona20/actionsense/clip{plan["clip_id"]}_attempt01')
    return dict(status='ALL20_COMPLETED',cohort=str(cohort))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(run(args.cohort)),flush=True)
