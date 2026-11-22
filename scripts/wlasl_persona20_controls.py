"""One original zero-model WLASL positive, only to recover missing measured calibration.

This does not claim a newly repeated full negative qualification. Original task
thresholds, native control actions and physics remain unchanged. Each frozen
package executes once and reports failure without a retry.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import types

ROOT=Path('/home/haichao/code/PersonaRobotBench-source-adapter-repair-20261113')
def helper(path=None):
    p=Path(path or ROOT/'scripts/wlasl_persona20.py');m=types.ModuleType('_w20_control_helper');m.__file__=str(p);exec(compile(p.read_bytes(),str(p),'exec'),m.__dict__);return m
def freeze(catalog,number,out):
    w=helper();w.frozen();out=Path(out).resolve();w.require(not out.exists(),'Fresh control package required');out.mkdir(parents=True)
    row=next(x for x in w.read(catalog)['rows']if x['clip_id']==number);w.require(row['status'].startswith('SOURCE_ELIGIBLE'),'Ineligible source')
    c=w.read(row['contract']['path']);w.require(c['controls_required']['positive']=='PASS','No original positive role')
    sys.path[:0]=[str(w.FROZEN/'scripts'),str(w.FROZEN)]
    from components_runtime import resolve_runtime
    runtime=resolve_runtime(w.FROZEN)
    files={str(p):w.sha(p)for base in ['scripts','persona_bridge','persona_robot_bench','motion_player']for p in (w.FROZEN/base).rglob('*.py')if p.is_file()}
    for p in [Path(row['contract']['path']),w.FROZEN/'manifests/wlasl.json',w.FROZEN/'motion_player/index.json']:files[str(p)]=w.sha(p)
    shutil.copyfile(ROOT/'scripts/wlasl_persona20.py',out/'helper.py');shutil.copyfile(__file__,out/'dispatcher.py')
    files[str(out/'helper.py')]=w.sha(out/'helper.py');files[str(out/'dispatcher.py')]=w.sha(out/'dispatcher.py')
    plan=dict(schema='wlasl20.recover_positive.v1',clip_id=number,source=c['source_condition'],contract=row['contract'],mode='positive',native_output=str(out/'native'),active_timeout_s=300,queue_timeout_s=21600,cleanup_grace_s=30,runtime=runtime.record(),source_files=files,helper=str(out/'helper.py'),original_control_labels=c['controls_required'],new_models=0,scope='One original positive calibration only; full task qualification is not newly asserted from this role.')
    w.write(out/'plan.json',plan);return plan
def execute(path):
    path=Path(path).resolve();out=path.parent
    raw=json.loads(path.read_bytes());w=helper(raw['helper']);w.frozen()
    def verify():
        for p,h in raw['source_files'].items():w.require(w.sha(p)==h,'Frozen control producer changed: '+p)
    verify();w.require(not(out/'launch.json').exists()and not Path(raw['native_output']).exists(),'Exactly one calibration attempt')
    sys.path[:0]=[str(w.FROZEN/'scripts'),str(w.FROZEN)]
    from components_runtime import resolve_runtime
    from persona_bridge.v2d_run import _call
    runtime=resolve_runtime(w.FROZEN);w.require(runtime.record()==raw['runtime'],'Changed runtime')
    cmd=[str(runtime.python),'-B','-m','persona_bridge.v2d_sign_run','--native-launcher','--number',str(raw['clip_id']),'--mode','positive','--contract',raw['contract']['path'],'--out',raw['native_output']]
    w.write(out/'launch.json',dict(pid=os.getpid(),command=cmd,plan=w.artifact(path),started_at=datetime.now(timezone.utc).isoformat(),new_models=0))
    try:
        _call(cmd,w.FROZEN,runtime.environment(w.FROZEN),out/'native_launcher.log',300,start_marker=Path(raw['native_output'])/'physics.log',queue_timeout=21600,cleanup_grace_s=30)
        verify()
        # Independent CPU reconstruction runs in a fresh process, with no SDK.
        w.logged([str(w.PYTHON),'-B',raw['helper'],'calibrate','--native',raw['native_output'],'--out',str(out/'calibration')],out/'calibration.log',cwd=w.ROOT,timeout=300)
        verify();status=dict(status='MEASURED_ORIGINAL_POSITIVE_CALIBRATION_PASS',clip_id=raw['clip_id'],calibration=w.artifact(out/'calibration/calibration.json'),new_models=0)
    except BaseException as exc:
        status=dict(status='CALIBRATION_FAILED_RETAINED_NO_RETRY',clip_id=raw['clip_id'],error=type(exc).__name__+': '+str(exc),new_models=0)
    w.write(out/'result.json',status);return status
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['freeze','execute']);p.add_argument('--catalog',type=Path);p.add_argument('--id',type=int);p.add_argument('--out',type=Path);p.add_argument('--plan',type=Path);a=p.parse_args()
    r=freeze(a.catalog,a.id,a.out)if a.stage=='freeze'else execute(a.plan);print(json.dumps({k:v for k,v in r.items()if k!='source_files'},indent=2))
if __name__=='__main__':main()
