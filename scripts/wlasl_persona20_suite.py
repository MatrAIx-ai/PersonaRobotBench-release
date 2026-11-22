"""Bounded sequential WLASL20 coordinator: calibration, one model/source, retention.

Only original zero-model positives recover absent neutral traces. Selection is
ascending source ID after source/physical-reference eligibility, never model
success. Original314 is explicitly reused, not counted as another execution.
"""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import time
import sys
import types

ROOT=Path('/home/haichao/code/PersonaRobotBench-source-adapter-repair-20261113')
def load():
    p=ROOT/'scripts/wlasl_persona20.py';m=types.ModuleType('_w20_suite');m.__file__=str(p);exec(compile(p.read_bytes(),str(p),'exec'),m.__dict__);return m
def run(catalog,base,out):
    w=load();base=Path(base).resolve();out=Path(out).resolve();w.require(not out.exists(),'Fresh coordinator receipt folder');out.mkdir(parents=True)
    tools=[ROOT/'scripts'/name for name in ('wlasl_persona20.py','wlasl_persona20_controls.py','wlasl_persona20_archive.py','wlasl_persona20_suite.py')]
    pins={str(p):w.sha(p)for p in tools};pins[str(Path(catalog).resolve())]=w.sha(catalog)
    def intact():
        for p,h in pins.items():w.require(w.sha(p)==h,'Coordinator source changed')
    state=dict(status='CALIBRATING',started_at=datetime.now(timezone.utc).isoformat(),source_pins=pins,selection_rule='Ascending own-source ID; skip only source eligibility or measured original-positive calibration incompatibility; no model outcomes consulted',calibrations=[],selected_ids=[],actuals=[],errors=[])
    def checkpoint():
        temp=out/'live.tmp';temp.write_text(json.dumps(state,indent=2));temp.replace(out/'live.json')
    def call(args,log,timeout=22000):
        intact();w.logged([str(w.PYTHON),'-B',*map(str,args)],log,cwd=ROOT,timeout=timeout);intact()
    catalog_rows=w.read(catalog)['rows'];eligible=[r for r in catalog_rows if r['status'].startswith('SOURCE_ELIGIBLE')]
    existing={}
    for name in ['calibration_computer_forearm02','calibration_computer31601','calibration_thin35101','calibration_mother37101','calibration_bowling39301']:
        p=base/name/'calibration.json'
        if p.exists():existing[w.digest(w.read(p)['mechanics'])]=p
    groups={}
    for row in eligible:groups.setdefault(row['mechanics_sha256'],[]).append(row)
    ready={};blocked={}
    for mech,rows in groups.items():
        ids=[r['clip_id']for r in rows];number=ids[0];state['active']=dict(stage='calibration',ids=ids);checkpoint();intact()
        cal=existing.get(mech)
        if cal is None:
            package=base/f'control{number}_run01'
            if not(package/'plan.json').exists():call([ROOT/'scripts/wlasl_persona20_controls.py','freeze','--catalog',catalog,'--id',number,'--out',package],out/f'control{number}_freeze.log')
            if (package/'launch.json').exists()and not(package/'result.json').exists():
                while not(package/'result.json').exists():time.sleep(10)
            elif not(package/'result.json').exists():
                call([package/'dispatcher.py','execute','--plan',package/'plan.json'],out/f'control{number}_execute.log')
            report=w.read(package/'result.json')
            if report['status']=='MEASURED_ORIGINAL_POSITIVE_CALIBRATION_PASS':cal=Path(report['calibration']['path'])
            else:
                blocked.update({i:dict(reason='Original-positive calibration unavailable; original failed evidence retained',receipt=w.artifact(package/'result.json'))for i in ids})
                state['calibrations'].append(dict(ids=ids,status='BLOCKED',receipt=w.artifact(package/'result.json')));checkpoint();continue
        c=w.read(cal);w.require(w.digest(c['mechanics'])==mech,'Foreign calibration mechanics')
        for p,h in c['input_hashes'].items():w.require(w.sha(p)==h,'Changed calibration evidence')
        applicable=[r['feature']for r in w.read(rows[0]['source_rules']['path'])if c['features']['right'][r['feature']]>=.15]
        if not applicable:blocked.update({i:dict(reason='All neutral axes below unchanged MIN_AXIS_MOTION .15',calibration=w.artifact(cal))for i in ids})
        else:ready.update({i:cal for i in ids})
        state['calibrations'].append(dict(ids=ids,status='REFERENCE_READY'if applicable else'BLOCKED_DEGENERATE',calibration=w.artifact(cal),applicable_features=applicable));checkpoint()
    selected=sorted(ready)[:20];state.update(selected_ids=selected,blocked=blocked,status='PREPARING',active=None);checkpoint()
    w.require(len(selected)==20,'Fewer than20 defensible source/reference-compatible cases; no criteria relaxation')
    w.write(out/'selection.json',dict(selected_ids=selected,blocked=blocked,ordered_source_eligible_ids=[r['clip_id']for r in eligible],calibrations=state['calibrations'],rule=state['selection_rule'],model_outcomes_used=False,already_validated314=True))
    # Root requested the additional313 before any model batch; its actual is
    # already running. It must be terminal and independently measurable first.
    first=base/'clip313_run01';w.require(313 in selected and 314 in selected,'Missing fixed first/pilot')
    while w.read(first/'actual/batch.json')['status']!='COMPLETED':time.sleep(10)
    if not(first/'score/result.json').exists():call([first/'frozen_worker.py','score','--plan',first/'plan.json'],out/'first313_score.log',600)
    state['status']='EXECUTING_ONCE_PER_SELECTED_SOURCE';checkpoint()
    for number in selected:
        intact();state['active']=dict(stage='model_actual',clip_id=number);checkpoint()
        if number==314:
            pilot=w.PILOT/'result.json';r=w.read(pilot);state['actuals'].append(dict(clip_id=314,status='REUSED_ALREADY_PROSPECTIVE_VALIDATED',result=w.artifact(pilot),task_success=r['task_success'],persona_constraints_pass=r['persona_constraints_pass'],physical_quality=r['physical_quality'],model_calls=r['model_calls'],new_executions=0,criterion_unchanged=True));checkpoint();continue
        package=base/f'clip{number}_run01'
        try:
            if not(package/'plan.json').exists():call([ROOT/'scripts/wlasl_persona20.py','prepare','--catalog',catalog,'--id',number,'--calibration',ready[number],'--out',package],out/f'prepare{number}.log',900)
            if not(package/'launch.json').exists():call([package/'frozen_worker.py','execute','--plan',package/'plan.json'],out/f'launch{number}.log',60)
            while True:
                batch=package/'actual/batch.json'
                if batch.exists()and w.read(batch)['status']=='COMPLETED':break
                time.sleep(10)
            if not(package/'score/result.json').exists():call([package/'frozen_worker.py','score','--plan',package/'plan.json'],out/f'score{number}.log',600)
            dest=ROOT/f'results/v2d_persona20/wlasl/clip{number}_attempt01'
            if not(dest/'retention_manifest.json').exists():call([ROOT/'scripts/wlasl_persona20_archive.py','--plan',package/'plan.json','--out',dest],out/f'archive{number}.log',600)
            r=w.read(package/'score/result.json');state['actuals'].append(dict(clip_id=number,status='SCORED',result=w.artifact(package/'score/result.json'),retention=w.artifact(dest/'retention_manifest.json'),task_success=r['task_success'],persona_constraints_pass=r['persona_constraints_pass'],physical_quality=r['physical_quality'],model_calls=r['model_calls'],native_actions=r['native_actions'],new_executions=1))
        except Exception as exc:
            state['actuals'].append(dict(clip_id=number,status='ERROR_RETAINED_NO_RETRY',error=type(exc).__name__+': '+str(exc),package=str(package),task_success=None,persona_constraints_pass=None,physical_quality=None,new_executions=int((package/'launch.json').exists())))
        checkpoint()
    state.update(status='ALL20_ORIGINAL_ATTEMPTS_RETAINED',active=None,finished_at=datetime.now(timezone.utc).isoformat());checkpoint();w.write(out/'summary.json',state);return state
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--catalog',type=Path,required=True);p.add_argument('--base',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();r=run(a.catalog,a.base,a.out);print(json.dumps({'status':r['status'],'selected':r['selected_ids'],'actuals':len(r['actuals'])}))
if __name__=='__main__':main()
