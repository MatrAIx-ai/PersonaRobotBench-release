"""User-authorized truncation of the existing WLASL20 scheduler to its first10.

Never edits a frozen worker, criterion, request, action or historical selection.
Collects already-launched335 and launches only339 once. Task/persona FAIL counts
remain valid; no replacement source or model retry is selected from outcomes.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import types

ROOT=Path('/home/haichao/code/PersonaRobotBench-source-adapter-repair-20261113')
EXPECTED=[313,314,317,319,320,322,329,333,335,339]
PYTHON=Path('/home/haichao/code/PersonaRobotBench/.venv-isaac6-v2d/bin/python')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def art(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))
def require(ok,msg):
    if not ok:raise ValueError(msg)
def write(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x')as f:json.dump(value,f,indent=2);f.write('\n')
def select_prefix(selection):
    ids=selection['selected_ids'];require(len(ids)==len(set(ids))==20,'Original twenty-source selection missing')
    require(ids[:10]==EXPECTED,'User-selected original-order prefix differs')
    return list(ids[:10])
def assert_excluded_unlaunched(base,selection):
    for number in selection['selected_ids'][10:]:
        require(not(base/f'clip{number}_run01/launch.json').exists(),'Post-limit source already launched: '+str(number))
def authorize_launch(number,base,selection):
    select_prefix(selection);assert_excluded_unlaunched(base,selection)
    require(number==339,'Only original tenth source339 may be newly launched by this scheduler')
    require(not(base/f'clip{number}_run01/launch.json').exists(),'Original source already launched; no retry')

def official_summary(full,manifest):
    rows=[r for r in full['rows']if r['clip_id']in EXPECTED]
    require([r['clip_id']for r in rows]==EXPECTED,'Canonical row order differs')
    result={k:v for k,v in full.items()if k not in ('rows','selected_ids','selection','source_subject','complete_rows','persona_pass','task_pass','physical_pass','new_executions','model_calls_new')}
    result.update(schema='wlasl10.sample_results.v1',rows=rows,selected_ids=EXPECTED,selection=art(manifest),historical_twenty_selection=full['selection'],source_subject='Released WLASL user4 only;10 source cases are not10 independent people.',complete_rows=sum(r['execution_status']=='COMPLETED_VALID'for r in rows),persona_pass=sum(r['persona_constraints_pass']is True for r in rows),task_pass=sum(r['task_success']is True for r in rows),physical_pass=sum(r['physical_quality']is True for r in rows),new_executions=sum(r['new_executions']for r in rows),model_calls_new=sum((r['model_calls']or 0)for r in rows if not r['reused_prior_trial']),official_scope='User reduced target to original first10, without filtering outcomes; excluded10 are historical preparations only.')
    return result

def run(base,out,scope_receipt,scope_sha):
    base=Path(base).resolve();out=Path(out).resolve();scope_receipt=Path(scope_receipt).resolve()
    require(sha(scope_receipt)==scope_sha,'Scope authorization receipt changed')
    receipt=read(scope_receipt);selection=read(base/'suite01/selection.json');ids=select_prefix(selection)
    require(receipt['official_selected_ids']==ids and receipt['selection_proof']==art(base/'suite01/selection.json'),'Foreign scope/selection')
    require(receipt['status']=='ORIGINAL_OUTER_SCHEDULER_STOPPED_ACTIVE335_UNAFFECTED','Original scheduler still live')
    for row in receipt['stopped_processes']:
        p=Path(f"/proc/{row['pid']}/stat")
        require(not p.exists()or p.read_text().split()[2]=='Z','Old scheduler/publisher remains active')
    assert_excluded_unlaunched(base,selection)
    require((base/'clip335_run01/launch.json').exists(),'Original335 launch absent; do not replace it')
    out.mkdir(exist_ok=False)
    source=ROOT/'scripts/wlasl_persona20_collect.py';raw=source.read_bytes();collector=types.ModuleType('_scope10_retained_collector');collector.__file__=str(source);exec(compile(raw,str(source),'exec'),collector.__dict__)
    pins={**receipt['original_live_capture']['source_pins'],str(source):sha(source),str(Path(__file__).resolve()):sha(__file__),str(scope_receipt):scope_sha}
    manifest=ROOT/'reports/v2d_persona20_20261114/wlasl/official10_selection01.json'
    write(manifest,dict(schema='wlasl.user_fixed_original_prefix_selection.v1',selected_ids=ids,historical_selected20=selection['selected_ids'],historical_selection=art(base/'suite01/selection.json'),scope_authorization_receipt=art(scope_receipt),model_outcomes_used=False,criterion_or_prior_actions_changed=False,already_validated314=True,reason='Explicit user reduction from20 to10. Original first10 retained; task/persona FAIL is not excluded.',excluded_ids=selection['selected_ids'][10:]))
    state=dict(status='FINISHING_EXISTING335_THEN_ONCE339_ONLY',selected_ids=ids,source_pins=pins,actuals=[],errors=[],new_launches_by_this_scheduler=0)
    def intact():
        for p,h in pins.items():require(sha(p)==h,'Pinned scheduler/input changed: '+p)
        assert_excluded_unlaunched(base,selection)
    counter=0
    def publish():
        nonlocal counter
        intact();counter+=1;fullpath=out/f'historical20_readonly_{counter:02d}.json';collector.collect(base,fullpath);summary=official_summary(read(fullpath),manifest)
        target=out/f'official10_{counter:02d}.json';write(target,summary);canonical=ROOT/'reports/v2d_persona20_20261114/wlasl/sample_results.json';temp=canonical.with_suffix('.scope10.tmp');temp.write_bytes(target.read_bytes());temp.replace(canonical)
        state['canonical']=art(canonical);state['valid_scored']=summary['complete_rows'];state['persona_pass']=summary['persona_pass'];temp=out/'state.tmp';temp.write_text(json.dumps(state,indent=2)+'\n');temp.replace(out/'state.json');print(json.dumps({k:state[k]for k in ('status','valid_scored','persona_pass','new_launches_by_this_scheduler')}),flush=True)
    def call(args,name,timeout):
        intact()
        with(out/name).open('x')as log:completed=subprocess.run([str(PYTHON),'-B',*map(str,args)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=timeout)
        require(completed.returncode==0,'Bounded step failed; retained log '+name);intact()
    publish()
    for number in (335,339):
        package=base/f'clip{number}_run01';state['active']=number
        try:
            intact();plan=read(package/'plan.json');require(plan['clip_id']==number,'Foreign original frozen plan')
            require(sha(package/'frozen_worker.py')==plan['input_hashes'][str(package/'frozen_worker.py')],'Frozen worker differs')
            if number==339:
                authorize_launch(number,base,selection);call([package/'frozen_worker.py','execute','--plan',package/'plan.json'],f'launch{number}.log',60);state['new_launches_by_this_scheduler']+=1
            while True:
                intact();batch=package/'actual/batch.json'
                if batch.exists()and read(batch)['status']=='COMPLETED':break
                time.sleep(10)
            if not(package/'score/result.json').exists():call([package/'frozen_worker.py','score','--plan',package/'plan.json'],f'score{number}.log',600)
            dest=ROOT/f'results/v2d_persona20/wlasl/clip{number}_attempt01'
            if not(dest/'retention_manifest.json').exists():call([ROOT/'scripts/wlasl_persona20_archive.py','--plan',package/'plan.json','--out',dest],f'archive{number}.log',600)
            result=read(package/'score/result.json');state['actuals'].append(dict(clip_id=number,status='SCORED',result=art(package/'score/result.json'),task_success=result['task_success'],persona_constraints_pass=result['persona_constraints_pass'],physical_quality=result['physical_quality'],model_calls=result['model_calls']))
        except Exception as exc:
            state['errors'].append(dict(clip_id=number,error=type(exc).__name__+': '+str(exc),original_package=str(package),retry=False))
        publish()
    state.update(status='OFFICIAL_FIRST10_ATTEMPTS_RETAINED_NO_FURTHER_LAUNCH',active=None);publish();write(out/'summary.json',state)
    return state

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--scope-receipt',type=Path,required=True);p.add_argument('--scope-sha256',required=True);a=p.parse_args();run(a.base,a.out,a.scope_receipt,a.scope_sha256)
if __name__=='__main__':main()
