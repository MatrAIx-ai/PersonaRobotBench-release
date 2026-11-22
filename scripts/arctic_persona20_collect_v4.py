"""Explicitly retain406's zero-request startup ERROR beside its one actor attempt."""
import argparse
import json
from pathlib import Path
import arctic_persona_pilot as common
import arctic_persona20_collect_v3 as previous

ROOT=Path(__file__).resolve().parents[1]
RECOVERY=Path('/home/haichao/code/persona_pilot_staging/validation_runs/arctic_persona20_20261114/source406_startup_recovery01')

class ActorView:
    """Path enumeration view only; all returned evidence paths remain original."""
    def __init__(self,root,excluded):self.root,self.excluded=root,excluded
    def glob(self,pattern):return (p for p in self.root.glob(pattern) if not p.is_relative_to(self.excluded))

def checked_startup_error(results):
    receipt=RECOVERY/'retained_error_receipt.json';proof=json.loads(receipt.read_text())
    common.require(proof['model_requests']==proof['native_trace_rows']==0 and proof['original_error_preserved'] and proof['one_initialization_recovery_only'],'Not an authenticated zero-request startup error')
    old=json.loads(common.verify(proof['original_plan']).read_text());launch=json.loads(common.verify(proof['original_launch']).read_text())
    common.require(old['source']==406 and launch['plan']==proof['original_plan'],'Foreign startup source')
    original=results/'source406_01';common.require(Path(old['output_root'])==original,'Original output mismatch')
    for ref in proof['original_evidence']:common.verify(ref)
    run=original/'001_clip406_persona20/run.json';r=json.loads(run.read_text())
    common.require(r['status']=='ERROR' and r['valid_executions']==0,'Original ERROR was changed')
    native=run.parent/'arctic'
    common.require(not list((native/'job/spool').rglob('*')) and not list((native/'job/inference').glob('*/invocation.json')),'Original attempt contains actor requests')
    common.require(sorted(p.name for p in(native/'episode').iterdir())==['execution_started.json'],'Original attempt contains motion')
    new=json.loads((RECOVERY/'model_plan.json').read_text());launched=json.loads((RECOVERY/'launch_receipt.json').read_text())
    common.require(launched['plan']==common.artifact(RECOVERY/'model_plan.json') and new['startup_recovery']==common.artifact(receipt),'New attempt is not the exact authorized recovery')
    common.require(new['source']==406 and Path(new['output_root'])==results/'source406_02','Recovery identity mismatch')
    return original,dict(clip_id=406,status='ERROR',valid_executions=0,model_calls=0,run=common.artifact(run),startup_recovery_receipt=common.artifact(receipt),reason='Native get_dof_limits TSS abort before any model request or trace; preserved separately, not a scored FAIL')

def collect(contracts,results):
    if not (RECOVERY/'launch_receipt.json').exists():return previous.collect(contracts,results)
    old,error=checked_startup_error(results)
    report=previous.collect(contracts,ActorView(results,old));report['schema']='arctic.persona20.sample_results/4'
    row=next(r for r in report['rows']if r['clip_id']==406)
    row['prior_infrastructure_attempts']=[error]
    row['attempt_selection_rule']='Only explicitly authorized zero-request/zero-motion startup recovery; never discard a scored outcome.'
    report['retained_infrastructure_errors']=[error]
    report['original_reports_modified']=False
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--contracts',type=Path,default=ROOT/'reports/v2d_persona20_20261114/arctic/source_contracts01');p.add_argument('--results',type=Path,default=ROOT/'results/v2d_persona20/arctic');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    common.require(not a.out.exists(),'Fresh status required');report=collect(a.contracts.resolve(),a.results.resolve());common.write(a.out.resolve(),report);print(json.dumps({k:v for k,v in report.items()if k not in('rows','retained_infrastructure_errors')}))
