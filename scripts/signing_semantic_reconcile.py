"""Reconcile all 100 IDs without promoting diagnostics to semantic acceptance."""
import json,datetime,os
from pathlib import Path
from check_signing_semantics import evaluate,sha,ROOT
BASE=ROOT/'outputs/claims/B12_B13_semantic_20261019'
def atomic(p,v):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2)+'\n');os.replace(t,p)
def main():
 state=json.loads((BASE/'progress.json').read_text());out=BASE/'per_id';out.mkdir(exist_ok=True)
 for i,rec in state['records'].items():
  try:result=evaluate(rec.get('legacy_diagnostic_path'),int(i))
  except Exception as e:result=dict(id=int(i),semantic_status='BLOCKED',acceptance='NOT_ACCEPTED',reason='Evidence validation: '+repr(e))
  atomic(out/(i+'.json'),result);rec.update(semantic_status=result['semantic_status'],acceptance='NOT_ACCEPTED',semantic_report=str(out/(i+'.json')),reason=result['reason'])
  state['heartbeatUTC']=datetime.datetime.now(datetime.timezone.utc).isoformat();state['currentID']=int(i);atomic(BASE/'progress.json',state)
 state['currentID']=None;state['strict_counts']={b:{status:sum(r['batch']==b and r['semantic_status']==status for r in state['records'].values()) for status in ['PASS','FAIL','NOT_VALIDATED','NOT_EVALUATED','BLOCKED']} for b in ['B12','B13']};atomic(BASE/'progress.json',state)
 print(json.dumps(state['strict_counts']))
if __name__=='__main__':main()
