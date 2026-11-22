"""List ledger IDs awaiting coordinator review with their measured outcome and review-file readiness."""
import json
from pathlib import Path
BASE=Path('/home/yixuan41/prb-B12-20261019/outputs/claims/full_plan_20261022')
L=json.loads((BASE/'ledger.json').read_text())['records']
for k in sorted(L,key=int):
 r=L[k]
 if r['state'] not in ['REPLAY_REVIEW_PENDING','FAIL_REPAIR_PENDING'] or not r.get('pending_attempt'):continue
 run=Path(r['pending_attempt']);run=run if run.is_absolute() else Path('/home/yixuan41/prb-B12-20261019')/run;res=run/'semantic_result/result.json';g=run/'actual_collider_guard/result.json';near=run/'job/evidence_review_attempt01'
 out=dict(id=int(k),state=r['state'],run=run.name,cls=r['class_key'])
 if res.exists():
  d=json.loads(res.read_text());out.update(result=d['authored_task_success'],failed=[t for t,v in d['terms'].items() if not v])
 elif (run/'failed_inference_audit.json').exists():out.update(result='FAIL_RUNTIME_ACTION')
 if g.exists():out['guard']=json.loads(g.read_text())['passed']
 out['render']=(near/'render_verification.json').exists();out['raw_sheet']=(run/'raw_review/sheet.png').exists();out['sheets']=(run/'raw_review/sheet.png').exists() and (near/'review_sheet.png').exists() if out['render'] else False
 print(json.dumps(out))
