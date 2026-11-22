"""Rebuild truthful local handoff tables from the locked authoritative ledger.

Pending cases remain pending. This reporter never changes completion rules or
case dispositions. Publication is deliberately outside its responsibilities.
"""
import csv,fcntl,hashlib,io,json,subprocess
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
from full_plan_state import ROOT,BASE,write

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 with (BASE/'state.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);ledger=json.loads((BASE/'ledger.json').read_text());plan=json.loads((BASE/'plan.json').read_text());classes=json.loads((BASE/'classes.json').read_text())
 records=ledger['records'];expected={str(n) for ids in plan['batches'].values() for n in ids};assert set(records)==expected and len(records)==150
 counts=Counter(r['state'] for r in records.values());terminal={'TASK_PASS_REVIEW_READY','TASK_FAIL_DIAGNOSED','EXTERNAL_BLOCKED'};pending=[int(n) for n,r in records.items() if r['state'] not in terminal];head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip();now=datetime.now(timezone.utc).isoformat()
 columns=['id','batch','class_key','state','task_success','source_persona','source_fidelity','internal_todo','artifacts','sha256']
 rows=[]
 for n in sorted(records,key=int):
  r=records[n];row={k:r.get(k,'') for k in columns};row['id']=int(n)
  for k in ['internal_todo','artifacts','sha256']:row[k]=json.dumps(row[k],ensure_ascii=False,sort_keys=True)
  rows.append(row)
 for name,batch in [('all150.csv',None),('B12_results.csv','B12'),('B13_results.csv','B13'),('B09_reconciled.csv','B09')]:
  selected=[r for r in rows if batch is None or r['batch']==batch];assert len(selected)==(150 if batch is None else 50)
  buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=columns);w.writeheader();w.writerows(selected);(BASE/name).write_text(buf.getvalue())
 summary=dict(status='IN_PROGRESS_NOT_FINAL_HANDOFF' if pending else 'ALL_CASES_DISPOSED_REQUIRES_COMPLETION_VALIDATION',utc=now,head=head,total=150,counts=dict(counts),pending_ids=sorted(pending),publication='LOCAL_ONLY_NOT_SENT',source_persona='N/A unless independent per-case evidence supports otherwise',scope='Authored measured robot tasks; not full language recognition, original scene reconstruction or reviewer formal DONE.',b09_617='Current selected repaired three-condition evidence supersedes historical failure in this report only; historical files retained.',classes=classes,ledger_sha256=sha(BASE/'ledger.json'))
 write(BASE/'summary.json',summary)
 (BASE/'summary.md').write_text(f"# {'进行中，尚未完成全量交付' if pending else '全部案例已有结论，待完成门禁核验'}\n\nUTC {now}; HEAD `{head}`.\n\n共150项：{counts.get('TASK_PASS_REVIEW_READY',0)}项 authored TaskPASS* 待审，{counts.get('TASK_FAIL_DIAGNOSED',0)}项实测失败已诊断，{counts.get('EXTERNAL_BLOCKED',0)}项外部阻塞，{len(pending)}项仍未完成。\n\nPASS*仅指披露配置下的已定义机器人任务。原始场景/源动作保真度、一般语言识别和 source persona 分列，不能据此声称全批正式DONE。B09/617采用已验证修复后的三个条件，历史失败保留。\n\n逐项证据、SHA、剩余内部工作见all150.csv、ledger.json；各类源定义和控制门禁见classes.json及案例artifacts。未评估项不计入模型失败率。\n")
 base='e7a4c61be1510be3edd2fcecd6eb45695aa4a91d';patch=subprocess.check_output(['git','diff','--binary',base,'HEAD','--','scripts','tests'],cwd=ROOT);(BASE/'implementation.patch').write_bytes(patch)
 tracked=subprocess.check_output(['git','diff','--name-only',base,'HEAD','--','scripts','tests'],cwd=ROOT,text=True).splitlines();write(BASE/'implementation_patch_manifest.json',dict(base_commit=base,head=head,patch_sha256=sha(BASE/'implementation.patch'),tracked_source_files=tracked,scope='Single-base tracked scripts/tests patch including integrated B09/617 delta. Uncommitted/untracked coordinator work excluded until its local commit; regenerate at final handoff.'))
 (BASE/'PR_DRAFT.md').write_text(f"# Draft — authored task repair and measured signing acceptance\n\n**Not ready for submission: {len(pending)} cases remain unfinished.**\n\nAdds bounded physical signing controls, source-specific manual-form checkers, real subscription inference receipts, measured replay audits, and B09/617 reconciliation. Earlier default waivers are not current semantic acceptance. All failed attempts remain preserved.\n\nPatch base: `{base}`; current head: `{head}`. B09/617 changes are integrated into this same-base patch; no concatenation of incompatible patches. Validation and actual outcomes are per-case in `all150.csv` and the referenced class gates.\n\nNo push, PR creation, upload or team claim was performed. External destination authorization and reviewer acceptance remain separate from this local draft.\n")
 text=f"本地草稿，尚未发送。150项中通过待审{counts.get('TASK_PASS_REVIEW_READY',0)}，已诊断失败{counts.get('TASK_FAIL_DIAGNOSED',0)}，外部阻塞{counts.get('EXTERNAL_BLOCKED',0)}，待完成{len(pending)}。PASS*为披露配置下 authored task；不等同源人格/原始场景/语言总体有效性或团队DONE。617采用修复后真实三条件结果，旧失败留档。逐ID状态与证据见all150.csv。未完成ID不得提交DONE。\n"
 (BASE/'CLAIM_TABLE_UPDATE.txt').write_text(text);(BASE/'TEAM_REPORT.txt').write_text(text)
 bindings={}
 for n,r in records.items():
  for k,value in r.get('artifacts',{}).items():
   p=Path(value);p=p if p.is_absolute() else ROOT/p
   if p.is_file():bindings[str(p)]=sha(p)
 for name in ['summary.md','summary.json','all150.csv','B12_results.csv','B13_results.csv','B09_reconciled.csv','implementation.patch','implementation_patch_manifest.json','PR_DRAFT.md','CLAIM_TABLE_UPDATE.txt','TEAM_REPORT.txt','plan.json','classes.json','ledger.json']:
  bindings[str(BASE/name)]=sha(BASE/name)
 write(BASE/'evidence_manifest.json',dict(status=summary['status'],utc=now,sha256=bindings,scope='Current snapshot; regenerate and independently reconcile after remaining cases complete.'))
 print(json.dumps(dict(counts=dict(counts),pending=len(pending),head=head)))
if __name__=='__main__':main()
