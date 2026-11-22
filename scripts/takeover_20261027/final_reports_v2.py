"""Final local handoff deliverables for the 150-ID plan (takeover 2026-10-27/28).

Rebuilds every table from the locked ledger; never changes a disposition. Writes summary.md/json,
all150.csv, B12_results.csv, B13_results.csv, B09_reconciled.csv (with upstream source-resource
columns), class_registry.json, implementation.patch(+manifest), PR_DRAFT.md, CLAIM_TABLE_UPDATE.txt,
TEAM_REPORT.txt (Chinese, not sent) and evidence_manifest.json. Publication stays out of scope.
"""
import csv,fcntl,hashlib,io,json,subprocess,sys
from collections import Counter,defaultdict
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path('/home/yixuan41/prb-B12-20261019');BASE=ROOT/'outputs/claims/full_plan_20261022';sys.path.insert(0,str(ROOT/'scripts'))
from full_plan_state import write
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
TERMINAL={'TASK_PASS_REVIEW_READY','TASK_FAIL_DIAGNOSED','EXTERNAL_BLOCKED'}
BASE_COMMIT='e7a4c61be1510be3edd2fcecd6eb45695aa4a91d'
PRIOR_B09=Path('/home/yixuan41/prb-B09-20261019/outputs/claims/B09_full_20261019/summary.csv')
REPAIR_617='/home/yixuan41/prb-B09-20261019/outputs/claims/617_repair_20261019/summary.json'
REVIEW_NOTES={
 'autsl:sister':'Palm-toward-signer / fingers-up use a prospectively declared 45-degree cone (GO/ACELE use 0.8) because every collision-free chin contact on this robot needs 35-43 degrees of backward finger tilt (sister_v38/engineering_rationale38.json).',
 'wlasl:cow':'Twist amplitude about 63 degrees (source about 90); lowered-state cone margin about 3 degrees; lateral-plane twist and palm-toward-head lowering confusions are covered by CPU tests only.',
 'wlasl:book':'BOOK 9.0 keeps every BOOK8 term; closed pose uses a 4-degree V and 15-degree pinky-edge tilt inside unchanged tolerances on the mount28 connector, plus a wrist/forearm hull term (240 pairs).',
 'autsl:family':'Robot inner wrist = palmar half of the released wrist_yaw_link collision shell (palm-core patch contact is geometrically impossible without shell overlap); contact is 0-4 mm geometric, self-collision disabled.',
 'autsl:cry':'Eye-role proxies are released upper-rim head-shell points projected onto the convex collider (about 1.9 cm in front of the visible visor); single lowering read from the MEB double-arrowhead legend.',
 'wlasl:drink':'Mouth point is the committed lower-front head-shell proxy; short arc represented as one upward approach plus a 30-degree tip.',
 'wlasl:secretary':'Writing is defined as grip touching the palm then departing while gripped; scripted positive uses 12 steps / 14 s of the 12-action / 20 s budget.',
 'wlasl:who':'327 is semantically correct but fails the strict whole-episode guard by a 1.0 mm thumb/torso-hull overlap; no tolerance relaxed.',
 'autsl:hurry':'Models repeatedly hover the right pair closer than 0.3 hand span (hand_span_m is observable); diagnosed as planning, not interface.',
}
REVIEW_NOTES_ZH={
 'ABLA（autsl:sister）':'手掌朝向/手指向上用的是事先声明的 45° 锥（GO/ACELE 为 0.8），因为该机器人上所有无碰撞的下巴接触都需要手指后倾 35–43°（见 sister_v38/engineering_rationale38.json）。',
 'COW（wlasl:cow）':'扭转幅度约 63°（源约 90°），放下状态锥角裕量约 3°；侧向扭转和掌心朝头放下两种混淆只有 CPU 测试覆盖。',
 'BOOK（wlasl:book）':'BOOK 9.0 保留 BOOK 8 的全部条款；合书姿态在 mount28 连接件上用 4° V 形和 15° 小指侧倾（都在原容差内），并新增腕/前臂凸包条款（240 对）。',
 'AILE（autsl:family）':'机器人“内腕”定义为发布版 wrist_yaw_link 碰撞壳的掌侧一半（掌心核接触在不穿透壳的前提下几何上不可能）；接触为 0–4 mm 几何接触，自碰撞关闭。',
 'AGLAMAK（autsl:cry）':'眼部代理点是发布版头壳上沿点投影到凸碰撞体上（在可见面罩前约 1.9 cm）；按 MEB 双箭头图例读作一次下移。',
 'DRINK（wlasl:drink）':'嘴部点为已提交的头壳下前方代理点；短弧表示为一次上行接近加 30° 倾斜。',
 'SECRETARY（wlasl:secretary）':'“书写”定义为握笔手接触掌心后保持握持离开；脚本正控制用了 12 动作 / 20 s 预算中的 12 步 / 14 s，余量很小。',
 'WHO（wlasl:who）':'327 手语条款全对，但整段守卫检测到拇指与躯干凸包重叠 1.0 mm，按严格标准判失败，未放宽。',
 'ACELE（autsl:hurry）':'模型反复把右手悬停对放得比 0.3 手宽更近（hand_span_m 可观测），判定为规划问题而非接口问题。',
}
FAILURE_MODES_ZH={
 'ABLA':'10 例全部失败：两指手形都正确，但 8 例把手放在下巴下方的胸前、拇指压入躯干，没有到下巴接触点；另 2 例（241、262）随后请求的上抬端点超出求解器精度被拒。',
 'ACELE':'右手悬停对间距小于 0.3 手宽，或未探测的端点被有界求解器拒绝。',
 'AFIYET':'多数是未探测的腹部画圈端点被 IK 拒绝；完整执行的两例画圈位置过于靠前。',
 'ABI':'拇指向上手形正确，但手停在胸前、压入躯干，没有到下颌外壳点；其余为未探测端点被拒绝。',
 'AGIR':'4 例未探测的腹部端点被拒绝，2 例两手终点落在腹部带外侧。',
 'AGLAMAK':'235、255 通过；4 例手语条款全对但接触/下移时手与头壳或躯干凸包相交（2.6–12.6 mm），2 例 V 指尖没到双眼代理点且拇指压入躯干，1 例（295）下移端点被拒。',
 'AILE':'两手腕上下叠放或交叉，而不是从两侧合拢到内腕接触；两例（218、298）两次决策都花在探测上，手没有移动。',
 'AKILLI':'弯食指手形正确，但手没有进入右前额区域，或划动离开了头部区域。',
 'ACIKMAK 246':'手语条款全过，但整段物理守卫检测到手/身体穿透。',
 'COMPUTER':'底手位置不对，或画圈时与底臂/躯干相交；一例端点被拒绝。',
 'DRINK':'一例端点被拒绝；一例终点停在左脸颊旁，距嘴部代理 0.53 手宽（阈值 0.15）。',
 'SECRETARY 309':'握笔手没有接触左手掌，后续书写和下移条款连带失败。',
 'TALL / BEFORE / CHAIR / COW / WHO 327':'主要是未探测端点被有界 IK 拒绝（COW 两例都把扭转写成了够不到的平移）；CHAIR 326 规划路径穿过另一只手；WHO 327 为 1.0 mm 穿透（WHO 330 通过）。',
}
INFRA_ZH=[
 '223、246：Codex 账户额度用尽导致零推理（10-23），首次尝试保留，按原冻结命令在新目录重跑。',
 '283：Isaac 驱动进程在执行第二个决策时段错误（SIGSEGV，exit -11），该尝试未评分；已记录为基础设施失败并在新目录重跑。',
 'GPU 驱动：主机用户态已升级到 580.178.04，去掉旧的 580.159.03 固定，烟雾测试和画面检查通过后才继续调度。',
]
INFRA_EN=[
 '223 and 246: Codex account usage limit (2026-10-23) produced zero-inference attempts; preserved and rerun once under the identical frozen command.',
 '283: the Isaac driver process died with SIGSEGV (exit -11) while executing the second delivered decision; the unscored attempt is preserved with infrastructure_failure.json and rerun as attempt02.',
 'GPU driver: host userspace moved to 580.178.04; the stale 580.159.03 pin was removed only after a smoke episode and actual frame check passed.',
]
def test_line():
 log=BASE/'final_tests.log'
 if not log.is_file():return 'CPU tests: not recorded for this snapshot.'
 lines=log.read_text().splitlines();summary=next((x.strip() for x in reversed(lines) if any(w in x for w in [' passed',' failed',' error'])),'no pytest summary line');code=next((x.strip() for x in reversed(lines) if x.startswith('EXIT ')),'EXIT ?')
 base=BASE/'final_tests_baseline.json'
 note=f" The same {len(read(base)['failing_tests'])} failures reproduce at the base commit {BASE_COMMIT[:9]} in unchanged ActionSense/scale100 modules (raw datasets absent on this host, scipy API); see final_tests_baseline.json." if base.is_file() and read(base)['same_failures_at_base'] else ''
 return f'CPU tests (`pytest tests` with GPU hidden, final_tests.log): {summary} ({code}).'+note
def read(p):return json.loads(Path(p).read_text())
def episode_of(r):
 p=r.get('artifacts',{}).get('protocol')
 return str(Path(p).parent) if p else ''
def failed_terms(r):
 a=r.get('artifacts',{})
 for k in ['failure_diagnosis','case_review']:
  p=a.get(k)
  if p and Path(p).exists():
   d=read(p)
   if d.get('failed_terms'):return d['failed_terms']
   if d.get('rejected_action_events'):return ['FAIL_RUNTIME_ACTION']
 return []
def main():
 with (BASE/'state.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);ledger=read(BASE/'ledger.json');plan=read(BASE/'plan.json');classes=read(BASE/'classes.json')
 records=ledger['records'];expected={str(n) for ids in plan['batches'].values() for n in ids};assert set(records)==expected and len(records)==150
 counts=Counter(r['state'] for r in records.values());pending=sorted(int(n) for n,r in records.items() if r['state'] not in TERMINAL)
 head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip();now=datetime.now(timezone.utc).isoformat()
 up=read(BASE/'B09_upstream_source_evidence.json');upmap={str(x['id']):x for x in up['ids']}
 cols=['id','batch','class_key','state','task_success','physical_guard','designed_persona','source_persona','source_fidelity','criterion','episode','failed_terms','internal_todo','artifacts','sha256']
 prior={r['id']:r for r in csv.DictReader(PRIOR_B09.open())};repair617=read(REPAIR_617)
 def physics(n,r):
  if r['batch']=='B09':
   if n=='617':return 'PASS (617 repair: '+', '.join(c['condition']+' '+c['physical_quality'] for c in repair617['conditions'])+')'
   return prior[n]['physical_quality']
  g=r.get('artifacts',{}).get('body_guard')
  if g and Path(g).is_file():return 'PASS' if read(g).get('passed') else 'FAIL'
  return 'NOT_EVALUATED (no complete episode)' if r['state']=='TASK_FAIL_DIAGNOSED' else 'PENDING'
 rows=[]
 for n in sorted(records,key=int):
  r=records[n];c=classes.get(r['class_key'],{});row={k:r.get(k,'') for k in cols};row['id']=int(n)
  row['criterion']=c.get('criterion','');row['physical_guard']=physics(n,r);row['designed_persona']=r.get('designed_persona') or 'N/A';row['source_fidelity']=r.get('source_fidelity') or 'NOT_VALIDATED';row['episode']=episode_of(r);row['failed_terms']=json.dumps(failed_terms(r)) if r['state']=='TASK_FAIL_DIAGNOSED' else '[]'
  for k in ['internal_todo','artifacts','sha256']:row[k]=json.dumps(r.get(k,''),ensure_ascii=False,sort_keys=True)
  rows.append(row)
 def dump(name,sel,extra=None):
  buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=cols+(extra or []));w.writeheader()
  for x in sel:w.writerow(x)
  (BASE/name).write_text(buf.getvalue())
 dump('all150.csv',rows);dump('B12_results.csv',[x for x in rows if x['batch']=='B12']);dump('B13_results.csv',[x for x in rows if x['batch']=='B13'])
 # B09: reconcile the stale 2026-10-19 delivery table (kept unchanged) against the ledger and upstream resources.
 b09=[]
 for x in rows:
  if x['batch']!='B09':continue
  u=upmap[str(x['id'])];p=prior[str(x['id'])];y=dict(x);y['upstream_source_resources']=u['resolution'];y['upstream_commit']=up['upstream_commit'];y['upstream_replay_status']=json.dumps(u.get('upstream_replay_status') or u.get('replay_files_present'));y['upstream_locations']=json.dumps(u.get('upstream_artifact_locations') or u.get('upstream_bundle'))
  y.update(prior_b09_state=p['state'],prior_physical_quality=p['physical_quality'],prior_semantic_task=p['semantic_task'],preserved_prior_evidence=json.dumps([str(PRIOR_B09)]+([str(PRIOR_B09.parent/a) for a in json.loads(p['current_condition_attempts']).values()] if p['current_condition_attempts'] else [])))
  if x['id']==617:y['reconciliation']=f"SUPERSEDED: prior FINISHED_WITH_FAILURES (physical_quality FAIL from the stress grasp, 617_B_stress_attempt01-03, all preserved) replaced by 617_repair_20261019 COMPLETE617_REPAIR: fresh stress_B/nominal_A/nominal_B Astra Medium episodes pass task, object and physical quality under the unchanged frozen checker v3.0 ({REPAIR_617}). Upstream NTU bundle now delivered."
  elif p['state']=='BLOCKED_SOURCE_RESOURCES':y['reconciliation']='Authored walking task PASS* unchanged. Prior source-resource block (Gait3D SMPL frames absent on Rocky) is resolved upstream: selected SMPL frames and a kinematic source replay (status PASS) are tracked at the upstream commit. Source persona and source-motion fidelity stay NOT_VALIDATED.'
  else:y['reconciliation']=f"Consistent: prior {p['state']} -> {x['state']}; upstream NTU cohort59 bundle and replay files now delivered. Source persona NOT_VALIDATED."
  b09.append(y)
 dump('B09_reconciled.csv',b09,['upstream_source_resources','upstream_commit','upstream_replay_status','upstream_locations','prior_b09_state','prior_physical_quality','prior_semantic_task','reconciliation','preserved_prior_evidence'])
 # class registry
 per=defaultdict(lambda:dict(ids=[],pass_ids=[],fail_ids=[],pending_ids=[]))
 for n,r in records.items():
  e=per[r['class_key']];e['ids'].append(int(n));e['batch']=r['batch']
  (e['pass_ids'] if r['state']=='TASK_PASS_REVIEW_READY' else e['fail_ids'] if r['state']=='TASK_FAIL_DIAGNOSED' else e['pending_ids']).append(int(n))
 registry={};full=lambda p:Path(p) if Path(p).is_absolute() else ROOT/p
 for k,e in sorted(per.items()):
  c=classes.get(k,{});ent=dict(batch=e['batch'],ids=sorted(e['ids']),pass_ids=sorted(e['pass_ids']),fail_ids=sorted(e['fail_ids']),pending_ids=sorted(e['pending_ids']),criterion=c.get('criterion'))
  # The contracts/gates actually bound to each terminal episode, not the class's latest pointer.
  used=defaultdict(list)
  for n in e['ids']:
   a=records[str(n)].get('artifacts',{})
   if a.get('class_contract'):used[(a['class_contract'],a.get('class_control_gate'),a.get('class_physical_control_gate'))].append(int(n))
  ent['frozen_bindings']=[]
  for (cp,gp,pp),ids in used.items():
   b=dict(ids=sorted(ids),contract=str(full(cp)),contract_sha256=sha(full(cp)))
   cc=read(full(cp));b.update(version=cc.get('version'),language=cc.get('language'),gloss=cc.get('gloss'),checker_sha256=cc.get('checker_sha256'),driver_sha256=cc.get('driver_sha256'),budgets=cc.get('budgets'),source_url=cc.get('source_url'),source_hashes=cc.get('source_hashes'))
   for f,p in [('control_gate',gp),('physical_control_gate',pp)]:
    if p and full(p).is_file():b[f]=str(full(p));b[f+'_sha256']=sha(full(p));b[f+'_status']=read(full(p)).get('status')
   ent['frozen_bindings'].append(b)
  ent['source_annotation']=next((c[x] for x in ['source_annotation','candidate_source_annotation'] if c.get(x)),None)
  if not used:ent['note']='B09 records carry their own terminal evidence (no signing class contract); see B09_reconciled.csv and B09_upstream_source_evidence.json.' if e['batch']=='B09' else 'No class contract bound to any terminal record.'
  if k in REVIEW_NOTES:ent['reviewer_attention']=REVIEW_NOTES[k]
  registry[k]=ent
 write(BASE/'class_registry.json',dict(utc=now,head=head,classes=registry))
 ver=lambda v:', '.join(sorted({b['version'] for b in v['frozen_bindings'] if b.get('version')})) or v.get('criterion') or ''
 # implementation patch from the branch base (committed sources and tests only)
 patch=subprocess.check_output(['git','diff','--binary',BASE_COMMIT,'HEAD','--','scripts','tests'],cwd=ROOT);(BASE/'implementation.patch').write_bytes(patch)
 tracked=subprocess.check_output(['git','diff','--name-only',BASE_COMMIT,'HEAD','--','scripts','tests'],cwd=ROOT,text=True).splitlines()
 dirty=subprocess.check_output(['git','status','--porcelain','--','scripts','tests'],cwd=ROOT,text=True).splitlines()
 write(BASE/'implementation_patch_manifest.json',dict(base_commit=BASE_COMMIT,head=head,patch_sha256=sha(BASE/'implementation.patch'),files=len(tracked),tracked_source_files=tracked,uncommitted_scripts_tests=dirty,scope='Single-base scripts/tests patch: B12/B13 signing classes, integrated B09/617 delta (commit 2aeb0792e) and takeover tools (scripts/takeover_20261027/). Evidence outputs, .runtime, credentials and datasets excluded.'))
 B={b:Counter(records[str(n)]['state'] for n in ids) for b,ids in plan['batches'].items()}
 ids_by=lambda b,s:sorted(int(n) for n in plan['batches'][b] for n in [n] if records[str(n)]['state']==s)
 status='ALL_150_DISPOSED_REVIEW_PENDING' if not pending else 'IN_PROGRESS'
 summary=dict(status=status,utc=now,head=head,total=150,counts=dict(counts),pending_ids=pending,batches={b:dict(B[b]) for b in B},pass_ids={b:ids_by(b,'TASK_PASS_REVIEW_READY') for b in B},fail_ids={b:ids_by(b,'TASK_FAIL_DIAGNOSED') for b in B},classes={k:dict(pass_ids=v['pass_ids'],fail_ids=v['fail_ids'],pending_ids=v['pending_ids'],criterion=ver(v)) for k,v in registry.items()},publication='LOCAL_ONLY_NOT_SENT',source_persona='N/A / NOT_VALIDATED for all 150 (no independent per-source persona checker)',scope='PASS* = authored robot task under the disclosed configuration (frozen class contract, Astra Medium episode, dense hand/body guard, actual replay review). Not native sign recognition, source-motion fidelity or persona.',b09_upstream=dict(commit=up['upstream_commit'],summary=up['summary']),reviewer_attention=REVIEW_NOTES)
 write(BASE/'summary.json',summary)
 lines=[f"# Full plan handoff: {'all 150 IDs disposed (review pending)' if not pending else str(len(pending))+' IDs pending'}",'',f"UTC {now}; branch repair/yixuan-B12-20261019 HEAD `{head}`.",'',f"PASS* (review-ready) {counts.get('TASK_PASS_REVIEW_READY',0)}, diagnosed FAIL {counts.get('TASK_FAIL_DIAGNOSED',0)}, external blocked {counts.get('EXTERNAL_BLOCKED',0)}, pending {len(pending)}.",'','| Batch | PASS* | FAIL (diagnosed) | Pending |','|---|---|---|---|']
 for b in ['B09','B12','B13']:lines.append(f"| {b} | {B[b].get('TASK_PASS_REVIEW_READY',0)} | {B[b].get('TASK_FAIL_DIAGNOSED',0)} | {sum(v for s,v in B[b].items() if s not in TERMINAL)} |")
 lines+=['','| Class | PASS* IDs | FAIL IDs | Criterion |','|---|---|---|---|']
 for k,v in registry.items():lines.append(f"| {k} | {v['pass_ids'] or '-'} | {v['fail_ids'] or '-'} | {ver(v)} |")
 lines+=['','Scope: PASS* is the authored robot manual task only. Source persona is N/A / NOT_VALIDATED for all IDs; source-motion fidelity is not claimed. B09 source resources (Gait3D SMPL + kinematic source replays, NTU cohort59) are now delivered on the upstream pilot branch; see B09_upstream_source_evidence.json.','','Reviewer attention:']+[f"- {k}: {v}" for k,v in REVIEW_NOTES.items()]
 (BASE/'summary.md').write_text('\n'.join(lines)+'\n')
 # PR draft
 pr=['# B09/B12/B13 v2d repair: authored signing tasks, measured acceptance and per-ID dispositions','',f"Base `{BASE_COMMIT}` -> HEAD `{head}` (branch `repair/yixuan-B12-20261019`). Patch: `implementation.patch` ({len(tracked)} files).",'','## What changed','- Source-grounded, frozen class contracts and checkers for 20 TID/ASL sign classes (new in this round: AFIYET 14.3, AKILLI 17.1 gates, AGIR prospective composite, ABI 26.3 gates, ACELE 22 queue, ABLA 38, AGLAMAK 37, AILE 41, COMPUTER 38, COW 30.1, WHO 31.1, DRINK 39, SECRETARY 40, BOOK 9.0).','- Physical scripted positive/no-op/confusion controls per class, semantic control gate + whole-episode hand/body/interhand physical gate.','- One distinct Astra Medium (gpt-6-astra) episode per ID with receipts/audit, frozen scoring, dense guard and saved-state replay; failures diagnosed with assessed repairs, never relaxed.','- B09 walking and 617 contact repair code (integrated earlier, commit 2aeb0792e).','- Takeover tooling (scripts/takeover_20261027/): sequential class queue, failure/runtime-failure closers, review-sheet extraction, final reporting.','',f"## Results","",f"PASS* {counts.get('TASK_PASS_REVIEW_READY',0)}, diagnosed FAIL {counts.get('TASK_FAIL_DIAGNOSED',0)}, pending {len(pending)} of 150. Per ID: `all150.csv`; per class: `class_registry.json`.",'','## Not claimed','Native sign recognition, original-source motion/scene fidelity, source persona (N/A for all 150), team formal DONE (requires reviewer).','','## Infrastructure incidents (preserved, not counted as model results)']+[f'- {x}' for x in INFRA_EN]+['','## Validation',test_line(),'`validate_completion.py` checks every terminal record: exact 150-ID set, receipts/audit, frozen contract and gate bindings, guard, replay and artifact hashes.','','## How to review','`all150.csv` (one row per ID, separate task / physical guard / designed persona / source persona / source fidelity columns) -> per-ID `cases/<id>/case_review.json` and the bound episode directory; `class_registry.json` for the frozen contract and gates each ID used; `evidence_manifest.json` for hashes.','','## Reviewer attention']+[f"- {k}: {v}" for k,v in REVIEW_NOTES.items()]+['','Not pushed; no PR opened. Requires the owner to push and open the PR.','','🤖 Generated with [Claude Code](https://claude.com/claude-code)']
 (BASE/'PR_DRAFT.md').write_text('\n'.join(pr)+'\n')
 # claim table payload (English, for the shared doc)
 def batch_status(b):
  left=[n for n in plan['batches'][b] if records[str(n)]['state'] not in TERMINAL]
  return 'READY FOR REVIEW (all 50 disposed; formal DONE needs reviewer)' if not left else f'IN PROGRESS ({len(left)} pending: {left})'
 designed={'B09':'617/618 PASS (designed headphone-removal persona); 1-48 N/A','B12':'N/A (signing tasks)','B13':'N/A (signing tasks)'}
 note={'B09':'617 stale stress-grasp FAIL superseded by the 617 repair (old attempts preserved); Gait3D/NTU source resources now delivered upstream at '+up['upstream_commit'][:9],'B12':'Every FAIL has measured failed terms, receipts, replay and assessed repairs; no threshold relaxed','B13':'Every FAIL has measured failed terms, receipts, replay and assessed repairs; no threshold relaxed'}
 evidence={'B09':'B09_reconciled.csv','B12':'B12_results.csv','B13':'B13_results.csv'}
 ct=['LOCAL DRAFT - NOT SENT. Rows for the 700-video claim table (owner Yixuan Wang).','']
 for b in ['B09','B12','B13']:
  ct+=[f"{b} | Status: {batch_status(b)} | Task: {B[b].get('TASK_PASS_REVIEW_READY',0)} PASS* / {B[b].get('TASK_FAIL_DIAGNOSED',0)} FAIL (diagnosed) / {B[b].get('EXTERNAL_BLOCKED',0)} external | Designed P: {designed[b]} | Source P: NOT VALIDATED | PR: branch repair/yixuan-B12-20261019, not yet pushed",
   f"  PASS* IDs: {ids_by(b,'TASK_PASS_REVIEW_READY') or 'none'}",f"  FAIL IDs: {ids_by(b,'TASK_FAIL_DIAGNOSED') or 'none'}",f"  Note: {note[b]}. Evidence: outputs/claims/full_plan_20261022/{evidence[b]}",'']
 ct+=['PASS* = authored robot task in the disclosed configuration, not full original-video reconstruction, native sign recognition or persona.']
 (BASE/'CLAIM_TABLE_UPDATE.txt').write_text('\n'.join(ct)+'\n')
 # Chinese team report (ready to send, not sent)
 tr=['【PersonaRobotBench v2d：B09/B12/B13 认领进度（草稿，未发送）】','',f"150 个认领 ID {'已全部' if not pending else '已有 '+str(150-len(pending))+' 个'}给出有证据的结论：任务 PASS* {counts.get('TASK_PASS_REVIEW_READY',0)} 个，实测失败并完成诊断 {counts.get('TASK_FAIL_DIAGNOSED',0)} 个，外部阻塞 {counts.get('EXTERNAL_BLOCKED',0)} 个{'' if not pending else '，进行中 '+str(len(pending))+' 个'}。",'']
 for b in ['B09','B12','B13']:tr.append(f"- {b}：PASS* {B[b].get('TASK_PASS_REVIEW_READY',0)}，诊断失败 {B[b].get('TASK_FAIL_DIAGNOSED',0)}。PASS* ID：{ids_by(b,'TASK_PASS_REVIEW_READY') or '无'}")
 tr+=['','按手语类别（PASS* / 失败）：']+[f"- {k}（{ver(v)}）：{len(v['pass_ids'])} / {len(v['fail_ids'])}" for k,v in registry.items() if v['frozen_bindings']]
 tr+=['','口径说明：','- PASS* 只表示：在冻结的类合同下，真实 gpt-6-astra（medium）推理驱动机器人完成了基于源词典的手语任务，逐帧手/身体/双手无穿透，并经过实际回放审查。不代表原视频动作复现、手语母语者识别或 source persona（150 个 ID 的 source persona 均未验证）。','- 每个失败 ID 都有实测失败条款、模型动作与执行回读对照、回放审查和已评估的修复选项；没有放宽任何阈值，没有默认 PASS，也没有挑选最好的一次重跑。','- 失败主要是模型规划问题（端点没探测就提交、接触时压入身体、位置偏离目标区域），同类的物理正控制都能通过，说明任务在该接口下可完成。']+[f"  · {k}：{v}" for k,v in FAILURE_MODES_ZH.items()]
 tr+=['- B09：48 个 Gait3D 行走 ID 的源资源阻塞已由上游 pilot 分支解除；617 旧的抓取失败已被 617 修复结果取代（旧尝试全部保留）。详见 B09_reconciled.csv 与 B09_upstream_source_evidence.json。']+(['- 基础设施事件（已记录、保留证据、未计入模型结果）：']+[f"  · {x}" for x in INFRA_ZH] if INFRA_ZH else [])
 tr+=['','需要评审重点看的地方：']+[f"- {k}：{v}" for k,v in REVIEW_NOTES_ZH.items()]
 tr+=['','下一步：请评审逐 ID 确认；确认后我再推送分支、开 PR，并按 CLAIM_TABLE_UPDATE.txt 更新认领表。']
 (BASE/'TEAM_REPORT.txt').write_text('\n'.join(tr)+'\n')
 # evidence manifest
 bindings={}
 for n,r in records.items():
  for k,v in r.get('artifacts',{}).items():
   p=Path(v);p=p if p.is_absolute() else ROOT/p
   if p.is_file():bindings[str(p)]=sha(p)
 for name in ['summary.md','summary.json','all150.csv','B12_results.csv','B13_results.csv','B09_reconciled.csv','B09_upstream_source_evidence.json','class_registry.json','implementation.patch','implementation_patch_manifest.json','PR_DRAFT.md','CLAIM_TABLE_UPDATE.txt','TEAM_REPORT.txt','plan.json','classes.json','ledger.json','driver_health.json']:
  bindings[str(BASE/name)]=sha(BASE/name)
 write(BASE/'evidence_manifest.json',dict(status=status,utc=now,head=head,files=len(bindings),sha256=bindings,scope='Snapshot of every ledger-referenced artifact and final deliverable.'))
 print(json.dumps(dict(status=status,counts=dict(counts),pending=pending,head=head,patch_files=len(tracked))))
if __name__=='__main__':main()
