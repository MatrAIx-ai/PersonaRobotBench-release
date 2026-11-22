"""Score immutable scripted class controls with a frozen checker and the common hand/body guard.

--sources maps each expected control name to the executed run directory that holds it. Each run is
linked into BASE/control_evidence/<name>_attempt01 (hash-checked symlinks), scored with the frozen
checker CLI (--run/--out) and guarded. Writes control_evidence/reuse_manifest.json. Never marks
images viewed; never runs a policy.
"""
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path
ROOT=Path('/home/yixuan41/prb-B12-20261019');sys.path.insert(0,str(ROOT/'scripts'))
from signing_hand_body_guard_v1 import audit as audit_body
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--expected',type=Path,required=True);p.add_argument('--checker',type=Path,required=True);p.add_argument('--sources',type=Path,required=True);p.add_argument('--contract',type=Path);a=p.parse_args()
 expected=json.loads(a.expected.read_text());sources=json.loads(a.sources.read_text());dest=a.base/'control_evidence';dest.mkdir(exist_ok=True);rows={};pending=[]
 if a.contract:assert json.loads(a.contract.read_text())['checker_sha256']==sha(a.checker)
 for name,goal in expected.items():
  source=Path(sources[name]) if name in sources else None
  if source is None or not (source/'verification.json').exists():pending.append(name);continue
  source=source.resolve();v=json.loads((source/'verification.json').read_text());assert v['status']=='EXECUTED' and v['pose_updates_after_reset']==0,(name,v['status'])
  target=dest/f'{name}_attempt01';target.mkdir(exist_ok=True)
  for file in ['initial.usda','trace.json','verification.json','replay.mp4']:
   q=target/file
   if not q.is_symlink():assert not q.exists();q.symlink_to(os.path.relpath(source/file,q.parent))
   assert q.resolve()==(source/file).resolve()
  if not (target/'semantic_result/result.json').exists():
   with (target/'score.log').open('w') as log:subprocess.run([sys.executable,str(a.checker.resolve()),'--run',str(target),'--out',str(target/'semantic_result')],stdout=log,stderr=subprocess.STDOUT,check=True,cwd=ROOT)
  r=json.loads((target/'semantic_result/result.json').read_text());assert r['checker_sha256']==sha(a.checker) and r['trace_sha256']==sha(source/'trace.json')
  if not (target/'body_guard/result.json').exists():audit_body(target,target/'body_guard')
  g=json.loads((target/'body_guard/result.json').read_text())
  rows[name]=dict(source=str(source),bindings={f:sha(source/f) for f in ['trace.json','verification.json','replay.mp4']},expected=goal,actual=r['authored_task_success'],matches=r['authored_task_success']==goal,failed_terms=[k for k,x in r['terms'].items() if not x],guard_passed=g['passed'],guard_max_inradius_m=g.get('max_intersection_inradius_m'))
  print(name,r['authored_task_success'],'expected',goal,rows[name]['failed_terms'],'guard',g['passed'])
 (dest/'reuse_manifest.json').write_text(json.dumps(dict(scope='Immutable scripted physical controls; frozen checker; not model episodes or linguistic recognition.',checker=str(a.checker),checker_sha256=sha(a.checker),sources=rows,pending=pending),indent=2))
 print(json.dumps(dict(pending=pending,all_expected=all(x['matches'] for x in rows.values()),positives_clear=all(x['guard_passed'] for x in rows.values() if x['expected'] in ['PASS','PASS*']))))
if __name__=='__main__':main()
