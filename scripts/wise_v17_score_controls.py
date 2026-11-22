"""Score immutable scripted AKILLI controls; never policy acceptance."""
import json,hashlib,os
from pathlib import Path
from signing_wise_v17_1 import evaluate
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'outputs/claims/full_plan_20261022/wise_v17'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def select(folder,name):
 rows=[p for p in folder.glob(name+'_attempt*') if p.is_dir() and (p/'verification.json').exists() and json.loads((p/'verification.json').read_text())['status']=='EXECUTED']
 assert len(rows)<=1,('multiple physical results need explicit reconciliation',name,rows)
 return rows[0] if rows else None
def main():
 expected=json.loads((BASE/'expected_controls01.json').read_text());dest=BASE/'control_evidence';dest.mkdir(exist_ok=True);rows={};pending=[]
 overrides_path=BASE/'control_source_overrides.json';overrides=json.loads(overrides_path.read_text()) if overrides_path.exists() else {}
 for name in ['control',*expected]:
  if name in overrides:
   source=ROOT/overrides[name]['path'];assert sha(source/'verification.json')==overrides[name]['verification_sha256']
  elif name=='positive':source=select(BASE/'geometry02','positive')
  elif name in ['control','no_action']:source=select(ROOT/'outputs/claims/full_plan_20261022/cartesian_v15/controls01',name)
  elif name=='near_posterior_confusion':source=select(BASE/'controls06',name)
  elif name in ['posterior_akilsiz_confusion', 'low_torso_location', 'reverse_up_down', 'one_way', 'repeated', 'left_active', 'lateral_tip_stroke']:source=select(BASE/'controls05',name)
  elif name in ['prepare5s','paused_lower']:source=select(BASE/'controls01',name)
  else:source=select(BASE/'controls03',name)
  if source is None:pending.append(name);continue
  v=json.loads((source/'verification.json').read_text());assert v['status']=='EXECUTED' and v['mode'] in ['control','no_action'] and v['pose_updates_after_reset']==0
  target=dest/f'{name}_attempt01';target.mkdir(exist_ok=True)
  for file in ['initial.usda','trace.json','verification.json','replay.mp4']:
   p=target/file
   if not p.is_symlink():assert not p.exists();p.symlink_to(os.path.relpath(source/file,p.parent))
   assert p.resolve()==(source/file).resolve()
  rows[name]=dict(source=str(source),bindings={file:sha(source/file) for file in ['trace.json','verification.json','replay.mp4']})
  if name=='control':continue
  out=target/'semantic_result'
  if not out.exists():evaluate(target,out)
  r=json.loads((out/'result.json').read_text());assert r['checker_sha256']==sha(ROOT/'scripts/signing_wise_v17_1.py') and r['trace_sha256']==sha(source/'trace.json')
  from signing_hand_body_guard_v1 import audit as audit_body
  if not (target/'body_guard/result.json').exists():audit_body(target,target/'body_guard')
  rows[name].update(expected=expected[name],actual=r['authored_task_success'],matches=r['authored_task_success']==expected[name],failed_terms=[k for k,v in r['terms'].items() if not v]);print(name,rows[name]['actual'],'expected',expected[name],rows[name]['failed_terms'])
 (dest/'reuse_manifest.json').write_text(json.dumps(dict(scope='Immutable scripted physical controls, actual source paths/hashes retained. Not model episodes or linguistic recognition.',sources=rows,pending=pending),indent=2));print('pending',pending)
if __name__=='__main__':main()
