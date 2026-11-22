"""Score immutable independent heavy controls; no inference or source replay."""
import json,hashlib,os
from pathlib import Path
from signing_heavy_v7 import evaluate
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'outputs/claims/full_plan_20261022/heavy_v7'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 expected=json.loads((BASE/'expected_controls.json').read_text());dest=BASE/'control_evidence';dest.mkdir(exist_ok=True);records={};pending=[]
 for name in ['control',*expected]:
  source=BASE/('geometry02/positive_attempt01' if name=='positive' else f'controls01/{name}_attempt01');v=source/'verification.json'
  if not v.is_file():pending.append(name);continue
  physical=json.loads(v.read_text());assert physical['status']=='EXECUTED' and physical['pose_updates_after_reset']==0
  target=dest/f'{name}_attempt01';target.mkdir(exist_ok=True)
  for file in ['initial.usda','trace.json','verification.json','replay.mp4']:
   p=target/file
   if not p.is_symlink():
    assert not p.exists();p.symlink_to(os.path.relpath(source/file,p.parent))
   assert p.resolve()==(source/file).resolve()
  records[name]=dict(source=str(source),bindings={file:sha(source/file) for file in ['trace.json','verification.json','replay.mp4']})
  if name=='control':continue
  out=target/'semantic_result'
  if not out.exists():evaluate(target,out)
  result=json.loads((out/'result.json').read_text());assert result['checker_sha256']==sha(ROOT/'scripts/signing_heavy_v7.py') and result['trace_sha256']==sha(source/'trace.json')
  records[name].update(expected=expected[name],actual=result['authored_task_success'],matches=result['authored_task_success']==expected[name],failed_terms=[k for k,v in result['terms'].items() if not v]);print(name,records[name]['actual'],'expected',expected[name],records[name]['failed_terms'])
 (dest/'reuse_manifest.json').write_text(json.dumps(dict(scope='Physical source files are immutable aliases; source paths and byte hashes retained. No policy result implied.',sources=records,pending=pending),indent=2))
 print('pending',pending)
if __name__=='__main__':main()
