"""Score immutable physical TREE controls; aliases preserve original evidence."""
import json,hashlib,os
from pathlib import Path
from signing_tree_v10 import evaluate
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'outputs/claims/full_plan_20261022/tree_v10'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 expected=json.loads((BASE/'expected_controls.json').read_text());dest=BASE/'control_evidence';dest.mkdir(exist_ok=True);records={};pending=[]
 recovery_path=BASE/'replay_recoveries.json';recoveries=json.loads(recovery_path.read_text()) if recovery_path.exists() else {}
 for name in ['control',*expected]:
  if name=='positive':source=BASE/'geometry01/positive_attempt01'
  elif name in ['control','no_action']:source=ROOT/f'outputs/claims/full_plan_20261022/cartesian_v9/controls01/{name}_attempt01'
  else:source=BASE/f'controls01/{name}_attempt01'
  v=source/'verification.json'
  if not v.is_file():pending.append(name);continue
  physical=json.loads(v.read_text());assert physical['status']=='EXECUTED' and physical['pose_updates_after_reset']==0
  target=dest/f'{name}_attempt01';target.mkdir(exist_ok=True)
  files={file:source/file for file in ['initial.usda','trace.json','verification.json','replay.mp4']}
  if name in recoveries:
   repaired=ROOT/recoveries[name]['render_directory'];render=json.loads((repaired/'render_verification.json').read_text())
   assert render['trace_sha256']==sha(source/'trace.json') and render['verification_sha256']==sha(source/'verification.json')
   assert render['max_link_translation_readback_error_m']<1e-6 and render['video_sha256']==sha(repaired/'replay.mp4')
   assert render['frames']==len(json.loads((source/'trace.json').read_text()))
   files['replay.mp4']=repaired/'replay.mp4'
  for file,file_source in files.items():
   p=target/file
   if p.is_symlink() and p.resolve()!=file_source.resolve():
    assert file=='replay.mp4' and name in recoveries and p.resolve()==(source/file).resolve()
    p.unlink()
   if not p.is_symlink():
    assert not p.exists();p.symlink_to(os.path.relpath(file_source,p.parent))
   assert p.resolve()==file_source.resolve()
  records[name]=dict(source=str(source),bindings={file:sha(source/file) for file in ['trace.json','verification.json','replay.mp4']})
  if name in recoveries:records[name]['replay_recovery']=dict(directory=str(repaired),render_verification_sha256=sha(repaired/'render_verification.json'),video_sha256=sha(repaired/'replay.mp4'),original_video_preserved=True)
  if name=='control':continue
  out=target/'semantic_result'
  if not out.exists():evaluate(target,out)
  result=json.loads((out/'result.json').read_text());assert result['checker_sha256']==sha(ROOT/'scripts/signing_tree_v10.py') and result['trace_sha256']==sha(source/'trace.json')
  records[name].update(expected=expected[name],actual=result['authored_task_success'],matches=result['authored_task_success']==expected[name],failed_terms=[k for k,v in result['terms'].items() if not v]);print(name,records[name]['actual'],'expected',expected[name],records[name]['failed_terms'])
 (dest/'reuse_manifest.json').write_text(json.dumps(dict(scope='Immutable aliases with original paths and byte hashes; controls are not policy trials.',sources=records,pending=pending),indent=2))
 print('pending',pending)
if __name__=='__main__':main()
