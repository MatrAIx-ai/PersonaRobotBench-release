"""Freeze measured control outcomes only after actual image reviews and hash checks."""
import argparse,json,hashlib,subprocess
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--contract',type=Path,required=True);p.add_argument('--controls',type=Path,required=True);p.add_argument('--expected',type=Path,required=True);p.add_argument('--reviews',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();c=read(a.contract);expected=read(a.expected);reviews=read(a.reviews);rows=[]
 for path,h in {**c['source_hashes'],**c['calibration_bindings'],**c['implementation_dependencies']}.items():assert sha(ROOT/path)==h
 for n,outcome in expected.items():
  run=a.controls/f'{n}_attempt01';v=read(run/'verification.json');t=read(run/'trace.json');r=read(run/'semantic_result/result.json');assert v['status']=='EXECUTED' and v['pose_updates_after_reset']==0 and v['implementation_sha256']==c['driver_sha256'];assert r['checker_sha256']==c['checker_sha256'] and r['trace_sha256']==sha(run/'trace.json') and r['verification_sha256']==sha(run/'verification.json');assert r['authored_task_success']==outcome
  caps=np.array([1.8 if any(x in name for x in ['wrist_','thumb_','index_','middle_','ring_','pinky_']) else .8 for name in v['joint_names']]);assert all(np.isfinite(f['link_positions_m']).all() and np.isfinite(f['link_quaternions_wxyz']).all() and np.isfinite(f['joint_positions_rad']).all() and np.all(np.abs(f['commanded_joint_velocities_rad_s'])<=caps+1e-12) for f in t)
  frames=int(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames','-of','default=nw=1:nk=1',str(run/'replay.mp4')]));assert frames==len(t);assert reviews[n]['viewed']
  for path,h in reviews[n]['images'].items():assert sha(ROOT/path)==h
  rows.append(dict(name=n,status=outcome,result_sha256=sha(run/'semantic_result/result.json'),frames=frames))
 pos=read(a.controls/'control_attempt01/verification.json');neg=read(a.controls/'no_action_attempt01/verification.json');assert pos['implementation_sha256']==neg['implementation_sha256']==c['driver_sha256'];assert pos['actuation_control']['measured_delta_rad']>=.1 and pos['actuation_control']['max_joint_error_rad']<=.2 and neg['no_action_max_drift_rad']<=.03
 a.out.write_text(json.dumps(dict(status='VALIDATED_SCOPED_CONTROLS',contract_sha256=sha(a.contract),driver_sha256=c['driver_sha256'],checker_sha256=c['checker_sha256'],cases=rows,review_sha256=sha(a.reviews),scope='Independent source specifies task; scripted controls validate observation/rules, not linguistic recognition or model success'),indent=2))
if __name__=='__main__':main()
