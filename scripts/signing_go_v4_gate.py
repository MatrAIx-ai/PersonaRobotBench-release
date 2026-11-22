"""Freeze fresh physical controls and measured differential validation for v4."""
import json,hashlib,argparse,subprocess
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];B=ROOT/'outputs/claims/signing_semantics_v4_20261022'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def main():
 p=argparse.ArgumentParser();p.add_argument('--controls',default='go_controls01');p.add_argument('--contract',default='semantic_contract_go_v4.json');p.add_argument('--reviews',default='control_reviews.json');p.add_argument('--out',default='control_gate.json');a=p.parse_args()
 c=read(B/a.contract);assert sha(ROOT/'scripts/signing_go_v3.py')==c['checker_sha256'];assert sha(ROOT/'scripts/components_signing_go_v4.py')==c['driver_sha256']
 cal=read(B/'thumb_validation.json');assert cal['status']=='PASS' and sha(B/'thumb_validation.json')==c['thumb_validation_sha256'] and cal['module_sha256']==sha(ROOT/'scripts/signing_thumb_kinematics_v4.py')
 for path,h in cal['bindings'].items():assert sha(ROOT/path)==h
 rows=[]
 for n in ['positive','wrong_thumb','open_fingers','wrong_palm','backward','slow','repeated','no_action']:
  run=B/a.controls/f'{n}_attempt01';v=read(run/'verification.json');s=read(run/'semantic_result/result.json');t=read(run/'trace.json');assert v['status']=='EXECUTED' and v['pose_updates_after_reset']==0 and v['implementation_sha256']==c['driver_sha256'];assert s['scoped_lexical_task_success']==('PASS' if n=='positive' else 'FAIL')
  assert s['trace_sha256']==sha(run/'trace.json') and s['verification_sha256']==sha(run/'verification.json') and s['checker_sha256']==c['checker_sha256'];assert all(np.isfinite(f['link_positions_m']).all() and np.isfinite(f['link_quaternions_wxyz']).all() and np.isfinite(f['joint_positions_rad']).all() for f in t)
  count=int(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames','-of','default=nw=1:nk=1',str(run/'replay.mp4')],text=True));assert count==len(t);caps=np.array([1.8 if any(x in name for x in ['wrist_','thumb_','index_','middle_','ring_','pinky_']) else .8 for name in v['joint_names']]);assert all(np.all(np.abs(f['commanded_joint_velocities_rad_s'])<=caps+1e-12) for f in t)
  rows.append(dict(name=n,result_sha256=sha(run/'semantic_result/result.json'),frames=count,status=s['scoped_lexical_task_success']))
 positive=read(B/a.controls/'control_attempt01/verification.json');negative=read(B/a.controls/'no_action_attempt01/verification.json');assert positive['implementation_sha256']==negative['implementation_sha256']==c['driver_sha256'];assert positive['actuation_control']['measured_delta_rad']>=.1 and positive['actuation_control']['max_joint_error_rad']<=.2 and negative['no_action_max_drift_rad']<=.03
 reviews=read(B/a.reviews)
 for n in [r['name'] for r in rows]+['metrology']:
  d=reviews[n];assert d['viewed']
  for path,h in d['images'].items():assert sha(ROOT/path)==h
 gate=dict(status='VALIDATED_SCOPED_CONTROLS',contract_sha256=sha(B/a.contract),checker_sha256=c['checker_sha256'],driver_sha256=c['driver_sha256'],calibration_sha256=sha(B/'thumb_validation.json'),review_sha256=sha(B/a.reviews),cases=rows,scope='Scripted metrology/controls only; no model success implied')
 (B/a.out).write_text(json.dumps(gate,indent=2));print(json.dumps(gate))
if __name__=='__main__':main()
