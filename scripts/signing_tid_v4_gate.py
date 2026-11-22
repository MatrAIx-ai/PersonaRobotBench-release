"""Validate scoped TID physical controls, frozen dependencies and actual reviews."""
import json,hashlib,subprocess
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];B=ROOT/'outputs/claims/signing_semantics_v4_20261022'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def main():
 c=read(B/'semantic_contract_tid_v4.json');assert sha(ROOT/'scripts/signing_tid_v4.py')==c['checker_sha256'];assert sha(ROOT/'scripts/components_signing_tid_v4.py')==c['driver_sha256']
 for p,h in {**c['source_hashes'],**c['calibration_bindings']}.items():assert sha(ROOT/p)==h
 reviews=read(B/'tid_control_reviews.json');rows=[]
 for n in ['positive','no_action','wrong_location','wrong_palm','wrong_thumb','mcp_folded_fingers','wrong_order','one_way']:
  run=B/'tid_controls01'/f'{n}_attempt01';v=read(run/'verification.json');t=read(run/'trace.json');r=read(run/'semantic_result/result.json');assert v['status']=='EXECUTED' and v['pose_updates_after_reset']==0 and v['implementation_sha256']==c['driver_sha256'];assert r['checker_sha256']==c['checker_sha256'] and r['trace_sha256']==sha(run/'trace.json') and r['verification_sha256']==sha(run/'verification.json');assert r['authored_task_success']==('PASS*' if n=='positive' else 'FAIL')
  caps=np.array([1.8 if any(x in name for x in ['wrist_','thumb_','index_','middle_','ring_','pinky_']) else .8 for name in v['joint_names']]);assert all(np.isfinite(f['link_positions_m']).all() and np.isfinite(f['joint_positions_rad']).all() and np.all(np.abs(f['commanded_joint_velocities_rad_s'])<=caps+1e-12) for f in t)
  frames=int(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames','-of','default=nw=1:nk=1',str(run/'replay.mp4')]));assert frames==len(t);assert reviews[n]['viewed']
  for p,h in reviews[n]['images'].items():assert sha(ROOT/p)==h
  rows.append(dict(name=n,result_sha256=sha(run/'semantic_result/result.json'),frames=frames,status=r['authored_task_success']))
 pos=read(B/'tid_controls01/control_attempt01/verification.json');neg=read(B/'tid_controls01/no_action_attempt01/verification.json');assert pos['implementation_sha256']==neg['implementation_sha256']==c['driver_sha256'];assert pos['actuation_control']['measured_delta_rad']>=.1 and pos['actuation_control']['max_joint_error_rad']<=.2 and neg['no_action_max_drift_rad']<=.03
 gate=dict(status='VALIDATED_SCOPED_CONTROLS',contract_sha256=sha(B/'semantic_contract_tid_v4.json'),checker_sha256=c['checker_sha256'],driver_sha256=c['driver_sha256'],cases=rows,review_sha256=sha(B/'tid_control_reviews.json'),scope='Scripted observation/actuation validation only; not model or linguistic success')
 (B/'tid_control_gate.json').write_text(json.dumps(gate,indent=2));print(json.dumps(gate))
if __name__=='__main__':main()
