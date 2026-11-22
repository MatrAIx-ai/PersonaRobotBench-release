"""Reconcile generic read-only predictions against independent physical controls."""
import json,hashlib,argparse,subprocess
from pathlib import Path
import numpy as np
from signing_pose_probe_v12 import predicted_geometry
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--review',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();bindings={};rows=[];driver=sha(ROOT/'scripts/components_signing_generic_v12.py');baseline=read(a.root/'no_action_attempt01/trace.json')[:15]
 for run in sorted(a.root.glob('*_attempt01')):
  v=read(run/'verification.json');t=read(run/'trace.json');assert v['status']=='EXECUTED' and v['pose_updates_after_reset']==0 and v['implementation_sha256']==driver
  assert all(np.isfinite(f['joint_positions_rad']).all() and np.isfinite(f['link_positions_m']).all() and np.isfinite(f['link_quaternions_wxyz']).all() for f in t)
  frames=int(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames','-of','default=nw=1:nk=1',str(run/'replay.mp4')]));assert frames==len(t)
  if run.name in ['probe_only_attempt01','unreachable_probe_only_attempt01']:assert t==baseline
  for name in ['verification.json','trace.json','autonomous_events.json','replay.mp4']:
   f=run/name
   if f.exists():bindings[str(f.relative_to(ROOT))]=sha(f)
  rows.append(dict(name=run.name,frames=frames))
 pos=read(a.root/'control_attempt01/verification.json')['actuation_control'];assert pos['measured_delta_rad']>=.1 and pos['max_joint_error_rad']<=.2
 assert read(a.root/'no_action_attempt01/verification.json')['no_action_max_drift_rad']<=.03
 assert not read(a.root/'unreachable_probe_only_attempt01/autonomous_events.json')[0]['result']['pose_probe']['hands']['right']['requested_goal_feasible']
 run=a.root/'probe_then_selected_endpoint_attempt01';events=read(run/'autonomous_events.json');pred=events[0]['result']['pose_probe']['predicted_endpoint_geometry'];resolution=events[1]['result']['cartesian_resolution'];actual=predicted_geometry(resolution['post_action_measured_state'],read(run/'verification.json'));errors=[abs(x['gap_m']-y['gap_m']) for x,y in zip(pred['fingertip_to_opposite_palm'],actual['fingertip_to_opposite_palm'])];assert max(errors)<=.002
 assert all(x['passed'] for x in resolution['readback'].values())
 run=a.root/'overlap_prediction_attempt01';negative=read(run/'autonomous_events.json')[-1]['result']['pose_probe']['predicted_endpoint_geometry']['collision'];actual_negative=predicted_geometry(read(run/'trace.json')[-1],read(run/'verification.json'))['collision'];assert not negative['inter_hand_nonpenetration'] and not actual_negative['inter_hand_nonpenetration'];assert abs(negative['max_intersection_inradius_m']-actual_negative['max_intersection_inradius_m'])<=.002
 review=read(a.review);assert review['viewed']
 for f,h in review['images'].items():assert sha(ROOT/f)==h;bindings[f]=h
 bindings[str(a.review.relative_to(ROOT))]=sha(a.review)
 prior=ROOT/'outputs/claims/full_plan_20261022/cartesian_v9/validation.json';bindings[str(prior.relative_to(ROOT))]=sha(prior)
 for f in ['scripts/signing_cartesian_v9.py','scripts/signing_pose_probe_v12.py','scripts/signing_hand_contact_v7.py','scripts/signing_surface_queries_v10.py']:
  bindings[f]=sha(ROOT/f)
 result=dict(status='PASS_CALIBRATED_GENERIC_HAND_ENDPOINTS',driver_sha256=driver,solver_sha256=sha(ROOT/'scripts/signing_cartesian_v9.py'),probe_sha256=sha(ROOT/'scripts/signing_pose_probe_v12.py'),cases=rows,readback=resolution['readback'],max_endpoint_surface_gap_prediction_error_m=max(errors),calibration_error_bound_m=.002,overlap_negative_prediction_m=negative['max_intersection_inradius_m'],overlap_negative_actual_m=actual_negative['max_intersection_inradius_m'],bindings=bindings,scope='Superset of unchanged v9 endpoint IK, bounded actuation and prior physical differential validation. Read-only queries do not execute. Endpoint surface estimates validated on these independent poses, not global reachability/continuous path safety or semantic success. Two millimetres is a prediction calibration bound, never an allowed semantic penetration.')
 a.out.write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
