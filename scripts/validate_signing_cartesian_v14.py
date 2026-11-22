"""Verify independent physical endpoints and a preserved solver regression."""
import argparse,json,hashlib,subprocess
from pathlib import Path
import numpy as np
from signing_cartesian_v14 import readback
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--review',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();bindings={};rows=[];driver=sha(ROOT/'scripts/components_signing_generic_v14.py')
 expected={'control','no_action','independent_extended','independent_bent','unreachable_probe_only','solver_failure_regression'}
 runs=list(a.root.glob('*_attempt01'));assert {r.name.removesuffix('_attempt01') for r in runs}==expected
 for run in sorted(runs):
  v=read(run/'verification.json');t=read(run/'trace.json');assert v['status']=='EXECUTED' and v['pose_updates_after_reset']==0 and v['implementation_sha256']==driver
  caps=np.array([1.8 if any(x in n for x in ['wrist_','thumb_','index_','middle_','ring_','pinky_']) else .8 for n in v['joint_names']])
  assert all(np.isfinite(f['joint_positions_rad']).all() and np.isfinite(f['link_positions_m']).all() and np.isfinite(f['link_quaternions_wxyz']).all() and np.all(np.abs(f['commanded_joint_velocities_rad_s'])<=caps+1e-12) for f in t)
  frames=int(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames','-of','default=nw=1:nk=1',str(run/'replay.mp4')]));assert frames==len(t)
  results=[]
  eventpath=run/'autonomous_events.json';events=read(eventpath) if eventpath.exists() else []
  for e in events:
   x=e.get('result',{}).get('cartesian_resolution')
   if not x:continue
   goals=[dict(side=s,palm_position_widths=d['requested_feature'][:3],palm_normal_body=d['requested_feature'][3:6],palm_distal_body=d['requested_feature'][6:]) for s,d in x['solution']['diagnostics'].items()]
   measured=readback(x['post_action_measured_state'],v,goals);assert set(measured)==set(x['readback']) and all(z['passed'] for z in measured.values())
   for side,z in measured.items():
    assert x['readback'][side]['passed']
    assert all(abs(z[k]-x['readback'][side][k])<=1e-12 for k in ['position_error_widths','axis_error'])
   if run.name=='solver_failure_regression_attempt01':assert all(d['stage']=='constrained_norm_feasibility' and d['first_group_residuals'][0]>.02 for d in x['solution']['diagnostics'].values())
   results.append(measured)
  if run.name in ['independent_extended_attempt01','independent_bent_attempt01','solver_failure_regression_attempt01']:assert results
  if run.name=='unreachable_probe_only_attempt01':
   assert t==read(a.root/'no_action_attempt01/trace.json')[:15]
   assert not events[0]['result']['pose_probe']['hands']['right']['requested_goal_feasible']
  for name in ['verification.json','trace.json','autonomous_events.json','replay.mp4']:
   f=run/name
   if f.exists():bindings[str(f.relative_to(ROOT))]=sha(f)
  rows.append(dict(name=run.name,frames=frames,readback=results,role='post-failure controller regression, not independent semantic evidence' if run.name.startswith('solver_failure') else 'independent physical calibration'))
 pos=read(a.root/'control_attempt01/verification.json')['actuation_control'];assert pos['measured_delta_rad']>=.1 and pos['max_joint_error_rad']<=.2
 assert read(a.root/'no_action_attempt01/verification.json')['no_action_max_drift_rad']<=.03
 review=read(a.review);assert review['viewed']
 for f,h in review['images'].items():assert sha(ROOT/f)==h;bindings[f]=h
 for f in [a.review,ROOT/'outputs/claims/full_plan_20261022/pose_probe_v12/validation.json',ROOT/'scripts/signing_cartesian_v14.py',ROOT/'scripts/signing_cartesian_v9.py',ROOT/'scripts/signing_pose_probe_v14.py',ROOT/'scripts/validate_signing_cartesian_v14.py']:
  bindings[str(f.relative_to(ROOT))]=sha(f)
 a.out.write_text(json.dumps(dict(status='PASS_CALIBRATED_GENERIC_HAND_ENDPOINTS',driver_sha256=driver,solver_sha256=sha(ROOT/'scripts/signing_cartesian_v14.py'),cases=rows,bindings=bindings,scope='Generic endpoint accuracy only. Same public .02 widths/.03 axis bounds; independent extended/bent controls plus explicitly post-failure constrained-solver regression. No semantic success, continuous Cartesian path, collision avoidance or global reachability claim.'),indent=2))
if __name__=='__main__':main()
