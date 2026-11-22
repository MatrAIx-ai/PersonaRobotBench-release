"""Bind independent physical endpoint calibration and a separate regression.

No semantic or policy success is implied. Every failed startup stays on disk.
"""
import argparse,json,hashlib,subprocess
from pathlib import Path
import numpy as np
from signing_cartesian_v15 import readback
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def select(base,name,status):
 candidates=[p for p in base.glob(name+'_attempt*') if p.is_dir() and (p/'verification.json').exists() and read(p/'verification.json')['status']==status]
 assert len(candidates)==1,(name,'expected unique physical outcome',candidates)
 return candidates[0]
def inspect(run,driver,bindings,role):
 v=read(run/'verification.json');trace=read(run/'trace.json');assert v['status']=='EXECUTED' and v['pose_updates_after_reset']==0 and v['implementation_sha256']==driver
 names=v['joint_names'];caps=np.asarray([1.8 if any(s in n for s in ['wrist_','thumb_','index_','middle_','ring_','pinky_']) else .8 for n in names])
 assert all(np.isfinite(f['joint_positions_rad']).all() and np.isfinite(f['link_positions_m']).all() and np.isfinite(f['link_quaternions_wxyz']).all() and np.all(np.abs(f['commanded_joint_velocities_rad_s'])<=caps+1e-12) for f in trace)
 frames=int(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames','-of','default=nw=1:nk=1',str(run/'replay.mp4')]));assert frames==len(trace)
 events=read(run/'autonomous_events.json') if (run/'autonomous_events.json').exists() else [];results=[];fallback=0
 for e in events:
  assert e['result']['status']=='success'
  x=e['result'].get('cartesian_resolution')
  if not x:continue
  goals=e['action']['hand_goals'];measured=readback(x['post_action_measured_state'],v,goals);assert set(measured)==set(x['readback']) and all(z['passed'] for z in measured.values())
  for side,z in measured.items():
   assert x['readback'][side]['passed']
   assert all(abs(z[k]-x['readback'][side][k])<1e-12 for k in ['position_error_widths','axis_error'])
   predicted=x['solution']['diagnostics'][side];assert predicted['position_error_widths']<=.02 and predicted['axis_error']<=.03
   fallback+=predicted['seeds_attempted']>1
  results.append(measured)
 for name in ['trace.json','verification.json','autonomous_events.json','replay.mp4']:
  f=run/name
  if f.exists():bindings[str(f.relative_to(ROOT))]=sha(f)
 return dict(path=str(run.relative_to(ROOT)),role=role,frames=frames,readbacks=results,fallback_endpoints=fallback)
def main():
 p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--regression',type=Path,required=True);p.add_argument('--review',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 for field in ['base','regression','review','out']:setattr(a,field,getattr(a,field).resolve())
 bindings={};rows=[];driver=sha(ROOT/'scripts/components_signing_generic_v15.py')
 for name in ['control','no_action','small','medium','orientation','heldout_bent']:
  run=select(a.base/'controls01',name,'EXECUTED');row=inspect(run,driver,bindings,'independent generic physical metrology')
  if name not in ['control','no_action']:assert row['readbacks']
  rows.append(row)
 pos=read(select(a.base/'controls01','control','EXECUTED')/'verification.json')['actuation_control'];assert pos['measured_delta_rad']>=.1 and pos['max_joint_error_rad']<=.2
 assert read(select(a.base/'controls01','no_action','EXECUTED')/'verification.json')['no_action_max_drift_rad']<=.03
 invalid=select(a.base/'invalid01','unreachable','FAIL');v=read(invalid/'verification.json');t=read(invalid/'trace.json');assert v['implementation_sha256']==driver and 'no goal clipping' in v['error'] and len(t)==15 and all(f['phase']=='initial_settle' for f in t)
 q=np.asarray([f['joint_positions_rad'] for f in t]);assert np.isfinite(q).all() and np.max(np.abs(q-q[0]))<=.03
 for name in ['trace.json','verification.json','replay.mp4']:bindings[str((invalid/name).relative_to(ROOT))]=sha(invalid/name)
 regression=inspect(a.regression,driver,bindings,'explicit post-failure regression; not independent semantic evidence');assert regression['fallback_endpoints']>0;rows.append(regression)
 review=read(a.review);assert review['viewed'] and set(review['cases'])=={'control','no_action','small','medium','orientation','heldout_bent','unreachable','regression'} and all(c['viewed'] for c in review['cases'].values())
 for f,h in review['images'].items():assert sha(ROOT/f)==h;bindings[f]=h
 for f in [a.review,ROOT/'scripts/signing_cartesian_v15.py',ROOT/'scripts/signing_cartesian_v9.py',ROOT/'scripts/validate_signing_cartesian_v15.py',ROOT/'tests/fixtures/cartesian_v15_warm_regression.json']:
  bindings[str(f.relative_to(ROOT))]=sha(f)
 for f in a.base.rglob('startup_failure.json'):bindings[str(f.relative_to(ROOT))]=sha(f)
 a.out.write_text(json.dumps(dict(status='PASS_CALIBRATED_GENERIC_HAND_ENDPOINTS',pending=[],driver_sha256=driver,solver_sha256=sha(ROOT/'scripts/signing_cartesian_v15.py'),rows=rows,bindings=bindings,scope='Same public .02shoulder-width position/.03axis-norm accuracy, limits and speeds; independent generic endpoints/no-op/rejection plus separately labeled post-failure multi-seed regression. No sign recipe, natural language recognition, collision avoidance, Cartesian path or global reachability claim.'),indent=2))
if __name__=='__main__':main()
