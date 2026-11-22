"""Independent mounted generic endpoint metrology; no semantic/model PASS."""
import argparse,json,hashlib,subprocess
from pathlib import Path
import numpy as np
from signing_cartesian_v15 import readback
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--review',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();b=a.base.resolve();mount=b/'mount_validation.json';m=read(mount);driver=sha(ROOT/'scripts/components_signing_generic_v28.py');assert m['status']=='PASS_PHYSICAL_MOUNT_AND_LOCAL_ARM_GEOMETRY' and m['driver_sha256']==driver
 bindings={str(mount.relative_to(ROOT)):sha(mount)}
 for path,h in m['bindings'].items():assert sha(ROOT/path)==h
 names=['small_translation','orientation','medium_bilateral','heldout_bent'];rows=[];maxp=0.;maxa=0.
 for name in names:
  runs=[p for p in (b/'endpoints02').glob(name+'_attempt*') if (p/'verification.json').exists() and read(p/'verification.json')['status']=='EXECUTED'];assert len(runs)==1,(name,runs);run=runs[0];v=read(run/'verification.json');trace=read(run/'trace.json');events=read(run/'autonomous_events.json');assert v['implementation_sha256']==driver and v['pose_updates_after_reset']==0
  assert all(e['result']['status']=='success' for e in events);assert all(np.isfinite(f[k]).all() for f in trace for k in ['joint_positions_rad','link_positions_m','link_quaternions_wxyz']);assert np.allclose(np.diff([f['t'] for f in trace]),1/30,atol=1e-6)
  caps=np.array([1.8 if any(s in n for s in ['wrist_','thumb_','index_','middle_','ring_','pinky_']) else .8 for n in v['joint_names']]);assert all(np.all(abs(np.array(f['commanded_joint_velocities_rad_s']))<=caps+1e-12) for f in trace)
  checks=[]
  for e in events:
   res=e['result'].get('cartesian_resolution')
   if res is None:continue
   computed=readback(res['post_action_measured_state'],v,e['action']['hand_goals']);assert all(r['passed'] for r in computed.values());checks.append(computed)
   for r in computed.values():maxp=max(maxp,r['position_error_widths']);maxa=max(maxa,r['axis_error'])
  assert checks and maxp<=.02 and maxa<=.03
  count=int(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames','-of','default=nw=1:nk=1',str(run/'replay.mp4')]));assert count==len(trace)
  rows.append(dict(name=name,frames=count,readback=checks))
  for file in ['trace.json','verification.json','autonomous_events.json','replay.mp4']:bindings[str((run/file).relative_to(ROOT))]=sha(run/file)
 invalid=[p for p in (b/'invalid02').glob('unreachable_attempt*') if (p/'verification.json').exists()];assert len(invalid)==1;run=invalid[0];v=read(run/'verification.json');trace=read(run/'trace.json');assert v['implementation_sha256']==driver and v['status']=='FAIL' and 'No accurate IK solution found' in v['error'];assert len(trace)==15 and read(run/'autonomous_events.json')==[] and all(f['phase']=='initial_settle' for f in trace)
 for file in ['trace.json','verification.json','autonomous_events.json']:bindings[str((run/file).relative_to(ROOT))]=sha(run/file)
 review=read(a.review);assert review['viewed'] and set(review['reviewed_controls'])==set(names) and all(review['reviewed_controls'].values())
 for path,h in review['images'].items():assert sha(ROOT/path)==h;bindings[path]=h
 for path in [a.review,ROOT/'scripts/validate_signing_interface_v28.py',ROOT/'scripts/components_signing_generic_v28.py',ROOT/'scripts/signing_mount_v28.py',ROOT/'scripts/signing_mount_v19.py',ROOT/'scripts/signing_cartesian_v15.py',b/'endpoint_analytic_design.json']:
  bindings[str(path.resolve().relative_to(ROOT))]=sha(path)
 for path in ['outputs/claims/full_plan_20261022/cartesian_v15/validation.json','outputs/claims/full_plan_20261022/driver_repair_20261023/smoke03_check.json','outputs/claims/full_plan_20261022/driver_repair_20261023/package_manifest_complete.json']:
  bindings[path]=sha(ROOT/path)
 result=dict(status='PASS_CALIBRATED_GENERIC_HAND_ENDPOINTS',pending=[],driver_sha256=driver,solver_sha256=sha(ROOT/'scripts/signing_cartesian_v15.py'),mount_validation_sha256=sha(mount),cases=rows,max_measured_position_error_widths=maxp,max_measured_axis_error=maxa,invalid_actual_rejection='Far [4,4,4] goal rejected before any controlled actions; initial15frames only. No clipping/global reachability certificate.',bindings=bindings,scope='New authored palm-up flange connector: independent actual mount/noop/actuation/heldout geometry, four actual generic endpoint cases and actual far-goal rejection. Inherits unchanged15 input-schema/old warm-start regression only as algorithm evidence, not new-rig calibration. No semantics, straight Cartesian trajectory, automatic collision avoidance, force/balance or manufacturer certification.')
 assert not a.out.exists();a.out.write_text(json.dumps(result,indent=2));print(json.dumps({k:result[k] for k in ['status','max_measured_position_error_widths','max_measured_axis_error']}))
if __name__=='__main__':main()
