"""Bind new-mount measured endpoints to independently validated unchanged solver."""
import argparse,json,hashlib,subprocess
from pathlib import Path
import numpy as np
from signing_cartesian_v14 import readback
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--review',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[];bindings={}
 mount=ROOT/'outputs/claims/full_plan_20261022/mount_v19/mount_validation.json';m=read(mount);assert m['status']=='PASS_PHYSICAL_MOUNT_AND_LOCAL_ARM_GEOMETRY'
 inherited=ROOT/'outputs/claims/full_plan_20261022/pose_solver_v14/validation.json';old=read(inherited);assert old['status']=='PASS_CALIBRATED_GENERIC_HAND_ENDPOINTS' and old['solver_sha256']==sha(ROOT/'scripts/signing_cartesian_v14.py')
 for report in [m,old]:
  for path,h in report['bindings'].items():assert sha(ROOT/path)==h
 expected={'independent_endpoint_translation','heldout_bilateral_rotation'}
 runs=list(a.root.glob('*_attempt01'));assert {r.name.removesuffix('_attempt01') for r in runs}==expected
 for run in sorted(runs):
  v=read(run/'verification.json');t=read(run/'trace.json');assert v['status']=='EXECUTED' and v['pose_updates_after_reset']==0 and v['implementation_sha256']==m['driver_sha256']
  caps=np.array([1.8 if any(x in n for x in ['wrist_','thumb_','index_','middle_','ring_','pinky_']) else .8 for n in v['joint_names']])
  assert all(all(np.isfinite(f[k]).all() for k in ['joint_positions_rad','link_positions_m','link_quaternions_wxyz']) and np.all(np.abs(f['commanded_joint_velocities_rad_s'])<=caps+1e-12) for f in t)
  checks=[]
  for e in read(run/'autonomous_events.json'):
   x=e.get('result',{}).get('cartesian_resolution')
   if not x:continue
   goals=[dict(side=s,palm_position_widths=d['requested_feature'][:3],palm_normal_body=d['requested_feature'][3:6],palm_distal_body=d['requested_feature'][6:]) for s,d in x['solution']['diagnostics'].items()]
   r=readback(x['post_action_measured_state'],v,goals);assert r and all(z['passed'] for z in r.values())
   for side,z in r.items():assert all(abs(z[k]-x['readback'][side][k])<=1e-12 for k in ['position_error_widths','axis_error'])
   checks.append(r)
  assert checks
  frames=int(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames','-of','default=nw=1:nk=1',str(run/'replay.mp4')]));assert frames==len(t)
  rows.append(dict(name=run.name,frames=frames,readback=checks))
  for n in ['verification.json','trace.json','autonomous_events.json','replay.mp4']:bindings[str((run/n).relative_to(ROOT))]=sha(run/n)
 review=read(a.review);assert review['viewed'] and set(review['reviewed_controls'])==expected and all(review['reviewed_controls'].values())
 for path,h in review['images'].items():assert sha(ROOT/path)==h;bindings[path]=h
 for path in [mount,inherited,a.review,ROOT/'scripts/signing_mount_v19.py',ROOT/'scripts/signing_cartesian_v14.py',ROOT/'scripts/signing_pose_probe_v14.py',Path(__file__).resolve()]:bindings[str(path.relative_to(ROOT))]=sha(path)
 a.out.write_text(json.dumps(dict(status='PASS_CALIBRATED_GENERIC_HAND_ENDPOINTS',driver_sha256=m['driver_sha256'],solver_sha256=old['solver_sha256'],cases=rows,bindings=bindings,scope='New authored flange mount: physical mount/noop/positive/heldout geometry plus two independent actual endpoint controls. Unchanged solver invalid/unreachable and constrained-boundary regressions inherited with explicit bindings. No semantic success, straight Cartesian path, contact force, collision avoidance or global reachability claim.'),indent=2))
if __name__=='__main__':main()
