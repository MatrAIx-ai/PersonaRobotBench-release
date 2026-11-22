"""Physical fixed-mount and held-out arm-geometry reconciliation, no task PASS."""
import argparse,json,hashlib,subprocess
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from signing_mount_v28 import specification
from signing_measured_v2 import rotation
from signing_arm_pose_design_v6 import predict
from signing_arm_kinematics_v6 import JOINTS,differential
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--review',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.root=a.root.resolve();a.review=a.review.resolve();a.out=a.out.resolve();driver=sha(ROOT/'scripts/components_signing_generic_v28.py');rows=[];bindings={};translation_error=0.;angle_error=0.;prediction_error=0.
 expected={'control','no_action','independent_wrist_rotation','heldout_arm_and_shape'}
 selected={}
 for name in expected:
  completed=[r for r in a.root.glob(name+'_attempt*') if (r/'verification.json').exists() and read(r/'verification.json')['status']=='EXECUTED']
  assert len(completed)==1,(name,completed)
  selected[name]=completed[0]
 runs=list(selected.values())
 for run in sorted(runs):
  v=read(run/'verification.json');t=read(run/'trace.json');assert v['status']=='EXECUTED' and v['pose_updates_after_reset']==0 and v['implementation_sha256']==driver
  names=[Path(x).name for x in v['link_paths']];idx={n:i for i,n in enumerate(names)}
  caps=np.array([1.8 if any(x in n for x in ['wrist_','thumb_','index_','middle_','ring_','pinky_']) else .8 for n in v['joint_names']])
  for f in t:
   assert all(np.isfinite(f[k]).all() for k in ['joint_positions_rad','link_positions_m','link_quaternions_wxyz']) and np.all(np.abs(f['commanded_joint_velocities_rad_s'])<=caps+1e-12)
   for side in ['left','right']:
    s=specification(side);assert v['physical_spec']['hand_mount'][side]==s
    wi=idx[side+'_wrist_yaw_link'];hi=idx[side+'_hand_C_MC'];Rw=rotation(f['link_quaternions_wxyz'][wi]);Rh=rotation(f['link_quaternions_wxyz'][hi]);actual=Rw.T@(np.array(f['link_positions_m'][hi])-f['link_positions_m'][wi]);relative=Rw.T@Rh
    translation_error=max(translation_error,float(np.linalg.norm(actual-s['translation_in_wrist_m'])));angle_error=max(angle_error,float(np.linalg.norm(Rotation.from_matrix(rotation(s['rotation_hand_to_wrist_wxyz']).T@relative).as_rotvec())))
  if run.name.rsplit('_attempt',1)[0] in ['independent_wrist_rotation','heldout_arm_and_shape']:
   initial=t[14];final=t[-1];q=dict(zip(v['joint_names'],final['joint_positions_rad']));pred=initial
   for side in ['left','right']:pred=predict(pred,v,side,[q[side+'_'+x] for x in JOINTS])
   actual=differential(final,v);estimated=differential(pred,v)
   prediction_error=max(prediction_error,max(float(np.max(np.abs(np.array(actual[s]['measured_feature'])-estimated[s]['measured_feature']))) for s in ['left','right']))
  frames=int(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames','-of','default=nw=1:nk=1',str(run/'replay.mp4')]));assert frames==len(t)
  rows.append(dict(name=run.name,frames=frames))
  for name in ['verification.json','trace.json','replay.mp4']:
   f=run/name;bindings[str(f.relative_to(ROOT))]=sha(f)
 assert translation_error<=.0001 and angle_error<=.001 and prediction_error<=.03
 v=read(selected['control']/'verification.json');assert v['actuation_control']['measured_delta_rad']>=.1 and v['actuation_control']['max_joint_error_rad']<=.2
 assert read(selected['no_action']/'verification.json')['no_action_max_drift_rad']<=.03
 review=read(a.review);assert review['viewed']
 assert set(review['reviewed_controls'])==expected and all(review['reviewed_controls'].values())
 for f,h in review['images'].items():assert sha(ROOT/f)==h;bindings[f]=h
 for f in [a.review,ROOT/'scripts/signing_mount_v28.py',ROOT/'scripts/validate_signing_mount_v28.py',ROOT/'outputs/claims/full_plan_20261022/mount_v28/calibration_specification.json']:
  bindings[str(f.relative_to(ROOT))]=sha(f)
 a.out.write_text(json.dumps(dict(status='PASS_PHYSICAL_MOUNT_AND_LOCAL_ARM_GEOMETRY',driver_sha256=driver,cases=rows,max_mount_translation_error_m=translation_error,max_mount_rotation_error_rad=angle_error,max_heldout_arm_feature_prediction_error=prediction_error,bindings=bindings,scope='Authored fixed flange alignment only. No semantic success, manufacturer hardware certification, contact force or generic IK endpoint gate; additional endpoint controls required before model use.'),indent=2))
if __name__=='__main__':main()
