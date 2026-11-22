"""Generic actual-state arm differential; no sign labels, target recipe or query data."""
from pathlib import Path
import numpy as np
from signing_measured_v2 import unit,rotation
JOINTS=['shoulder_pitch_joint','shoulder_roll_joint','shoulder_yaw_joint','elbow_joint','wrist_roll_joint','wrist_pitch_joint','wrist_yaw_joint']
def differential(frame,verification):
 names=[Path(p).name for p in verification['link_paths']]
 if len(names)!=len(set(names)):raise ValueError('ambiguous rigid names')
 pos=np.asarray(frame['link_positions_m'],float);rot=np.asarray(frame['link_quaternions_wxyz'],float);q=np.asarray(frame['joint_positions_rad'],float)
 if pos.shape!=(len(names),3) or rot.shape!=(len(names),4) or not all(np.isfinite(x).all() for x in [pos,rot,q]):raise ValueError('missing/nonfinite rigid state')
 p=dict(zip(names,pos));r=dict(zip(names,rot));qs=dict(zip(verification['joint_names'],q));spec=verification['physical_spec'];result={}
 head=p['torso_link']+rotation(r['torso_link'])@np.array([.0077774,.000021,.3836842]);lateral=unit(p['left_shoulder_pitch_link']-p['right_shoulder_pitch_link']);up=head-p['pelvis'];up=unit(up-lateral*(up@lateral));forward=unit(np.cross(lateral,up));basis=np.stack([forward,lateral,up]);width=np.linalg.norm(p['left_shoulder_pitch_link']-p['right_shoulder_pitch_link'])
 if forward@(rotation(r['torso_link'])@np.array([1,0,0]))<.8:raise ValueError('mirrored body frame')
 for side in ['left','right']:
  palm=p[side+'_hand_C_MC'];radial=unit(p[side+'_index_PP']-p[side+'_pinky_PP']);distal=unit(p[side+'_middle_PP']-palm);normal=unit(np.cross(radial,distal))*(-1 if side=='left' else 1);joints=[side+'_'+j for j in JOINTS];columns=[]
  for name in joints:
   lo,hi=spec['limits'][name]
   if not lo-.01<=qs[name]<=hi+.01:raise ValueError('joint outside limits')
   meta=spec['joint_frames'][name];R=rotation(r[meta['parent']]);pivot=p[meta['parent']]+R@np.asarray(meta['local_position_m']);axis=R@rotation(meta['local_rotation_wxyz'])@np.eye(3)['XYZ'.index(meta['axis'])];columns.append(np.r_[basis@np.cross(axis,palm-pivot)/width,basis@np.cross(axis,normal),basis@np.cross(axis,distal)])
  result[side]=dict(joint_order=joints,current_joint_rad=[float(qs[n]) for n in joints],joint_limits_rad=[spec['limits'][n] for n in joints],feature_order=['palm_forward_widths','palm_left_widths','palm_up_widths','normal_forward','normal_left','normal_up','distal_forward','distal_left','distal_up'],measured_feature=np.r_[basis@(palm-p['pelvis'])/width,basis@normal,basis@distal].tolist(),jacobian_per_radian=np.array(columns).T.tolist(),local_validity=dict(max_sum_abs_delta_rad=.12,error_bound_feature_units=.03,status='REQUIRES_PHYSICAL_VALIDATION'),meaning='Local actual-state derivative only. Recompute after motion; not globally linear. Finger targets held while using this arm differential.',semantic_goal_used=False)
 return result
