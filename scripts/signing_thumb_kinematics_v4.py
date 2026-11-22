"""Generic measured-state thumb differential, no sign goal/target/trajectory.
USD joint body0 anchor/rotation + actual rigid transforms, SI radians.
"""
from pathlib import Path
import numpy as np
from signing_measured_v2 import unit,rotation
JOINTS=['CMC_FE','CMC_AA','MCP_FE','MCP_AA','IP']
def differential(frame,verification):
 names=[Path(p).name for p in verification['link_paths']]
 if len(names)!=len(set(names)):raise ValueError('ambiguous link names')
 pos=np.asarray(frame['link_positions_m']);rot=np.asarray(frame['link_quaternions_wxyz']);q=np.asarray(frame['joint_positions_rad'])
 if pos.shape!=(len(names),3) or rot.shape!=(len(names),4) or not all(np.isfinite(x).all() for x in [pos,rot,q]):raise ValueError('missing/nonfinite measured state')
 p=dict(zip(names,pos));r=dict(zip(names,rot));qs=dict(zip(verification['joint_names'],q));spec=verification['physical_spec'];result={}
 for side in ['left','right']:
  origin=p[side+'_index_PP'];radial=unit(origin-p[side+'_pinky_PP']);distal=unit(p[side+'_middle_PP']-p[side+'_hand_C_MC']);distal=unit(distal-radial*(distal@radial));palmar=unit(np.cross(radial,distal))*(-1 if side=='left' else 1);basis=np.stack([radial,distal,palmar]);span=np.linalg.norm(origin-p[side+'_pinky_PP']);tip=p[side+'_thumb_fingertip'];axis=unit(tip-p[side+'_thumb_DP']);columns=[];joints=[side+'_thumb_'+j for j in JOINTS]
  for name in joints:
   lo,hi=spec['limits'][name]
   if not lo-.01<=qs[name]<=hi+.01:raise ValueError('measured joint outside validated physical limits')
   meta=spec['thumb_joint_frames'][name];R=rotation(r[meta['parent']]);pivot=p[meta['parent']]+R@np.asarray(meta['local_position_m']);direction=R@rotation(meta['local_rotation_wxyz'])@np.eye(3)['XYZ'.index(meta['axis'])]
   columns.append(np.r_[basis@np.cross(direction,tip-pivot)/span,basis@np.cross(direction,axis)])
  result[side]=dict(joint_order=joints,current_joint_rad=[float(qs[n]) for n in joints],joint_limits_rad=[spec['limits'][n] for n in joints],feature_order=['tip_radial_span','tip_distal_span','tip_palmar_span','axis_radial','axis_distal','axis_palmar'],measured_feature=np.r_[basis@(tip-origin)/span,basis@axis].tolist(),jacobian_per_radian=np.array(columns).T.tolist(),hand_span_m=float(span),local_prediction_rule='feature_after approximately measured_feature + jacobian_per_radian @ delta_joint_rad. For larger motion relinearize from new measured state; never assume global linearity.',local_validity=dict(max_sum_abs_delta_rad=.15,expected_error_bound_span_or_unit=.04,calibration_status='REQUIRES_FROZEN_PHYSICAL_VALIDATION'),semantic_goal_used=False)
 return result
