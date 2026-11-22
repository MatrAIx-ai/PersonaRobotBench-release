"""Independent scripted collision-surface CHAIR calibration, never policy input."""
import json
from pathlib import Path
import numpy as np
from signing_arm_pose_design_v6 import solve as control_ik
from signing_arm_kinematics_v6 import differential
from signing_pose_probe_v11 import probe
from signing_arm_pose_design_v6 import predict
from signing_arm_kinematics_v6 import JOINTS
from signing_measured_v2 import rotation,unit
from signing_hand_contact_v7 import HandMeshes
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/claims/full_plan_20261022/chair_v13'
def goal(side,p):return dict(side=side,palm_position_widths=list(p),palm_normal_body=[0,0,-1],palm_distal_body=[0,-1,0] if side=='left' else [0,1,0])
def solve(frame,v,goals):
 targets=[];diagnostics={}
 for g in goals:
  side=g['side'];desired=np.r_[g['palm_position_widths'],g['palm_normal_body'],g['palm_distal_body']];fit=control_ik(frame,v,side,desired);q=[fit['targets'][side+'_'+x] for x in JOINTS];actual=np.array(differential(predict(frame,v,side,q),v)[side]['measured_feature']);error=actual-desired;p=float(np.linalg.norm(error[:3]));a=float(max(np.linalg.norm(error[3:6]),np.linalg.norm(error[6:])))
  if p>.02 or a>.03:raise ValueError(f'Independent calibration pose outside original accuracy: {side}, position={p},axis={a}')
  targets.extend(dict(joint=n,position_rad=x) for n,x in fit['targets'].items());diagnostics[side]=dict(position_error_widths=p,axis_error=a,scope='Offline scripted fixture; endpoint residual checked independently, no policy action substituted')
 return dict(joint_targets=targets,diagnostics=diagnostics)
def main():
 base=OUT/'shape02/shape_attempt01';frame=json.loads((base/'trace.json').read_text())[-1];v=json.loads((base/'verification.json').read_text());left=goal('left',[1.2,.2,.7]);right=goal('right',[1.1,-.2,1.3]);proposal=probe(frame,v,[left,right]);(OUT/'initial_pose_projection.json').write_text(json.dumps(proposal,indent=2));left=proposal['hands']['left']['estimated_reachable_goal'];right=proposal['hands']['right']['estimated_reachable_goal'];fit=solve(frame,v,[left,right]);f=frame;targets={x['joint']:x['position_rad'] for x in fit['joint_targets']}
 for side in ['left','right']:f=predict(f,v,side,[targets[side+'_'+x] for x in JOINTS])
 names=[Path(x).name for x in v['link_paths']];p=dict(zip(names,map(np.array,f['link_positions_m'])));R=dict(zip(names,map(rotation,f['link_quaternions_wxyz'])));lateral=unit(p['left_shoulder_pitch_link']-p['right_shoulder_pitch_link']);head=p['torso_link']+R['torso_link']@np.array([.0077774,.000021,.3836842]);up=unit(head-p['pelvis']-lateral*((head-p['pelvis'])@lateral));axes=np.stack([unit(np.cross(lateral,up)),lateral,up]);width=np.linalg.norm(p['left_shoulder_pitch_link']-p['right_shoulder_pitch_link']);meshes=HandMeshes(json.loads((ROOT/'outputs/claims/full_plan_20261022/book_v7/hand_collision_map.json').read_text())).meshes
 def points(name):
  m=next(x for x in meshes if x['body']==name);return (m['points']@R[name].T+p[name]-p['pelvis'])@axes.T/width
 support=np.concatenate([points('left_'+d+'_'+part) for d in ['index','middle'] for part in ['MP','DP','elastomer']]);tips=np.concatenate([points('right_'+d+'_elastomer') for d in ['index','middle']]);span=np.linalg.norm(p['left_index_PP']-p['left_pinky_PP']);shift=support.mean(0)-tips.mean(0);shift[2]=support[:,2].max()-tips[:,2].min()+.05*span/width;contact=np.array(right['palm_position_widths'])+shift;low=dict(right,palm_position_widths=contact.tolist());high=dict(right,palm_position_widths=(contact+[0,0,.2]).tolist());(OUT/'proposed_contact_geometry.json').write_text(json.dumps(dict(left=left,high=high,low=low,support_bounds=[support.min(0).tolist(),support.max(0).tolist()],tip_bounds=[tips.min(0).tolist(),tips.max(0).tolist()]),indent=2));fits={n:solve(frame,v,[g])['diagnostics'] for n,g in [('left',left),('upper',high),('contact',low)]};shape=json.loads((OUT/'shape02_spec.json').read_text())['shape'][0]['targets']
 sequence=[dict(name='independent_H_anatomy',seconds=2,targets=shape),dict(name='stationary_left_H',seconds=2,targets={},hand_goals=[left]),dict(name='right_hover',seconds=2,targets={},hand_goals=[high]),dict(name='ready_hold',seconds=.4,targets={}),dict(name='first_down',seconds=.6,targets={},hand_goals=[low]),dict(name='reset_up',seconds=.6,targets={},hand_goals=[high]),dict(name='second_down',seconds=.6,targets={},hand_goals=[low]),dict(name='final_hold',seconds=.4,targets={})]
 (OUT/'geometry_spec.json').write_text(json.dumps({'candidate':sequence},indent=2));(OUT/'geometry_design.json').write_text(json.dumps(dict(scope='Scripted anatomy/contact calibration, no evaluated model. Released finger collision hulls determine contact-height proposal; small gap0.05 span. Actual raw measurement must validate source conditions.',fits=fits,left=left,high=high,contact=low),indent=2))
if __name__=='__main__':main()
