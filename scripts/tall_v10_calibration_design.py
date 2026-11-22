"""Independent scripted TALL geometry proposal, never an evaluated policy."""
import json,hashlib,sys
from pathlib import Path
import numpy as np
from signing_cartesian_v9 import solve
from signing_arm_pose_design_v6 import predict
from signing_arm_kinematics_v6 import JOINTS
from signing_measured_v2 import unit,rotation
from signing_hand_contact_v7 import HandMeshes
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'outputs/claims/full_plan_20261022';OUT=BASE/'tall_v10'
def goal(side,p):return dict(side=side,palm_position_widths=list(p),palm_normal_body=[1,0,0],palm_distal_body=[0,0,1])
def main():
 p=BASE/'cartesian_v9/controls01/no_action_attempt01';frame=json.loads((p/'trace.json').read_text())[-1];v=json.loads((p/'verification.json').read_text());left=goal('left',[.8,.15,1.25]);right=goal('right',[1.2,.1,.8]);fit=solve(frame,v,[left,right]);f=frame
 for side in ['left','right']:
  targets={x['joint']:x['position_rad'] for x in fit['joint_targets']};f=predict(f,v,side,[targets[side+'_'+x] for x in JOINTS])
 names=[Path(x).name for x in v['link_paths']];P=dict(zip(names,map(np.array,f['link_positions_m'])));R=dict(zip(names,map(rotation,f['link_quaternions_wxyz'])));lateral=unit(P['left_shoulder_pitch_link']-P['right_shoulder_pitch_link']);head=P['torso_link']+R['torso_link']@np.array([.0077774,.000021,.3836842]);up=head-P['pelvis'];up=unit(up-lateral*(up@lateral));forward=unit(np.cross(lateral,up));basis=np.stack([forward,lateral,up]);width=np.linalg.norm(P['left_shoulder_pitch_link']-P['right_shoulder_pitch_link']);mapping=json.loads((BASE/'book_v7/hand_collision_map.json').read_text());meshes=HandMeshes(mapping).meshes
 def points(name):
  m=next(x for x in meshes if x['body']==name);return (m['points']@R[name].T+P[name]-P['pelvis'])@basis.T/width
 a=points('left_hand_C_MC');b=points('right_index_elastomer');span=np.linalg.norm(P['left_index_PP']-P['left_pinky_PP']);gap=.05*span/width
 shift=a.mean(0)-b.mean(0);shift[0]=a[:,0].max()-b[:,0].min()+gap;contact=np.array(right['palm_position_widths'])+shift;right_contact=goal('right',contact);right_clear=goal('right',contact+[.3,0,0]);right_end=goal('right',contact+[0,0,.4]);fits={n:solve(frame,v,[g])['diagnostics'] for n,g in [('contact',right_contact),('clear',right_clear),('end',right_end)]}
 shape={}
 for digit in ['middle','ring','pinky']:
  for joint,value in [('MCP_FE',1.1),('PIP',1.2),('DIP',.8)]:
   name='right_'+digit+'_'+joint;lo,hi=v['physical_spec']['limits'][name];assert lo<=value<=hi;shape[name]=value
 seq=[dict(name='independent_index_shape',seconds=1,targets=shape),dict(name='left_reference_palm',seconds=2,targets={},hand_goals=[left]),dict(name='right_clearance',seconds=2,targets={},hand_goals=[right_clear]),dict(name='initial_contact',seconds=1,targets={},hand_goals=[right_contact]),dict(name='ready',seconds=.4,targets={}),dict(name='rise',seconds=1.2,targets={},hand_goals=[right_end]),dict(name='final_hold',seconds=.4,targets={})]
 OUT.mkdir(exist_ok=True);(OUT/'geometry_spec.json').write_text(json.dumps({'candidate':seq},indent=2));(OUT/'geometry_design.json').write_text(json.dumps(dict(scope='Scripted calibration only, never policy. Flat reference palm and upward index variant from selected source. Static mesh support aligns index collision hull in front of palm with0.05 hand-span gap; physically validate before acceptance. Finger targets are calibration anatomy, not model input.',control_trace_sha256=hashlib.sha256((p/'trace.json').read_bytes()).hexdigest(),left=left,right_contact=right_contact,right_end=right_end,gap_m=gap*width,fits=fits),indent=2));print('written',OUT/'geometry_spec.json')
if __name__=='__main__':main()
