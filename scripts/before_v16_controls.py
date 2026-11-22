"""Independent BEFORE calibration controls; never policy input or model results."""
import copy,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];B=ROOT/'outputs/claims/full_plan_20261022/before_v16'
def controls():
 positive=json.loads((B/'single_path19_bounded_spec.json').read_text())['candidate'];cases={'control':None,'no_action':None,'positive':copy.deepcopy(positive)}
 z=copy.deepcopy(positive);z[1]['seconds']=5;z[2]['seconds']=5;cases['slow_preparation']=z
 z=copy.deepcopy(positive);z[4]={'name':'no_lexical_motion','seconds':2,'targets':{}};cases['ready_noop']=z
 z=copy.deepcopy(positive)
 for k in z[0]['targets']:z[0]['targets'][k]=0.
 cases['wrong_flat_knuckles']=z
 z=copy.deepcopy(positive)
 for side in ['left','right']:
  z[0]['targets'].update({side+'_thumb_CMC_FE':.8,side+'_thumb_MCP_FE':1.,side+'_thumb_IP':1.})
 cases['wrong_thumb']=z
 z=copy.deepcopy(positive)
 for a in z:
  if 'right_wrist_roll_joint' in a['targets']:a['targets']['right_wrist_roll_joint']-=1.
 cases['wrong_palm']=z
 z=copy.deepcopy(positive);z[4]['targets']=json.loads((B/'forward_negative_targets.json').read_text());cases['wrong_direction']=z
 z=copy.deepcopy(positive);z=z[:-1]+[dict(name='return_forward',seconds=1.5,targets=copy.deepcopy(positive[2]['targets'])),copy.deepcopy(positive[4]),copy.deepcopy(positive[5])];cases['repeated']=z
 z=copy.deepcopy(positive);z[4]['targets']['left_shoulder_yaw_joint']=positive[1]['targets']['left_shoulder_yaw_joint']+.35;cases['left_moves']=z
 z=copy.deepcopy(positive)
 for a in z:
  for side in ['left','right']:
   k=side+'_shoulder_pitch_joint'
   if k in a['targets']:a['targets'][k]+=.7
 cases['wrong_location']=z
 return cases
if __name__=='__main__':
 (B/'formal_controls_spec.json').write_text(json.dumps(controls(),indent=2))
 (B/'expected_controls.json').write_text(json.dumps({n:('PASS*' if n in ['positive','slow_preparation'] else 'FAIL') for n in controls()},indent=2))
