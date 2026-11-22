"""Independent ACELE mechanical controls, never policy input."""
import copy,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];B=ROOT/'outputs/claims/full_plan_20261022/hurry_v22'
def controls():
 p=json.loads((B/'geometry04_spec.json').read_text())['candidate'];c={'control':None,'no_action':None,'positive':copy.deepcopy(p)}
 z=copy.deepcopy(p);z[1]['seconds']=4;z[2]['seconds']=4;c['slow_preparation']=z
 c['ready_noop']=copy.deepcopy(p[:4])+[dict(name='hold',seconds=3,targets={})]
 c['one_tap']=copy.deepcopy(p[:5])+[copy.deepcopy(p[-1])]
 c['repeated']=copy.deepcopy(p[:-1])+copy.deepcopy(p[5:])
 z=copy.deepcopy(p);z[4],z[5]=z[5],z[4];c['wrong_order']=z
 z=copy.deepcopy(p)
 for side in ['left','right']:
  for digit in ['index','middle']:z[0]['targets'][side+'_'+digit+'_MCP_FE']=.85
 c['bent_knuckles']=z
 z=copy.deepcopy(p)
 for side in ['left','right']:
  for digit in ['ring','pinky']:
   for joint in ['MCP_FE','PIP','DIP']:z[0]['targets'][side+'_'+digit+'_'+joint]=0.
 c['open_fingers']=z
 z=copy.deepcopy(p)
 for k in z[0]['targets']:
  if 'thumb_' in k:z[0]['targets'][k]=0.
 c['open_thumb']=z
 z=copy.deepcopy(p)
 for a in z:
  if 'right_wrist_roll_joint' in a['targets']:a['targets']['right_wrist_roll_joint']+=.8
 c['wrong_palm']=z
 z=copy.deepcopy(p);z[4]['targets']['left_shoulder_yaw_joint']=p[2]['targets']['left_shoulder_yaw_joint']+.35;c['left_moves']=z
 z=copy.deepcopy(p)
 for a in z:
  for side in ['left','right']:
   k=side+'_shoulder_pitch_joint'
   if k in a['targets']:a['targets'][k]+=.7
 c['wrong_location']=z
 return c
if __name__=='__main__':
 c=controls();(B/'formal_controls_spec.json').write_text(json.dumps(c,indent=2));(B/'expected_controls.json').write_text(json.dumps({n:('PASS*' if n in ['positive','slow_preparation'] else 'FAIL') for n in c},indent=2))
