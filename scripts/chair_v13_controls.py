"""Scripted primary-variant confusion controls, never evaluated policy recipes."""
import json,copy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/claims/full_plan_20261022/chair_v13'
def main():
 positive=json.loads((OUT/'geometry03_spec.json').read_text())['candidate'];spec={'control':None,'no_action':None,'positive':positive}
 spec['one_tap']=copy.deepcopy(positive[:6]+positive[-1:])
 spec['repeated']=copy.deepcopy(positive[:8]+positive[6:8]+positive[-1:])
 wrong=copy.deepcopy(positive);wrong[5]['targets']=copy.deepcopy(positive[1]['targets']);spec['wrong_first_direction']=wrong
 for name,side,digits,flex in [('left_fist','left',['index','middle'],True),('right_flat','right',['index','middle'],False),('one_finger','right',['middle'],True)]:
  s=copy.deepcopy(positive)
  for d in digits:
   for j,x in [('MCP_FE',1.1 if flex else 0),('PIP',1.2 if flex else 0),('DIP',.8 if flex else 0)]:s[0]['targets'][f'{side}_{d}_{j}']=x
  spec[name]=s
 s=copy.deepcopy(positive)
 for n in s[0]['targets']:
  if '_thumb_' in n:s[0]['targets'][n]=0.
 spec['open_thumb']=s
 s=copy.deepcopy(positive)
 for step in s:
  if 'right_wrist_roll_joint' in step.get('targets',{}):step['targets']['right_wrist_roll_joint']+=1.
 spec['wrong_palm']=s
 s=copy.deepcopy(positive)
 for i in [5,7]:s[i]['targets']={n:.7*q+.3*positive[3]['targets'][n] for n,q in s[i]['targets'].items()}
 spec['miss_contact']=s
 s=copy.deepcopy(positive)
 for step in s:
  for side in ['left','right']:
   n=side+'_shoulder_pitch_joint'
   if n in step.get('targets',{}):step['targets'][n]+=1.
 spec['low_location']=s
 v=json.loads((OUT/'shape02/shape_attempt01/verification.json').read_text());limits=v['physical_spec']['limits']
 for name,sequence in spec.items():
  for step in sequence or []:
   for joint,value in step.get('targets',{}).items():assert limits[joint][0]<=value<=limits[joint][1],(name,joint,value)
 (OUT/'confusion_spec.json').write_text(json.dumps(spec,indent=2));(OUT/'expected_controls.json').write_text(json.dumps({n:'PASS*' if n=='positive' else 'FAIL' for n in spec},indent=2));(OUT/'negative_scope.json').write_text(json.dumps(dict(scope='Physical confusion tests. Low-location arm rotation may also alter palm orientation; report measured confounding, do not claim isolated location sensitivity. CPU whole-hand translation test independently isolates location. No scripted control is model success.',cases=list(spec)),indent=2))
if __name__=='__main__':main()
