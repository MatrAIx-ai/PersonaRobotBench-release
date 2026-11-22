"""Private independent ABI control cases, never policy instructions or actions."""
import copy,json
from pathlib import Path
B=Path('outputs/claims/full_plan_20261022/brother_v26')
def cases():
 p=json.loads((B/'geometry09_spec.json').read_text())['candidate'];out={'control':None,'no_action':None,'positive':copy.deepcopy(p)}
 q=copy.deepcopy(p);q[1]['seconds']=4.5;out['slow_preparation']=q
 out['ready_noop']=copy.deepcopy(p[:3]+[p[-1]])
 q=copy.deepcopy(p);q[0]['targets'].update(right_thumb_MCP_FE=1.,right_thumb_IP=.8);out['folded_thumb']=q
 q=copy.deepcopy(p)
 for k in q[0]['targets']:q[0]['targets'][k]=0.
 out['open_fingers']=q
 q=copy.deepcopy(p)
 for k in q[0]['targets']:
  if k.endswith('MCP_FE'):q[0]['targets'][k]=0.
 out['unfolded_knuckles']=q
 q=copy.deepcopy(p);q[1]['targets']['right_wrist_roll_joint']-=.7;out['wrong_initial_orientation']=q
 q=copy.deepcopy(p);q[1]['targets']=copy.deepcopy(p[3]['targets']);out['missing_head_contact']=q
 q=copy.deepcopy(p);q[3]['targets']={k:x+.25*(x-p[3]['targets'][k]) for k,x in p[1]['targets'].items()};out['reverse_direction']=q
 out['repeated']=copy.deepcopy(p+p[1:])
 return out
if __name__=='__main__':
 out=cases();v=json.loads((B/'geometry09/candidate_attempt01/verification.json').read_text());limits=v['physical_spec']['limits']
 for steps in out.values():
  for step in steps or []:
   for k,x in step['targets'].items():assert limits[k][0]<=x<=limits[k][1],(k,x,limits[k])
 (B/'formal_controls_spec.json').write_text(json.dumps(out,indent=2));(B/'expected_controls.json').write_text(json.dumps({n:'PASS*' if n in ['positive','slow_preparation'] else 'FAIL' for n in out},indent=2))
