"""Independent physical confusion controls; never policy trajectories."""
import copy,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'outputs/claims/full_plan_20261022/tall_v10'
def main():
 positive=json.loads((BASE/'geometry02_spec.json').read_text())['candidate'];cases={}
 def variant(name):cases[name]=copy.deepcopy(positive);return cases[name]
 for name,targets in [('wrong_index_fist',{'right_index_MCP_FE':1.1,'right_index_PIP':1.2,'right_index_DIP':.8}),('wrong_open_fingers',{f'right_{d}_{j}':0 for d in ['middle','ring','pinky'] for j in ['MCP_FE','PIP','DIP']}),('wrong_thumb',{'right_thumb_IP':1.0}),('left_fist',{f'left_{d}_{j}':1 for d in ['index','middle','ring','pinky'] for j in ['MCP_FE','PIP','DIP']})]:variant(name)[0]['targets'].update(targets)
 s=variant('missing_initial_contact')
 for step in s:
  for g in step.get('hand_goals',[]):
   if g['side']=='right':g['palm_position_widths'][1]-=.2
 s=variant('wrong_direction');contact=next(x for x in s if x['name']=='initial_contact')['hand_goals'][0]['palm_position_widths'];s[-2]['hand_goals'][0]['palm_position_widths'][2]=contact[2]-.4
 for step in s:
  for g in step.get('hand_goals',[]):g['palm_position_widths'][2]+=.3
 s=variant('left_moves');g=copy.deepcopy(s[1]['hand_goals'][0]);g['palm_position_widths'][1]+=.2;s[-2]['hand_goals'].append(g)
 s=variant('wrong_palm')
 for step in s:
  for g in step.get('hand_goals',[]):
   if g['side']=='right':g['palm_normal_body']=[2**-.5,-2**-.5,0]
 s=variant('repeated');down=copy.deepcopy(s[3]);down.update(name='return_for_extra_stroke',seconds=1.2);s.extend([down,dict(name='repeat_ready',seconds=.4,targets={}),copy.deepcopy(s[-2]),copy.deepcopy(s[-1])])
 (BASE/'confusion_spec.json').write_text(json.dumps(cases,indent=2));expected={'positive':'PASS*','control':'FAIL','no_action':'FAIL',**{k:'FAIL' for k in cases}};(BASE/'expected_controls.json').write_text(json.dumps(expected,indent=2))
 print(list(cases))
if __name__=='__main__':main()
