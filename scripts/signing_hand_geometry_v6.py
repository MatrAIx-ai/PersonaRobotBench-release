"""Generic measured hand relationships; no task criteria or motion recipes."""
from pathlib import Path
import numpy as np
from signing_go_v3 import observe as base_observe
from signing_measured_v2 import unit,rotation

def observe(trace,verification):
 series=base_observe(trace,verification);names=[Path(x).name for x in verification['link_paths']]
 for raw,f in zip(trace,series):
  p=dict(zip(names,map(np.array,raw['link_positions_m'])));q=dict(zip(names,raw['link_quaternions_wxyz']));spans=[]
  for side,h in f['hands'].items():
   h.pop('shape_terms',None);h.pop('full_shape',None);spans.append(h['hand_span_m'])
   thumb=unit(p[side+'_thumb_fingertip']-p[side+'_thumb_DP']);proximal=unit(p[side+'_thumb_DP']-p[side+'_thumb_PP']);index=unit(p[side+'_index_fingertip']-p[side+'_index_PP'])
   h['thumb_distal_bend_deg']=float(np.degrees(np.arccos(np.clip(thumb@proximal,-1,1))));h['thumb_index_alignment']=float(thumb@index);h['palm_torso_m']=(rotation(q['torso_link']).T@(p[side+'_hand_C_MC']-p['torso_link'])).tolist()
  span=float(np.mean(spans));f['ulnar_base_separation_spans']=float(np.linalg.norm(p['left_pinky_PP']-p['right_pinky_PP'])/span);f['ulnar_tip_separation_spans']=float(np.linalg.norm(p['left_pinky_fingertip']-p['right_pinky_fingertip'])/span)
 return series
