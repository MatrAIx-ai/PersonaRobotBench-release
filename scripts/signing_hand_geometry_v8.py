"""Generic current-state collision geometry for policy; no sign labels or recipes."""
import json,os
from pathlib import Path
import numpy as np
from signing_hand_geometry_v6 import observe as base_observe
from signing_hand_contact_v7 import HandMeshes
from signing_measured_v2 import unit,rotation
ROOT=Path(os.environ.get('PRB_RUNTIME_ROOT',Path(__file__).resolve().parents[1]))
MAP=ROOT/'outputs/claims/full_plan_20261022/book_v7/hand_collision_map.json'

def observe(trace,verification):
 series=base_observe(trace,verification);raw=trace[-1];f=series[-1];mapping=json.loads(MAP.read_text());geometry=HandMeshes(mapping);measurement=geometry.measure(raw,verification)
 f['generic_interhand_collision_geometry']=measurement
 f['generic_interhand_collision_geometry']['meaning']='Current measured collision-hull geometry only, not task acceptance. Disabled physical self-collision does not imply surfaces may overlap. Distances are actual convex collision surfaces; no force/contact pressure is measured.'
 names=[Path(x).name for x in verification['link_paths']];p=dict(zip(names,map(np.array,raw['link_positions_m'])));R=dict(zip(names,map(rotation,raw['link_quaternions_wxyz'])))
 for side,h in f['hands'].items():
  radial=unit(p[side+'_index_PP']-p[side+'_pinky_PP']);distal=unit(p[side+'_middle_PP']-p[side+'_hand_C_MC']);distal=unit(distal-radial*(distal@radial));normal=unit(np.cross(radial,distal))*(-1 if side=='left' else 1);basis=np.stack([radial,distal,normal]);span=h['hand_span_m'];rows=[]
  for m in geometry.meshes:
   if not m['body'].startswith(side+'_'):continue
   points=m['points']@R[m['body']].T+p[m['body']];local=(points-p[side+'_hand_C_MC'])@basis.T/span;rows.append(dict(body=m['body'],minimum_palm_spans=local.min(axis=0).tolist(),maximum_palm_spans=local.max(axis=0).tolist()))
  h['collision_support_in_current_palm_frame']=dict(origin='hand_C_MC rigid origin',axes=['radial toward thumb','distal along palm','palmar calibrated normal'],units='hand spans',bodies=rows,validity='Current measured shape only. Recompute after changing fingers or wrist; these are bounds, not desired targets.')
 return series
