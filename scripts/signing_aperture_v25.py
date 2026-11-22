"""Generic measured thumb/finger aperture; no lexical class or success label."""
from pathlib import Path
import numpy as np
from signing_measured_v2 import unit

def measure(frame,verification):
 names=[Path(x).name for x in verification['link_paths']];raw=np.asarray(frame['link_positions_m'],float)
 if len(names)!=len(set(names)) or raw.shape!=(len(names),3) or not np.isfinite(raw).all():raise ValueError('invalid measured links')
 p=dict(zip(names,raw));out={}
 for side in ['left','right']:
  origin=p[side+'_index_PP'];span=float(np.linalg.norm(origin-p[side+'_pinky_PP']))
  if span<1e-6:raise ValueError('degenerate hand span')
  radial=unit(origin-p[side+'_pinky_PP']);distal=p[side+'_middle_PP']-p[side+'_hand_C_MC'];distal=unit(distal-radial*(distal@radial));palmar=unit(np.cross(radial,distal))*(-1 if side=='left' else 1);axes=np.stack([radial,distal,palmar]);tips={d:(axes@(p[side+'_'+d+'_fingertip']-origin)/span).tolist() for d in ['thumb','index','middle','ring','pinky']};thumbaxis=axes@unit(p[side+'_thumb_fingertip']-p[side+'_thumb_DP']);digits={}
  for d in ['index','middle','ring','pinky']:
   chain=np.array([p[side+'_'+d+'_'+x] for x in ['PP','MP','DP','fingertip']]);terminal=axes@unit(chain[-1]-chain[-2]);segments=np.diff(chain,axis=0);length=np.linalg.norm(segments,axis=1)
   if min(length)<1e-6:raise ValueError('degenerate digit')
   directions=segments/length[:,None];curvature=float(np.degrees(np.arccos(np.clip(np.sum(directions[:-1]*directions[1:],axis=1),-1,1))).sum());digits[d]=dict(terminal_axis_palm=terminal.tolist(),curvature_deg=curvature,reach_ratio=float(np.linalg.norm(chain[-1]-chain[0])/sum(length)),thumb_tip_distance_spans=float(np.linalg.norm(p[side+'_'+d+'_fingertip']-p[side+'_thumb_fingertip'])/span))
  out[side]=dict(hand_span_m=span,tips_palm_spans=tips,thumb_terminal_axis_palm=thumbaxis.tolist(),digits=digits,scope='Actual measured rigid-link aperture only; no handshape label, task success or force-contact inference')
 return out
