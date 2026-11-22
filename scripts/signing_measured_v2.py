"""Interpretable measured components. Never sufficient for linguistic PASS.
Only rigid measurements enter features; no action targets/text or query motion.
"""
import hashlib,json
from pathlib import Path
import numpy as np
VERSION='2.2-motion-weighted-components'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def unit(v):
 v=np.asarray(v,float); n=np.linalg.norm(v)
 if not np.isfinite(v).all() or n<1e-7: raise ValueError('degenerate/nonfinite geometry')
 return v/n

def rotation(q):
 w,x,y,z=unit(q)
 return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

def features(trace,verification,calibration=None):
 names=[Path(p).name for p in verification['link_paths']]
 if len(names)!=len(set(names)): raise ValueError('duplicate rigid name')
 output=[];prev=-1
 for frame in trace:
  t=float(frame['t'])
  if not np.isfinite(t) or t<=prev: raise ValueError('nonmonotonic time')
  prev=t; points=np.asarray(frame['link_positions_m'],float);quats=np.asarray(frame['link_quaternions_wxyz'],float)
  if points.shape!=(len(names),3) or quats.shape!=(len(names),4) or not np.isfinite(points).all() or not np.isfinite(quats).all(): raise ValueError('missing/nonfinite measurements')
  p=dict(zip(names,points));q=dict(zip(names,quats));pelvis=p['pelvis']
  # Released head mesh bounding-box center relative to rigid torso, independently probed USD.
  head=p['torso_link']+rotation(q['torso_link'])@np.array([.0077774,.000021,.3836842])
  lateral=unit(p['left_shoulder_pitch_link']-p['right_shoulder_pitch_link'])
  up=head-pelvis;up=unit(up-lateral*np.dot(up,lateral));forward=unit(np.cross(lateral,up))
  axes=np.stack([forward,lateral,up]); torso_forward=rotation(q['torso_link'])@np.array([1.,0,0])
  if np.dot(forward,torso_forward)<.8: raise ValueError('mirrored/inconsistent anatomical frame')
  scale=float(np.linalg.norm(p['left_shoulder_pitch_link']-p['right_shoulder_pitch_link']))
  item={'t':t,'phase':frame.get('phase'),'shoulder_width_m':scale,'head_center_m':head.tolist(),'hands':{}}
  for side in ['left','right']:
   palm=p[side+'_hand_C_MC'];radial=unit(p[side+'_index_PP']-p[side+'_pinky_PP']);distal=unit(p[side+'_middle_PP']-palm)
   unsigned=unit(np.cross(radial,distal));digits={}
   for digit in ['thumb','index','middle','ring','pinky']:
    chain=['MC','PP','DP','fingertip'] if digit=='thumb' else ['PP','MP','DP','fingertip']
    c=np.array([p[f'{side}_{digit}_{part}'] for part in chain]);segments=np.diff(c,axis=0);length=np.linalg.norm(segments,axis=1)
    if min(length)<1e-6: raise ValueError('degenerate digit')
    directions=segments/length[:,None]
    angles=np.arccos(np.clip(np.sum(directions[:-1]*directions[1:],axis=1),-1,1))
    digits[digit]={'curvature_deg':float(np.degrees(angles).sum()),'reach_ratio':float(np.linalg.norm(c[-1]-c[0])/length.sum()),'tip_body':(axes@(c[-1]-pelvis)/scale).tolist()}
   normal = None if calibration is None else (axes@unsigned*calibration[side]['sign']).tolist()
   item['hands'][side]={'palm_normal_body':normal,'digits':digits,'palm_body':(axes@(palm-pelvis)/scale).tolist(),'palm_unsigned_normal_body':(axes@unsigned).tolist(),'palm_normal_status':'PHYSICAL_FLEX_CALIBRATED' if calibration else 'SIGN_REQUIRES_PHYSICAL_FLEX_CALIBRATION','head_distance_shoulder_widths':float(np.linalg.norm(palm-head)/scale),'opposite_palm_distance_m':float(np.linalg.norm(palm-p[('right' if side=='left' else 'left')+'_hand_C_MC']))}
  output.append(item)
 if len(output)<3: raise ValueError('insufficient temporal samples')
 return output

def ordered_excursions(values,minimum=.15):
 """Signed consecutive excursions after hysteresis, preserving order (body-width units)."""
 if len(values)<2:return []
 anchor=float(values[0]);result=[]
 for value in values[1:]:
  delta=float(value)-anchor
  if abs(delta)>=minimum:
   sign=1 if delta>0 else -1
   if not result or result[-1]!=sign:result.append(sign)
   anchor=float(value)
 return result

def strokes(times,values,shapes,minimum=.15):
 """Hysteretic directed segments with concurrent shape fractions, never extrema-only."""
 anchor=0; events=[]
 for i in range(1,len(values)):
  delta=values[i]-values[anchor]
  if abs(delta)>=minimum:
   sign=1 if delta>0 else -1
   if events and events[-1]['direction']==sign:
    e=events[-1];e['end']=i
   else:
    e={'direction':sign,'start':anchor,'end':i};events.append(e)
   anchor=i
 for e in events:
  a,b=e['start'],e['end']
  # Evaluate shape during measured motion, not stationary preparation/hold.
  # A dwell must not change the result for an otherwise identical physical stroke.
  weights=np.abs(np.diff(values[a:b+1]));valid=np.array([shapes[i] and shapes[i+1] for i in range(a,b)])
  denominator=float(weights.sum())
  fraction=float(weights@valid/denominator) if denominator>1e-9 else 0.
  moving=[i for i in range(a,b) if abs(values[i+1]-values[i])/(times[i+1]-times[i])>.02]
  onset=moving[0] if moving else a
  e.update(start_s=times[onset],end_s=times[b],duration_s=times[b]-times[onset],displacement=values[b]-values[a],concurrent_shape_fraction=fraction,shape_fraction_basis='absolute measured displacement weights; both edge endpoints must match')
 return events

def diagnose(series,language,gloss):
 result={'version':VERSION,'automatic_task_success':'NOT_VALIDATED','sufficiency':False,'components':{},'gaps':['Thresholds are engineering component definitions, not independently annotated linguistic decision boundaries.','Palm chirality calibration and sign-specific timing/orientation completeness required.','Nonmanual requirements and documented variant equivalence not certified.']}
 active=[f for f in series if f.get('phase')!='initial_settle']
 if not active:raise ValueError('no measured active frames')
 if (language,gloss)==('ASL','go'):
  for side in ['left','right']:
   hands=[f['hands'][side] for f in active]
   shaped=[h['digits']['index']['curvature_deg']<=25 and all(h['digits'][d]['curvature_deg']>=60 for d in ['middle','ring','pinky']) for h in hands]
   x=[h['digits']['index']['tip_body'][0] for h in hands]
   events=strokes([f['t'] for f in active],x,shaped)
   result['components'][side]={'strokes':events,'single_forward_stroke':sum(e['direction']==1 for e in events)==1,'index_shape_fraction':sum(shaped)/len(shaped),'signed_forward_excursions':ordered_excursions(x),'forward_net_shoulder_widths':x[-1]-x[0],'component_status':'COMPONENT_PASS' if any(e['direction']==1 and e['concurrent_shape_fraction']>=.8 for e in events) else 'MEASURED_CONSTRAINT_FAIL'}
 elif (language,gloss)==('TID','hungry'):
  h=[f['hands']['right'] for f in active];flat=[all(a['digits'][d]['curvature_deg']<=25 for d in ['index','middle','ring','pinky']) for a in h]
  seq=ordered_excursions([a['palm_body'][1] for a in h])
  events=strokes([f['t'] for f in active],[a['palm_body'][1] for a in h],flat)
  normals=[a['palm_normal_body'] for a in h];up=None if any(n is None for n in normals) else sum(n[2]>=2**-.5 for n in normals)/len(normals)
  result['components']['right']={'strokes':events,'palm_up_fraction':up,'flat_hand_fraction':sum(flat)/len(flat),'lateral_sequence':seq,'reversals':max(0,len(seq)-1),'component_status':'COMPONENT_PASS' if len(events)>=2 and all(e['concurrent_shape_fraction']>=.8 for e in events) else 'MEASURED_CONSTRAINT_FAIL','abdomen_location':'NOT_VALIDATED','palm_up':'NOT_VALIDATED'}
 else:result['gaps'].append('No class-specific executable contract implemented.')
 return result

def evaluate(run,out,language,gloss,calibration_path=None):
 run=Path(run);out=Path(out);out.mkdir(parents=True,exist_ok=False)
 v=json.loads((run/'verification.json').read_text())
 if v.get('mode')=='astra':
  index=json.loads((Path(__file__).resolve().parents[1]/'motion_player/index.json').read_text())['samples']
  row=next(r for r in index if r['number']==v['clip'])
  expected_language='TID' if row['dataset']=='autsl' else 'ASL'
  if (language,gloss)!=(expected_language,row['action']):raise ValueError('wrong language/gloss for measured episode source')
 s=features(json.loads((run/'trace.json').read_text()),v,load_calibration(calibration_path) if calibration_path else None)
 (out/'timeseries.json').write_text(json.dumps(s,allow_nan=False))
 d=diagnose(s,language,gloss);d.update(calibration_sha256=sha(calibration_path) if calibration_path else None,trace_sha256=sha(run/'trace.json'),verification_sha256=sha(run/'verification.json'),checker_sha256=sha(__file__),timeseries_sha256=sha(out/'timeseries.json'),language=language,gloss=gloss,exploratory=True)
 (out/'diagnosis.json').write_text(json.dumps(d,indent=2));return d


def verify_binding(path,expected):
 if sha(path)!=expected:raise ValueError('evidence SHA256 mismatch')

def load_calibration(path):
 c=json.loads(Path(path).read_text())
 root=Path(path).resolve().parents[1]/'physical_calibration01/flex'
 verify_binding(root/'trace.json',c['trace_sha256']);verify_binding(root/'verification.json',c['verification_sha256'])
 for side in ['left','right']:
  if c[side]['sign'] not in [-1,1] or abs(c[side]['flex_projection_m'])<.02 or c[side]['sign']!=int(np.sign(c[side]['flex_projection_m'])):raise ValueError('invalid physical normal calibration')
 return c

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);p.add_argument('--out',required=True);p.add_argument('--language',choices=['ASL','TID'],required=True);p.add_argument('--gloss',required=True);p.add_argument('--calibration');a=p.parse_args()
 evaluate(a.run,a.out,a.language,a.gloss,a.calibration)
