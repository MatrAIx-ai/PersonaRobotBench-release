"""Scoped bilateral forward ASL GO manual-form criterion, using measured rigid states.
No target/action text, query trajectory or phase labels enter lexical segmentation.
"""
import json,hashlib,argparse,os
from pathlib import Path
import numpy as np
from signing_measured_v2 import features,unit,rotation,load_calibration
ROOT=Path(os.environ.get('PRB_RUNTIME_ROOT',Path(__file__).resolve().parents[1]))
CAL=ROOT/'outputs/claims/signing_semantics_v2_20261019/asset_calibration/palm_sign.json'
VERSION='GO-MANUAL-FORWARD-3.1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def point_segment(p,a,b):
 v=b-a;return float(np.linalg.norm(p-(a+v*np.clip((p-a)@v/(v@v),0,1))))
def observe(trace,verification):
 series=features(trace,verification,load_calibration(CAL));names=[Path(p).name for p in verification['link_paths']]
 for f,out in zip(trace,series):
  p=dict(zip(names,map(np.array,f['link_positions_m'])));q=dict(zip(names,f['link_quaternions_wxyz']));pelvis=p['pelvis'];head=np.array(out['head_center_m']);left=unit(p['left_shoulder_pitch_link']-p['right_shoulder_pitch_link']);up=unit((head-pelvis)-left*((head-pelvis)@left));axes=np.stack([unit(np.cross(left,up)),left,up])
  for side in ['left','right']:
   h=out['hands'][side];origin=p[side+'_index_PP'];span=np.linalg.norm(origin-p[side+'_pinky_PP']);radial=unit(origin-p[side+'_pinky_PP']);distal=unit(p[side+'_middle_PP']-p[side+'_hand_C_MC']);distal=unit(distal-radial*(distal@radial));normal=unit(np.cross(radial,distal))*(-1 if side=='left' else 1);basis=np.stack([radial,distal,normal]);tip=p[side+'_thumb_fingertip'];thumb=basis@(tip-origin)/span
   distances=[]
   for d in ['middle','ring']:
    chain=[p[f'{side}_{d}_{j}'] for j in ['PP','MP','DP','fingertip']]
    distances += [point_segment(tip,a,b)/span for a,b in zip(chain,chain[1:])]
   index=unit(p[side+'_index_fingertip']-origin);thumbaxis=unit(tip-p[side+'_thumb_DP'])
   h.update(index_axis_body=(axes@index).tolist(),thumb_tip_palm_span=thumb.tolist(),thumb_tip_nearest_folded_bone_span=min(distances),thumb_distal_radial_alignment=float(thumbaxis@radial),hand_span_m=float(span),finger_tip_distal_span={d:float((p[f'{side}_{d}_fingertip']-p[f'{side}_{d}_PP'])@distal/span) for d in ['middle','ring','pinky']})
   h['shape_terms']={'index_extended':h['digits']['index']['curvature_deg']<=25,'other_digits_folded':all(h['digits'][d]['curvature_deg']>=60 and h['finger_tip_distal_span'][d]<=.5 for d in ['middle','ring','pinky']),'thumb_opposed_across_fingers':bool(-1.1<=thumb[0]<=.1 and -.5<=thumb[1]<=.8 and .1<=thumb[2]<=1.5 and min(distances)<=.35 and thumbaxis@radial<=-.2 and h['digits']['thumb']['curvature_deg']>=30)}
   h['full_shape']=all(h['shape_terms'].values())
 return series

def orientation_phases(series,side,last):
 """Count complete orientation strokes independent of global tip translation.
 Disjoint up/forward cones and two-frame confirmation provide hysteresis.
 Scan every formed-hand frame, including any pre-ready stroke: no cherry picking.
 """
 state=None;candidate=None;count=0;events=[];angles=[];palm_angles=[]
 for i,f in enumerate(series[:last+1]):
  h=f['hands'][side]
  if not h['full_shape']:
   candidate=None;count=0;continue
  axis=h['index_axis_body'];normal=h['palm_normal_body']
  angles.append(float(np.arctan2(axis[0],axis[2])));palm_angles.append(float(np.arctan2(-normal[2],normal[0])))
  label='UP' if axis[2]>=.8 and normal[0]>=.5 else ('FORWARD' if axis[0]>=.85 and abs(axis[2])<=.5 and normal[2]<=-.5 else None)
  if label is None:candidate=None;count=0;continue
  if label==candidate:count+=1
  else:candidate=label;count=1
  if count>=2 and label!=state:
   events.append(dict(frame=i,time_s=f['t'],previous=state,state=label));state=label
 forward=sum(e['previous']=='UP' and e['state']=='FORWARD' for e in events)
 returns=sum(e['previous']=='FORWARD' and e['state']=='UP' for e in events)
 def reverse(a):
  a=np.unwrap(a);return float(np.degrees(np.max(np.maximum.accumulate(a)-a))) if len(a) else 180.
 return dict(events=events,complete_forward_transitions=forward,return_to_up_transitions=returns,index_reverse_deg=reverse(angles),palm_reverse_deg=reverse(palm_angles))

def check(series):
 if len(series)<12:raise ValueError('insufficient measured samples')
 t=np.array([f['t'] for f in series]);dt=np.diff(t)
 if not np.allclose(dt,1/30,atol=1e-6):raise ValueError('requires measured 30 fps time series')
 result=dict(version=VERSION,scoped_lexical_task_success='FAIL',benchmark_automatic_task_success='NOT_VALIDATED',source_persona_success='N/A',scope='Bilateral single forward lexical manual GO form only; not fluency, grammar, source fidelity or all GO variants',terms={},metrics={})
 both=np.array([all(f['hands'][s]['full_shape'] for s in ['left','right']) for f in series]);ready=np.array([both[i] and all(f['hands'][s]['index_axis_body'][2]>=.8 and f['hands'][s]['palm_normal_body'][0]>=.5 for s in ['left','right']) for i,f in enumerate(series)])
 coords={s:np.array([f['hands'][s]['digits']['index']['tip_body'] for f in series]) for s in ['left','right']}
 start=None
 for i in range(len(series)-5):
  if ready[i:i+6].all() and all(np.max(np.linalg.norm(coords[s][i:i+6]-coords[s][i],axis=1))<=.02 for s in coords):start=i+5;break
 result['terms']['bilateral_stable_ready']=start is not None
 result['metrics']['shape_maxima']={s:{k:bool(any(f['hands'][s]['shape_terms'][k] for f in series)) for k in ['index_extended','other_digits_folded','thumb_opposed_across_fingers']} for s in coords}
 if start is None:return result
 last=int(np.where(both[start:])[0][-1]+start);endpoints={}
 result['terms']['shape_continuity']=bool(both[start:last+1].mean()>=.95)
 # All later re-formed signs remain in the interval. No best-window search.
 for side in coords:
  phases=orientation_phases(series,side,last)
  result['metrics'][side+'_orientation_phases']=phases
  result['terms'][side+'_one_orientation_stroke']=phases['complete_forward_transitions']==1 and phases['return_to_up_transitions']==0
  result['terms'][side+'_orientation_progression']=phases['index_reverse_deg']<=20 and phases['palm_reverse_deg']<=20
  c=coords[side];vel=np.linalg.norm(np.diff(c,axis=0),axis=1)/dt;moving=np.where(vel[start:last]>.08)[0]+start
  if len(moving)<3:
   result['terms'][side+'_nonzero_stroke']=False;continue
  a=int(moving[0]);b=int(moving[-1]+1);endpoints[side]=(a,b);path=c[a:b+1];delta=path[-1]-path[0];chord=delta;length=np.linalg.norm(chord)
  residual=path-path[0]-np.outer((path-path[0])@chord/(length**2 if length>1e-12 else 1),chord);sagitta=float(np.max(np.linalg.norm(residual,axis=1)))
  backward=float(np.max(np.maximum.accumulate(path[:,0])-path[:,0]));h0=series[a]['hands'][side];h1=series[b]['hands'][side];duration=float(t[b]-t[a]);lateral=float(np.ptp(path[:,1]));shape_fraction=float(np.mean([series[i]['hands'][side]['full_shape'] for i in range(a,b+1)]))
  terms={'forward_displacement':delta[0]>=.15,'forward_down_arc':delta[2]<=-.1 and sagitta>=.025,'single_monotonic_stroke':backward<=.1,'not_sideward':lateral<=.5*max(delta[0],0),'rapid_robot_stroke':.2<=duration<=1.25,'index_start_up':h0['index_axis_body'][2]>=.8,'index_end_forward':h1['index_axis_body'][0]>=.85 and abs(h1['index_axis_body'][2])<=.5,'palm_start_forward':h0['palm_normal_body'][0]>=.5,'palm_end_down':h1['palm_normal_body'][2]<=-.5,'shape_during_stroke':shape_fraction>=.95,'final_hold':last-b>=3}
  result['terms'].update({side+'_'+k:bool(v) for k,v in terms.items()});result['metrics'][side]=dict(onset_s=float(t[a]),end_s=float(t[b]),duration_s=duration,delta_body_widths=delta.tolist(),arc_sagitta_body_widths=sagitta,maximum_backward_body_widths=backward,lateral_range_body_widths=lateral,shape_fraction=shape_fraction,index_start=h0['index_axis_body'],index_end=h1['index_axis_body'],palm_start=h0['palm_normal_body'],palm_end=h1['palm_normal_body'])
 result['terms']['bilateral_strokes']=len(endpoints)==2
 if len(endpoints)==2:
  l,r=endpoints['left'],endpoints['right'];result['terms']['bilateral_synchrony']=abs(t[l[0]]-t[r[0]])<=.15 and abs(t[l[1]]-t[r[1]])<=.2
  dx=[result['metrics'][s]['delta_body_widths'][0] for s in coords];result['terms']['bilateral_extent']=min(dx)>0 and max(dx)/min(dx)<=2
 result['terms']={k:bool(v) for k,v in result['terms'].items()}
 if all(result['terms'].values()):result['scoped_lexical_task_success']='PASS'
 return result

def evaluate(run,out):
 run=Path(run);out=Path(out);out.mkdir(exist_ok=False,parents=True);v=json.loads((run/'verification.json').read_text());trace=json.loads((run/'trace.json').read_text())
 if v.get('mode')=='astra':
  row=next(r for r in json.loads((ROOT/'motion_player/index.json').read_text())['samples'] if r['number']==v['clip'])
  if row['dataset']=='autsl' or row['action']!='go':raise ValueError('wrong language or label for GO criterion')
 if v.get('status')!='EXECUTED' or v.get('pose_updates_after_reset')!=0:raise ValueError('physical execution not acceptable')
 s=observe(trace,v);d=check(s);d.update(trace_sha256=sha(run/'trace.json'),verification_sha256=sha(run/'verification.json'),checker_sha256=sha(__file__),calibration_sha256=sha(CAL));(out/'timeseries.json').write_text(json.dumps(s,allow_nan=False));d['timeseries_sha256']=sha(out/'timeseries.json');(out/'result.json').write_text(json.dumps(d,indent=2,allow_nan=False));return d
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--out',required=True);a=p.parse_args();print(json.dumps(evaluate(a.run,a.out)))
