"""Candidate sourced double-opening BOOK manual contract; physical gate still required.
Only measured geometry and time; no phase text, actions or source trajectories.
"""
import argparse,json,os
from pathlib import Path
import numpy as np
from signing_go_v3 import observe as hand_observe,sha,CAL
from signing_measured_v2 import unit,rotation
from signing_tid_v5 import flat_directions
ROOT=Path(os.environ.get('PRB_RUNTIME_ROOT',Path(__file__).resolve().parents[1]))
LANDMARKS=ROOT/'outputs/claims/signing_semantics_v2_20261019/asset_calibration/landmarks.json'
VERSION='ASL-BOOK-DOUBLE-OPEN-8.0'

def observe(trace,v):
 s=hand_observe(trace,v);names=[Path(x).name for x in v['link_paths']];lm=json.loads(LANDMARKS.read_text());mesh=next(x for x in lm['mesh_landmarks'] if x['path'].endswith('/torso_link/torso_link'));corners=np.array(mesh['bbox_corners_in_torso']);lo=corners.min(axis=0);hi=corners.max(axis=0)
 for raw,f in zip(trace,s):
  p=dict(zip(names,map(np.array,raw['link_positions_m'])));q=dict(zip(names,raw['link_quaternions_wxyz']));width=f['shoulder_width_m'];spans=[]
  for side,h in f['hands'].items():
   spans.append(h['hand_span_m']);local=rotation(q['torso_link']).T@(p[side+'_hand_C_MC']-p['torso_link']);thumb=h['thumb_tip_palm_span']
   h['book_flat_fingers']=all(h['digits'][d]['curvature_deg']<=25 and h['digits'][d]['reach_ratio']>=.9 for d in ['index','middle','ring','pinky']) and flat_directions(p,side)['fingers_parallel_in_palm_plane']
   thumb_axis=unit(p[side+'_thumb_fingertip']-p[side+'_thumb_DP']);thumb_proximal=unit(p[side+'_thumb_DP']-p[side+'_thumb_PP']);index_axis=unit(p[side+'_index_fingertip']-p[side+'_index_PP'])
   h['thumb_distal_bend_deg']=float(np.degrees(np.arccos(np.clip(thumb_axis@thumb_proximal,-1,1))))
   h['thumb_index_alignment']=float(thumb_axis@index_axis)
   # MCP opposition changes overall chain curvature while placing an extended
   # thumb alongside the index. Measure distal extension and actual placement.
   h['book_thumb_adjacent']=bool(h['thumb_distal_bend_deg']<=25 and h['digits']['thumb']['reach_ratio']>=.85 and 0<=thumb[0]<=1.0 and thumb[1]>=0 and abs(thumb[2])<=.4 and h['thumb_index_alignment']>=.7)
   h['neutral_front_torso']=bool(lo[2]<=local[2]<=hi[2] and hi[0]-.1*width<=local[0]<=hi[0]+1.5*width and abs(local[1])<=1.5*width)
  span=float(np.mean(spans));f['ulnar_base_separation_spans']=float(np.linalg.norm(p['left_pinky_PP']-p['right_pinky_PP'])/span)
  f['ulnar_tip_separation_spans']=float(np.linalg.norm(p['left_pinky_fingertip']-p['right_pinky_fingertip'])/span)
 from signing_hand_contact_v7 import HandMeshes
 mapping=ROOT/'outputs/claims/full_plan_20261022/book_v7/hand_collision_map.json'
 geometry=HandMeshes(json.loads(mapping.read_text()))
 for raw,f in zip(trace,s):
  f['contact_geometry']=geometry.measure(raw,v)
  span=float(np.mean([h['hand_span_m'] for h in f['hands'].values()]))
  f['ulnar_origin_base_separation_spans']=f['ulnar_base_separation_spans'];f['ulnar_origin_tip_separation_spans']=f['ulnar_tip_separation_spans']
  # Released rigid origins are not skin surfaces. Keep numeric proximity bounds,
  # but measure actual collision-surface distances and independently reject overlap.
  f['ulnar_base_separation_spans']=f['contact_geometry']['surface_gaps_m']['pinky_PP']/span
  f['ulnar_tip_separation_spans']=f['contact_geometry']['surface_gaps_m']['pinky_elastomer']/span
  f['contact_geometry']['palm_surface_gap_spans']=f['contact_geometry']['surface_gaps_m']['hand_C_MC']/span
 return s

def check(s):
 if len(s)<15:raise ValueError('insufficient measured sequence')
 t=np.array([f['t'] for f in s]);dt=np.diff(t)
 if not np.allclose(dt,1/30,atol=1e-6):raise ValueError('30fps required')
 side_data={side:np.array([f['hands'][side]['palm_body']+f['hands'][side]['palm_normal_body']+f['hands'][side]['index_axis_body'] for f in s]) for side in ['left','right']}
 if not all(np.isfinite(x).all() for x in side_data.values()):raise ValueError('nonfinite geometry')
 shapes=np.array([all(f['hands'][side]['book_flat_fingers'] and f['hands'][side]['book_thumb_adjacent'] and f['hands'][side]['neutral_front_torso'] for side in side_data) for f in s]);labels=[]
 for f in s:
  l,r=f['hands']['left'],f['hands']['right'];closed=l['palm_normal_body'][1]<=-.85 and r['palm_normal_body'][1]>=.85;opened=l['palm_normal_body'][2]>=.85 and r['palm_normal_body'][2]>=.85
  labels.append('CLOSED' if closed else ('OPEN' if opened else None))
 quiet=np.ones(len(s)-1,dtype=bool)
 for x in side_data.values():
  quiet&=np.linalg.norm(np.diff(x[:,:3],axis=0),axis=1)/dt+.005<=.04
  quiet&=np.linalg.norm(np.diff(x[:,3:6],axis=0),axis=1)/dt+.01<=.15
 def physical_closed(f):
  # Source CLOSED means palms together, not merely inward-facing hands far apart.
  # Reuse unchanged mandatory geometric bounds; no relaxed scoring threshold.
  l,r=f['hands']['left'],f['hands']['right'];delta=np.array(r['palm_body'])-l['palm_body']
  if np.linalg.norm(delta)<1e-7 or 'contact_geometry' not in f:return False
  delta=unit(delta);g=f['contact_geometry']
  return bool(np.dot(l['palm_normal_body'],delta)>=.5 and np.dot(r['palm_normal_body'],-delta)>=.5
   and min(g['palm_facing_other_dot'].values())>=.5 and g['inter_hand_nonpenetration']
   and g['palm_surface_gap_spans']<=.15 and f['ulnar_base_separation_spans']<=.6 and f['ulnar_tip_separation_spans']<=.8
   and l['index_axis_body'][0]>=.7 and r['index_axis_body'][0]>=.7)
 ready=None
 for i in range(len(s)-5):
  if shapes[i:i+6].all() and all(x=='CLOSED' for x in labels[i:i+6]) and quiet[i:i+5].all() and all(physical_closed(f) for f in s[i:i+6]):ready=i+5;break
 result=dict(version=VERSION,authored_task_success='FAIL',general_linguistic_recognition='NOT_VALIDATED',source_persona_success='N/A',terms={'stationary_closed_ready':ready is not None},metrics={})
 if ready is None:return result
 events=[];current=None;candidate=None;count=0
 # Count every formed-hand orientation, including pre-ready completed cycles.
 for i,label in enumerate(labels):
  if not shapes[i] or label is None:candidate=None;count=0;continue
  count=count+1 if label==candidate else 1;candidate=label
  if count>=2 and label!=current:events.append(dict(state=label,frame=i,time_s=float(t[i])));current=label
 post=s[ready:];terms=result['terms'];terms.update(exact_double_open=[x['state'] for x in events]==['CLOSED','OPEN','CLOSED','OPEN'],shape_location_continuity=bool(shapes[ready:].mean()>=.95),ulnar_hinge_base=all(f['ulnar_base_separation_spans']<=.6 for f in post),ulnar_hinge_tip=all(f['ulnar_tip_separation_spans']<=.8 for f in post),fingers_forward=all(all(f['hands'][side]['index_axis_body'][0]>=.7 for side in side_data) for f in post),final_open_hold=all(x=='OPEN' for x in labels[-3:]) and bool(shapes[-3:].all()) and bool(quiet[-3:].all()))
 angles={side:np.unwrap(np.arctan2(x[:,5],x[:,4]*(-1 if side=='left' else 1))) for side,x in side_data.items()}
 terms['bilateral_orientation_coordination']=bool(np.max(np.abs(angles['left'][ready:]-angles['right'][ready:]))<=np.radians(20))
 terms['opening_plane_and_direction']=all(all(abs(f['hands'][side]['palm_normal_body'][0])<=.35 and f['hands'][side]['palm_normal_body'][2]>=-.1 and f['hands'][side]['palm_normal_body'][1]*(-1 if side=='left' else 1)>=-.1 for side in side_data) for f in post)
 durations=[];angular_runs={}
 for side,x in angles.items():
  anchor=ready;end=ready;direction=0;runs=[]
  for i in range(ready+1,len(x)):
   if direction==0:
    delta=x[i]-x[anchor]
    if abs(delta)>np.radians(20):direction=1 if delta>0 else -1;end=i
   elif direction*(x[i]-x[end])>=0:end=i
   elif direction*(x[end]-x[i])>np.radians(20):
    runs.append(dict(first=anchor,last=end,direction=direction));anchor=end;end=i;direction=-direction
  if direction:runs.append(dict(first=anchor,last=end,direction=direction))
  angular_runs[side]=runs;terms[side+'_three_directed_rotations']=[r['direction'] for r in runs]==[1,-1,1]
  for k,run in enumerate(runs):
   first,last=run['first'],run['last'];active=np.flatnonzero(np.abs(np.diff(x[first:last+1]))/dt[first:last]>.15)
   duration=float(t[first+active[-1]+1]-t[first+active[0]]) if len(active) else 0.;durations.append(duration)
   terms[f'{side}_rotation{k}_extent']=abs(x[last]-x[first])>=np.radians(55)
 terms['bounded_transitions']=bool(len(durations)==6 and all(.2<=x<=2.0 for x in durations))
 result['metrics'].update(events=events,angular_runs=angular_runs,measured_active_transition_times_s=durations,ready_s=float(t[ready]),shape_fraction=float(shapes[ready:].mean()),max_ulnar_base_spans=max(f['ulnar_base_separation_spans'] for f in post),max_ulnar_tip_spans=max(f['ulnar_tip_separation_spans'] for f in post))
 closed_frames=[i for i in range(ready,len(s)) if labels[i]=='CLOSED']
 def facing_origins(f):
  l,r=f['hands']['left'],f['hands']['right'];delta=np.array(r['palm_body'])-l['palm_body']
  if np.linalg.norm(delta)<1e-7:return False
  delta=unit(delta)
  return np.dot(l['palm_normal_body'],delta)>=.5 and np.dot(r['palm_normal_body'],-delta)>=.5
 terms['closed_signed_palm_facing']=bool(closed_frames) and all(facing_origins(s[i]) for i in closed_frames)
 terms['measured_contact_geometry_present']=all('contact_geometry' in f for f in s)
 terms['no_inter_hand_mesh_penetration']=terms['measured_contact_geometry_present'] and all(f['contact_geometry']['inter_hand_nonpenetration'] for f in s)
 closed_contact_frames=[i for i in closed_frames if i>=2 and quiet[i-2:i].all()]
 terms['closed_palm_surface_proximity']=bool(closed_contact_frames) and all('contact_geometry' in s[i] and s[i]['contact_geometry']['palm_surface_gap_spans']<=.15 for i in closed_contact_frames)
 terms['closed_collision_core_facing']=bool(closed_frames) and all('contact_geometry' in s[i] and min(s[i]['contact_geometry']['palm_facing_other_dot'].values())>=.5 for i in closed_frames)
 result['terms']={k:bool(v) for k,v in terms.items()}
 if all(terms.values()):result['authored_task_success']='PASS*'
 return result

def evaluate(run,out):
 run=Path(run);out=Path(out);v=json.loads((run/'verification.json').read_text());trace=json.loads((run/'trace.json').read_text())
 if v.get('mode')=='astra':
  row=next(x for x in json.loads((ROOT/'motion_player/index.json').read_text())['samples'] if x['number']==v['clip'])
  if row['dataset']!='wlasl' or row['action']!='book':raise ValueError('wrong language or label')
 if v['status']!='EXECUTED' or v['pose_updates_after_reset']!=0:raise ValueError('physical failure')
 series=observe(trace,v);result=check(series);out.mkdir(parents=True,exist_ok=False);(out/'timeseries.json').write_text(json.dumps(series,allow_nan=False));result.update(checker_sha256=sha(__file__),trace_sha256=sha(run/'trace.json'),verification_sha256=sha(run/'verification.json'),timeseries_sha256=sha(out/'timeseries.json'),landmarks_sha256=sha(LANDMARKS));(out/'result.json').write_text(json.dumps(result,indent=2));return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=evaluate(a.run,a.out);print(json.dumps({k:v for k,v in r.items() if k!='metrics'}))
