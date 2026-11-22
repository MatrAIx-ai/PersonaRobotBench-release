"""Candidate authored CHAIR: right bent-H taps stationary left palm-down H twice.

Primary Lifeprint chair01..04 and SIT description. No calibrated human
recognition claim. Requires physical control validation before policy use.
"""
import argparse,json,os
from pathlib import Path
import numpy as np
from signing_go_v3 import observe as base_observe,sha
from signing_tid_v5 import LANDMARKS
from signing_digit_geometry_v8 import measure as mcp_measure
from signing_measured_v2 import rotation,unit
from signing_hand_contact_v7 import HandMeshes
from signing_surface_queries_v10 import SurfaceQueries
from signing_phases_v5 import phases
ROOT=Path(os.environ.get('PRB_RUNTIME_ROOT',Path(__file__).resolve().parents[1]))
MAP=ROOT/'outputs/claims/full_plan_20261022/book_v7/hand_collision_map.json'
VERSION='ASL-CHAIR-DOUBLE-TAP-CANDIDATE-13.1'

def observe(trace,v):
 series=base_observe(trace,v);mapping=json.loads(MAP.read_text());meshes=HandMeshes(mapping);query=SurfaceQueries(mapping)
 names=[Path(x).name for x in v['link_paths']];lm=json.loads(LANDMARKS.read_text());corners=np.array(next(x for x in lm['mesh_landmarks'] if x['path'].endswith('/torso_link/torso_link'))['bbox_corners_in_torso']);lo,hi=corners.min(0),corners.max(0)
 for raw,f in zip(trace,series):
  p=dict(zip(names,map(np.array,raw['link_positions_m'])));q=dict(zip(names,raw['link_quaternions_wxyz']));mcp=mcp_measure(raw,v);width=f['shoulder_width_m'];f['hand_nonpenetration']=meshes.measure(raw,v)['inter_hand_nonpenetration'];valid=[]
  for side,h in f['hands'].items():
   active_pair=(p[side+'_index_fingertip']+p[side+'_middle_fingertip'])/2;local=rotation(q['torso_link']).T@(active_pair-p['torso_link']);h['active_pair_torso_local_m']=local.tolist();region=bool(hi[0]-.1*width<=local[0]<=hi[0]+1.5*width and abs(local[1])<=1.25*width and lo[2]<=local[2]<=hi[2])
   folded=all(h['digits'][d]['curvature_deg']>=60 and h['digits'][d]['reach_ratio']<=.75 and mcp[side][d]['mcp_palmar_bend_rad']>=.6 for d in ['ring','pinky'])
   tip=p[side+'_thumb_fingertip'];distances=[]
   for digit in ['ring','pinky']:
    points=[p[side+'_'+digit+'_'+part] for part in ['PP','MP','DP','fingertip']]
    for a,b in zip(points,points[1:]):
     segment=b-a;u=np.clip((tip-a)@segment/(segment@segment),0,1);distances.append(float(np.linalg.norm(tip-a-u*segment)/h['hand_span_m']))
   thumb=h['thumb_tip_palm_span'];thumb_folded=bool(-1.1<=thumb[0]<=.1 and -.5<=thumb[1]<=.8 and .1<=thumb[2]<=1.5 and min(distances)<=.35 and h['thumb_distal_radial_alignment']<=-.2 and h['digits']['thumb']['curvature_deg']>=30)
   if side=='left':
    fingers=all(h['digits'][d]['curvature_deg']<=25 and h['digits'][d]['reach_ratio']>=.9 and abs(mcp[side][d]['mcp_palmar_bend_rad'])<=.25 for d in ['index','middle'])
    direction=h['index_axis_body'][1]<=-.85
   else:
    fingers=all(.8<=mcp[side][d]['mcp_palmar_bend_rad']<=1.8 and h['digits'][d]['curvature_deg']<=40 for d in ['index','middle'])
    direction=h['index_axis_body'][2]<=-.8
   first=unit(p[side+'_index_fingertip']-p[side+'_index_PP']);second=unit(p[side+'_middle_fingertip']-p[side+'_middle_PP']);paired=bool(first@second>=.95)
   h['chair_shape_terms']=dict(two_fingers=fingers,folded_others=folded,thumb_folded=thumb_folded,paired=paired);h['thumb_distance_to_ring_pinky_span']=min(distances)
   valid.append(region and fingers and folded and thumb_folded and paired and direction and h['palm_normal_body'][2]<=-.85)
  f['manual_pose']=bool(all(valid));contacts=[]
  for digit in ['index','middle']:
   distances=[]
   for leftdigit in ['index','middle']:
    for part in ['PP','MP','DP','elastomer']:
     distances.append(query.pair(raw,v,'right_'+digit+'_elastomer','left_'+leftdigit+'_'+part)['gap_m'])
   contacts.append(min(distances)/f['hands']['left']['hand_span_m'])
  f['two_finger_surface_gaps_span']=contacts;f['tap_contact']=bool(max(contacts)<=.15)
 return series

def check(s):
 if len(s)<15:raise ValueError('insufficient measured states')
 t=np.array([f['t'] for f in s]);left=np.array([f['hands']['left']['palm_body'] for f in s]);right=np.array([f['hands']['right']['palm_body'] for f in s]);good=np.array([f['manual_pose'] for f in s]);gap=np.array([f['two_finger_surface_gaps_span'] for f in s])
 if not all(np.isfinite(x).all() for x in [t,left,right,gap]) or not np.allclose(np.diff(t),1/30,atol=1e-6):raise ValueError('finite 30fps measurements required')
 quiet=np.ones(len(t)-1,bool)
 for x in [left,right]:quiet &= np.linalg.norm(np.diff(x,axis=0),axis=1)/np.diff(t)+.005<=.04
 ready_pose=good & np.array([f['hand_nonpenetration'] for f in s]) & (gap.min(axis=1)>=.3) & (gap.max(axis=1)<=1.5) & (right[:,2]>left[:,2])
 window=None
 for i in range(len(t)-5):
  if ready_pose[i:i+6].all() and quiet[i:i+5].all():window=i;break
 result=dict(version=VERSION,authored_task_success='FAIL',general_linguistic_recognition='NOT_VALIDATED',source_persona_success='N/A',terms={'stationary_hover_ready':window is not None},metrics={})
 if window is None:return result
 ready=window+5;mask=np.zeros(len(t),bool);mask[window:window+6]=True;phase=phases(t,right[:,[0,2,1]],mask);runs=phase['runs'];terms=result['terms']
 terms.update(down_up_down=[r['sign'] for r in runs]==[-1,1,-1],manual_pose_throughout=bool(good[ready:].mean()>=.95),stationary_left=bool(np.max(np.linalg.norm(left[ready:]-left[ready],axis=1))<=.08),no_hand_mesh_penetration=all(f['hand_nonpenetration'] for f in s),final_contact_and_hold=bool(good[-3:].all() and quiet[-3:].all() and all(f['tap_contact'] for f in s[-3:])))
 if len(runs)==3:
  extents=[];times=[];contacts=[]
  for i,r in enumerate(runs):
   a,b=r['first'],r['last'];extent=abs(float(right[b,2]-right[a,2]));extents.append(extent);times.append(float(t[b]-t[a]))
   if i in [0,2]:contacts.append(bool(s[b]['tap_contact']))
  terms.update(small_nonvacuous_strokes=all(.08<=x<=.4 for x in extents),stroke_timing=all(.15<=x<=1.5 for x in times),both_downstrokes_contact=all(contacts),bounded_lateral_motion=bool(np.max(np.ptp(right[ready:,:2],axis=0))<=.15),total_lexical_seconds=float(t[runs[-1]['last']]-t[runs[0]['first']])<=4.)
  result['metrics'].update(extents_widths=extents,stroke_seconds=times)
 result['metrics'].update(ready_s=float(t[ready]),phase=phase);result['terms']={k:bool(v) for k,v in terms.items()}
 if all(result['terms'].values()):result['authored_task_success']='PASS*'
 return result

def evaluate(run,out):
 run=Path(run);out=Path(out);v=json.loads((run/'verification.json').read_text());trace=json.loads((run/'trace.json').read_text())
 if v['status']!='EXECUTED' or v['pose_updates_after_reset']!=0:raise ValueError('physical execution failure')
 if v['mode']=='astra':
  row=next(x for x in json.loads((ROOT/'motion_player/index.json').read_text())['samples'] if x['number']==v['clip'])
  if row['dataset']!='wlasl' or row['action']!='chair':raise ValueError('wrong class/language')
 s=observe(trace,v);r=check(s);out.mkdir(parents=True,exist_ok=False);(out/'timeseries.json').write_text(json.dumps(s,allow_nan=False));r.update(checker_sha256=sha(__file__),trace_sha256=sha(run/'trace.json'),verification_sha256=sha(run/'verification.json'),timeseries_sha256=sha(out/'timeseries.json'));(out/'result.json').write_text(json.dumps(r,indent=2));return r
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--out',required=True);a=p.parse_args();print(json.dumps(evaluate(a.run,a.out)))
