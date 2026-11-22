"""Lifeprint single-hand ASL COW, version 30.1 (prospective revision of candidate 30.0).

Selected primary variant: one dominant right Y hand, thumb pad at the authored
upper-right temple-role head-collider proxy, the hand twists about the thumb
pivot so the little finger goes from raised (up, palm forward) to lowered
(forward, palm down), back up, and down again (two down-twists, one return).
The older two-hand and idiomatic INTERMINABLE variants are excluded.

30.1 keeps every 30.0 shape/contact/orientation/count/timing threshold and adds,
before any COW policy evaluation: left-hand inactivity for the selected
one-hand variant, the common dense actual-collider nonpenetration term (same
name/wording as other frozen classes) and ready/run metrics for review.
Not native ASL recognition, grammar, persona or source-motion reconstruction.
"""
import json,argparse,os
from pathlib import Path
import numpy as np
from signing_go_v3 import observe as base_observe,sha
from signing_digit_geometry_v8 import measure as digits
from signing_lateral_collider_regions_v30 import mapping,world_point
from signing_shell_guard_v26 import ShellGuard
from signing_hand_body_guard_v1 import HandBodyGuard,__file__ as GUARD_MODULE
from signing_measured_v2 import unit
ROOT=Path(os.environ.get('PRB_RUNTIME_ROOT',Path(__file__).resolve().parents[1]));BASE=ROOT/'outputs/claims/full_plan_20261022'
VERSION='ASL-COW-Y-TEMPLE-DOUBLE-TWIST-30.1'
NONPENETRATION='hand_head_torso_and_interhand_nonpenetration'

def observe(trace,v):
 s=base_observe(trace,v);m=mapping(BASE/'body_surface_v8/mesh_map.json',BASE/'head_regions_v21/landmarks_candidate.json','right');body=json.loads((BASE/'body_surface_v8/mesh_map.json').read_text());hand=json.loads((BASE/'book_v7/hand_collision_map.json').read_text());mesh=next(x for x in body['meshes'] if x['path']==m['collision_mesh_path']);surface=ShellGuard(hand,mesh);guard=HandBodyGuard();names=[Path(x).name for x in v['link_paths']]
 for raw,f in zip(trace,s):
  p=dict(zip(names,map(np.array,raw['link_positions_m'])));left=unit(p['left_shoulder_pitch_link']-p['right_shoulder_pitch_link']);up=unit(np.array(f['head_center_m'])-p['pelvis']-left*((np.array(f['head_center_m'])-p['pelvis'])@left));axes=np.stack([unit(np.cross(left,up)),left,up]);h=f['hands']['right'];j=digits(raw,v)['right'];thumb=h['thumb_tip_palm_span']
  f['y_shape']=bool(all(h['digits'][d]['curvature_deg']<=25 and h['digits'][d]['reach_ratio']>=.9 for d in ['thumb','pinky']) and j['pinky']['mcp_palmar_bend_rad']<=.3 and all(h['digits'][d]['curvature_deg']>=60 and h['digits'][d]['reach_ratio']<=.75 and j[d]['mcp_palmar_bend_rad']>=.6 for d in ['index','middle','ring']) and thumb[0]>=.5 and abs(thumb[2])<=.5)
  f['pinky_axis_body']=(axes@unit(p['right_pinky_fingertip']-p['right_pinky_PP'])).tolist();f['temple_gap_span']=surface.point_gap(raw,v,'right_thumb_elastomer',world_point(raw,v,m))/h['hand_span_m']
  g=guard.measure(raw,v);f['actual_collider_guard']=g;f['body_nonpenetration']=bool(g['nonpenetration'])
 return s

def check(s):
 if len(s)<15:raise ValueError('insufficient actual frames')
 t=np.array([f['t'] for f in s]);a=np.array([f['pinky_axis_body'] for f in s]);n=np.array([f['hands']['right']['palm_normal_body'] for f in s]);gap=np.array([f['temple_gap_span'] for f in s]);shape=np.array([f['y_shape'] for f in s],bool);clear=np.array([f['body_nonpenetration'] for f in s],bool);left=np.array([f['hands']['left']['palm_body'] for f in s],float)
 if not all(np.isfinite(x).all() for x in [t,a,n,gap,left]) or left.shape!=(len(t),3) or not np.allclose(np.diff(t),1/30,atol=1e-6):raise ValueError('finite measured30fps states required')
 if not np.allclose(np.linalg.norm(a,axis=1),1,atol=1e-3) or not np.allclose(np.linalg.norm(n,axis=1),1,atol=1e-3):raise ValueError('unit anatomical axes required')
 angle=np.unwrap(np.arctan2(a[:,0],a[:,2]));speed=np.abs(np.diff(angle))/np.diff(t);quiet=speed+.01<=.15
 up=(a[:,2]>=.8)&(n[:,0]>=.7);down=(a[:,0]>=.8)&(np.abs(a[:,2])<=.5)&(n[:,2]<=-.5);contact=shape&(gap<=.15);first=np.flatnonzero(contact);ready=None
 if len(first):
  for i in range(int(first[0]),len(s)-5):
   if (contact[i:i+6]&up[i:i+6]).all() and quiet[i:i+5].all():ready=i+5;break
 r=dict(version=VERSION,authored_task_success='FAIL',general_linguistic_recognition='NOT_VALIDATED',source_persona_success='N/A',terms={'stationary_Y_at_upper_right_shell':ready is not None,NONPENETRATION:bool(clear.all())},metrics={})
 if ready is None:
  r['terms']={k:bool(x) for k,x in r['terms'].items()};return r
 first_contact_frame=int(first[0]);terms=r['terms'];terms.update(no_earlier_contact_stroke=float(np.ptp(angle[first_contact_frame:ready+1]))<=np.radians(20),Y_throughout=bool(shape[ready:].mean()>=.95),thumb_stays_at_temple=bool((gap[ready:]<=.15).all()),rotation_in_forward_up_plane=bool((np.abs(a[ready:,1])<=.35).all()),left_hand_inactive=bool(np.max(np.linalg.norm(left[ready:]-left[ready],axis=1))<=.05),final_down_hold=bool(down[-3:].all() and quiet[-3:].all() and shape[-3:].all()))
 events=[];state=None;candidate=None;count=0
 for i in range(ready,len(s)):
  label='UP' if up[i] else ('DOWN' if down[i] else None)
  if label is None:candidate=None;count=0;continue
  count=count+1 if candidate==label else 1;candidate=label
  if count>=2 and state!=label:events.append(dict(frame=i,t=float(t[i]),state=label));state=label
 terms['two_down_twists_one_return']=[e['state'] for e in events]==['UP','DOWN','UP','DOWN']
 anchor=end=ready;direction=0;runs=[]
 for i in range(ready+1,len(s)):
  if not direction:
   delta=angle[i]-angle[anchor]
   if abs(delta)>np.radians(20):direction=1 if delta>0 else -1;end=i
  elif direction*(angle[i]-angle[end])>=0:end=i
  elif direction*(angle[end]-angle[i])>np.radians(20):runs.append(dict(first=anchor,last=end,direction=direction));anchor=end;end=i;direction=-direction
 if direction:runs.append(dict(first=anchor,last=end,direction=direction))
 terms['exact_three_directed_rotations']=[x['direction'] for x in runs]==[1,-1,1];durations=[];extents=[]
 for k,x in enumerate(runs):
  lo,hi=x['first'],x['last'];active=np.flatnonzero(speed[lo:hi]>.15);duration=float(t[lo+active[-1]+1]-t[lo+active[0]]) if len(active) else 0.;durations.append(duration);extent=float(np.degrees(abs(angle[hi]-angle[lo])));extents.append(extent);terms[f'rotation{k}_extent']=extent>=55
 terms['bounded_individual_rotations']=len(durations)==3 and all(.2<=d<=2. for d in durations)
 r['terms']={k:bool(x) for k,x in terms.items()};r['metrics']=dict(ready_frame=int(ready),ready_s=float(t[ready]),first_contact_frame=first_contact_frame,events=events,runs=runs,rotation_extents_deg=extents,active_durations_s=durations,max_temple_gap_span=float(gap[ready:].max()),max_abs_pinky_lateral_after_ready=float(np.abs(a[ready:,1]).max()),left_max_displacement_widths=float(np.max(np.linalg.norm(left[ready:]-left[ready],axis=1))),pose_fraction=float(shape[ready:].mean()),numeric_timing_scope='Engineer-declared bounded robot motions, not human timing recognition ground truth')
 if all(r['terms'].values()):r['authored_task_success']='PASS*'
 return r

def evaluate(run,out):
 run,out=Path(run),Path(out);v=json.loads((run/'verification.json').read_text());t=json.loads((run/'trace.json').read_text())
 if v['status']!='EXECUTED' or v.get('pose_updates_after_reset')!=0:raise ValueError('physical execution failure')
 if v['mode']=='astra':
  row=next(r for r in json.loads((ROOT/'motion_player/index.json').read_text())['samples'] if r['number']==v['clip'])
  if row['dataset']!='wlasl' or row['action']!='cow':raise ValueError('wrong class/language')
 s=observe(t,v);r=check(s);guard=HandBodyGuard();out.mkdir(parents=True,exist_ok=False);(out/'timeseries.json').write_text(json.dumps(s,allow_nan=False))
 r.update(body_guard_sha256=sha(GUARD_MODULE),body_guard_source_hashes=guard.source_hashes,nonpenetration_max_intersection_inradius_m=max(f['actual_collider_guard']['max_intersection_inradius_m'] for f in s),checker_sha256=sha(__file__),trace_sha256=sha(run/'trace.json'),verification_sha256=sha(run/'verification.json'),timeseries_sha256=sha(out/'timeseries.json'));(out/'result.json').write_text(json.dumps(r,indent=2));return r
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=evaluate(a.run,a.out);print(r['authored_task_success'],r['terms'])
