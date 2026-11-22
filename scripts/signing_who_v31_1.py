"""Lifeprint ASL WHO, version 31.1 (prospective revision of candidate 31.0).

Selected primary contact variant: right L hand (thumb and index extended, middle/ring/
little folded) with the thumb tip on the chin, index bent twice at its middle/end
knuckles (claw-L: extended, bent, extended, bent), ending bent. The non-contact X
variant, the large-knuckle (bent-L) variant, the legacy circle and the 1>X form are
excluded and never aggregated.

31.1 keeps every 31.0 shape/contact/orientation/count/timing threshold and adds, before
any WHO policy evaluation: left-hand inactivity for this one-hand sign, the common dense
actual-collider nonpenetration term and ready metrics for review. Chin contact uses the
frozen actual-convex lower-front head-collider proxy (signing_collider_regions_v29).
Not native ASL recognition, grammar, mouthing, persona or source-motion reconstruction.
"""
import json,argparse,os
from pathlib import Path
import numpy as np
from signing_go_v3 import observe as base_observe,sha
from signing_digit_geometry_v8 import measure as digits
from signing_collider_regions_v29 import mapping,world_point
from signing_shell_guard_v26 import ShellGuard
from signing_hand_body_guard_v1 import HandBodyGuard,__file__ as GUARD_MODULE
from signing_measured_v2 import unit
ROOT=Path(os.environ.get('PRB_RUNTIME_ROOT',Path(__file__).resolve().parents[1]));BASE=ROOT/'outputs/claims/full_plan_20261022'
VERSION='ASL-WHO-CONTACT-CLAW-L-31.1'
NONPENETRATION='hand_head_torso_and_interhand_nonpenetration'

def observe(trace,v):
 s=base_observe(trace,v);m=mapping(BASE/'body_surface_v8/mesh_map.json',BASE/'head_regions_v21/landmarks_candidate.json');hm=json.loads((BASE/'book_v7/hand_collision_map.json').read_text());bm=json.loads((BASE/'body_surface_v8/mesh_map.json').read_text());surface=ShellGuard(hm,next(x for x in bm['meshes'] if x['path']==m['collision_mesh_path']));physical=HandBodyGuard();names=[Path(x).name for x in v['link_paths']]
 for raw,f in zip(trace,s):
  p=dict(zip(names,map(np.array,raw['link_positions_m'])));h=f['hands']['right'];mc=digits(raw,v)['right'];thumb=h['thumb_tip_palm_span'];folded=all(h['digits'][d]['curvature_deg']>=60 and h['digits'][d]['reach_ratio']<=.75 and mc[d]['mcp_palmar_bend_rad']>=.6 for d in ['middle','ring','pinky']);extended=h['digits']['thumb']['curvature_deg']<=25 and h['digits']['thumb']['reach_ratio']>=.9 and thumb[0]>=.5 and abs(thumb[2])<=.5
  lateral=unit(p['left_shoulder_pitch_link']-p['right_shoulder_pitch_link']);up=unit(np.array(f['head_center_m'])-p['pelvis']-lateral*((np.array(f['head_center_m'])-p['pelvis'])@lateral));prox=unit(p['right_index_MP']-p['right_index_PP'])
  f['index_mcp_bend_rad']=float(mc['index']['mcp_palmar_bend_rad']);f['index_proximal_up_dot']=float(prox@up)
  f['manual_base_pose']=bool(folded and extended and abs(mc['index']['mcp_palmar_bend_rad'])<=.25 and prox@up>=.8 and h['palm_normal_body'][1]>=.8);f['index_curvature_deg']=h['digits']['index']['curvature_deg'];f['thumb_gap_span']=surface.point_gap(raw,v,'right_thumb_elastomer',world_point(raw,v,m))/h['hand_span_m']
  g=physical.measure(raw,v);f['actual_collider_guard']=g;f['body_nonpenetration']=bool(g['nonpenetration'])
 return s

def check(s):
 if len(s)<15:raise ValueError('insufficient measured states')
 t=np.array([f['t'] for f in s]);a=np.array([f['index_curvature_deg'] for f in s]);g=np.array([f['thumb_gap_span'] for f in s]);p=np.array([f['hands']['right']['digits']['thumb']['tip_body'] for f in s]);good=np.array([f['manual_base_pose'] for f in s],bool);clear=np.array([f['body_nonpenetration'] for f in s],bool);left=np.array([f['hands']['left']['palm_body'] for f in s],float)
 if p.shape!=(len(s),3) or left.shape!=(len(s),3) or not all(np.isfinite(x).all() for x in [t,a,g,p,left]) or not np.allclose(np.diff(t),1/30,atol=1e-6):raise ValueError('finite30fps states required')
 angular=np.abs(np.diff(a))/np.diff(t);quiet=(angular+1<=8)&(np.linalg.norm(np.diff(p,axis=0),axis=1)/np.diff(t)+.005<=.04);contact=good&(g<=.15);ready=None;first=np.flatnonzero(contact)
 if len(first):
  for i in range(int(first[0]),len(s)-5):
   if contact[i:i+6].all() and (a[i:i+6]<=25).all() and quiet[i:i+5].all():ready=i+5;break
 r=dict(version=VERSION,authored_task_success='FAIL',general_linguistic_recognition='NOT_VALIDATED',source_persona_success='N/A',terms={'quiet_L_thumb_contact':ready is not None,NONPENETRATION:bool(clear.all())},metrics={})
 if ready is None:
  r['terms']={k:bool(x) for k,x in r['terms'].items()};return r
 terms=r['terms'];terms.update(extended_thumb_and_folded_others=bool(good[ready:].mean()>=.95),thumb_contact_maintained=bool((g[ready:]<=.15).all()),no_pre_ready_contact_bend=bool(np.ptp(a[first[0]:ready+1])<=15),stationary_thumb=bool(np.max(np.linalg.norm(p[ready:]-p[ready],axis=1))<=.08),left_hand_inactive=bool(np.max(np.linalg.norm(left[ready:]-left[ready],axis=1))<=.05),final_bent_hold=bool((a[-3:]>=60).all() and quiet[-3:].all() and good[-3:].all()))
 events=[];state=None;candidate=None;count=0
 for i in range(ready,len(s)):
  label='OPEN' if a[i]<=25 else ('BENT' if a[i]>=60 else None)
  if label is None:candidate=None;count=0;continue
  count=count+1 if label==candidate else 1;candidate=label
  if count>=2 and state!=label:events.append({'frame':i,'t':float(t[i]),'state':label});state=label
 terms['exactly_two_index_bends']=[e['state'] for e in events]==['OPEN','BENT','OPEN','BENT'];anchor=end=ready;direction=0;runs=[]
 for i in range(ready+1,len(s)):
  if not direction:
   if abs(a[i]-a[anchor])>15:direction=1 if a[i]>a[anchor] else -1;end=i
  elif direction*(a[i]-a[end])>=0:end=i
  elif direction*(a[end]-a[i])>15:runs.append(dict(first=anchor,last=end,sign=direction));anchor=end;end=i;direction=-direction
 if direction:runs.append(dict(first=anchor,last=end,sign=direction))
 terms['no_hidden_extra_bending']=[x['sign'] for x in runs]==[1,-1,1];dur=[]
 for x in runs:
  lo,hi=x['first'],x['last'];ids=np.flatnonzero(angular[lo:hi]>8);dur.append(float(t[lo+ids[-1]+1]-t[lo+ids[0]]) if len(ids) else 0.)
 terms['bounded_strokes']=len(dur)==3 and all(.15<=d<=1.5 for d in dur)
 r['metrics']=dict(ready_frame=int(ready),ready_s=float(t[ready]),first_contact_frame=int(first[0]),events=events,runs=runs,stroke_durations_s=dur,stroke_extents_deg=[float(abs(a[x['last']]-a[x['first']])) for x in runs],max_thumb_gap_span=float(g[ready:].max()),max_thumb_displacement_widths=float(np.max(np.linalg.norm(p[ready:]-p[ready],axis=1))),left_max_displacement_widths=float(np.max(np.linalg.norm(left[ready:]-left[ready],axis=1))),pose_fraction=float(good[ready:].mean()),engineering_scope='15degree hysteresis and .15..1.5s are declared robot engineering margins, not human recognition timing data')
 r['terms']={k:bool(x) for k,x in terms.items()}
 if all(r['terms'].values()):r['authored_task_success']='PASS*'
 return r

def evaluate(run,out):
 run,out=Path(run),Path(out);v=json.loads((run/'verification.json').read_text());t=json.loads((run/'trace.json').read_text())
 if v['status']!='EXECUTED' or v.get('pose_updates_after_reset')!=0:raise ValueError('physical failure')
 if v['mode']=='astra':
  row=next(x for x in json.loads((ROOT/'motion_player/index.json').read_text())['samples'] if x['number']==v['clip'])
  if row['dataset']!='wlasl' or row['action']!='who':raise ValueError('wrong class/language')
 s=observe(t,v);r=check(s);guard=HandBodyGuard();out.mkdir(parents=True,exist_ok=False);(out/'timeseries.json').write_text(json.dumps(s,allow_nan=False))
 r.update(body_guard_sha256=sha(GUARD_MODULE),body_guard_source_hashes=guard.source_hashes,nonpenetration_max_intersection_inradius_m=max(f['actual_collider_guard']['max_intersection_inradius_m'] for f in s),checker_sha256=sha(__file__),trace_sha256=sha(run/'trace.json'),verification_sha256=sha(run/'verification.json'),timeseries_sha256=sha(out/'timeseries.json'));(out/'result.json').write_text(json.dumps(r,indent=2));return r
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=evaluate(a.run,a.out);print(r['authored_task_success'],r['terms'])
