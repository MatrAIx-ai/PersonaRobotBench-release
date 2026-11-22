"""Candidate MEB AKILLI robot manual form, not native TID recognition.

Curved right index by front-right head mesh, other digits folded; one down/up
tip cycle. Mesh bounds are a declared proxy without human temple annotation.
"""
import argparse,json,os
from pathlib import Path
import numpy as np
from signing_go_v3 import observe as base_observe
from signing_tid_v5 import LANDMARKS
from signing_measured_v2 import unit,rotation,sha
from signing_digit_geometry_v8 import measure as digit_geometry
from signing_phases_v5 import phases
ROOT=Path(os.environ.get('PRB_RUNTIME_ROOT',Path(__file__).resolve().parents[1]))
VERSION='TID-AKILLI-CURVED-INDEX-RIGHT-FRONT-HEAD-AND-NONPENETRATION-17.1'

def observe(trace,v):
 series=base_observe(trace,v);names=[Path(p).name for p in v['link_paths']]
 head=next(m for m in json.loads(LANDMARKS.read_text())['mesh_landmarks'] if m['path'].endswith('/head_link'));corners=np.asarray(head['bbox_corners_in_torso']);lo,hi=corners.min(0),corners.max(0);center=(lo+hi)/2
 for raw,f in zip(trace,series):
  p=dict(zip(names,map(np.asarray,raw['link_positions_m'])));q=dict(zip(names,raw['link_quaternions_wxyz']));R=rotation(q['torso_link']);hc=p['torso_link']+R@center;width=f['shoulder_width_m'];lateral=unit(p['left_shoulder_pitch_link']-p['right_shoulder_pitch_link']);up=hc-p['pelvis'];up=unit(up-lateral*(up@lateral));forward=unit(np.cross(lateral,up));basis=np.stack([forward,lateral,up]);h=f['hands']['right'];mcp=digit_geometry(raw,v)['right']
  tip=p['right_index_fingertip'];local=R.T@(tip-p['torso_link']);h['wise_index_tip_body']=(basis@(tip-p['pelvis'])/width).tolist();h['wise_index_tip_torso_m']=local.tolist();h['wise_head_center_body']=(basis@(hc-p['pelvis'])/width).tolist()
  gap=np.maximum(np.maximum(lo-local,local-hi),0.);distance=float(np.linalg.norm(gap)/width)
  h['wise_head_region']=bool(center[0]-.05*width<=local[0]<=hi[0]+.15*width and lo[1]-.35*width<=local[1]<=lo[1]-.02*width and abs(local[2]-center[2])<=.3*width and distance<=.35)
  index=h['digits']['index'];h['wise_curved_index']=bool(30<=index['curvature_deg']<=100 and .6<=index['reach_ratio']<=.98 and abs(mcp['index']['mcp_palmar_bend_rad'])<=.4)
  h['wise_other_digits_folded']=bool(all(h['digits'][d]['curvature_deg']>=60 and h['digits'][d]['reach_ratio']<=.75 and h['finger_tip_distal_span'][d]<=.5 and mcp[d]['mcp_palmar_bend_rad']>=.6 for d in ['middle','ring','pinky']))
  h['wise_thumb_folded']=bool(h['shape_terms']['thumb_opposed_across_fingers'])
  h['wise_proximal_up_dot']=float(unit(p['right_index_MP']-p['right_index_PP'])@up)
  h['wise_tip_toward_head_dot']=float(unit(tip-p['right_index_DP'])@unit(hc-tip))
  h['wise_manual_pose']=bool(h['wise_head_region'] and h['wise_curved_index'] and h['wise_other_digits_folded'] and h['wise_thumb_folded'] and h['wise_proximal_up_dot']>=.7 and h['wise_tip_toward_head_dot']>=.3)
  h['wise_head_bbox_gap_widths']=distance
 return series

def check(series):
 if len(series)<15:raise ValueError('insufficient measured states')
 t=np.asarray([f['t'] for f in series],float);tip=np.asarray([f['hands']['right']['wise_index_tip_body'] for f in series],float);left=np.asarray([f['hands']['left']['palm_body'] for f in series],float)
 if not all(np.isfinite(x).all() for x in [t,tip,left]) or tip.shape!=(len(t),3) or left.shape!=(len(t),3) or not np.allclose(np.diff(t),1/30,atol=1e-6):raise ValueError('finite30fps measured geometry required')
 good=np.asarray([f['hands']['right']['wise_manual_pose'] for f in series]);quiet=np.linalg.norm(np.diff(tip,axis=0),axis=1)/np.diff(t)+.005<=.04
 first=next((i for i in range(len(t)-5) if good[i:i+6].all() and quiet[i:i+5].all()),None)
 result=dict(version=VERSION,authored_task_success='FAIL',general_linguistic_recognition='NOT_VALIDATED',source_persona_success='N/A',terms={'stationary_right_head_ready':first is not None},metrics={})
 if first is None:return result
 ready=first+5;mask=np.zeros(len(t),bool);mask[first:first+6]=True;runs=[]
 for run in phases(t,tip[:,[0,2,1]],mask)['runs']:
  if runs and run['sign']==runs[-1]['sign']:runs[-1]['last']=run['last']
  else:runs.append(dict(run))
 terms=result['terms'];terms.update(curved_index_closed_others_at_front_right_head=bool(good[ready:].mean()>=.95),left_inactive=bool(np.max(np.linalg.norm(left[ready:]-left[ready],axis=1))<=.05),exactly_one_down_up=[r['sign'] for r in runs]==[-1,1],tip_returns_to_ready=bool(np.linalg.norm(tip[-1]-tip[ready])<=.08),final_good_and_quiet=bool(good[-3:].all() and quiet[-3:].all()))
 strokes=[]
 for k,run in enumerate(runs):
  a,b=run['first'],run['last'];p=tip[a:b+1];z=p[:,2]*run['sign'];extent=float(z[-1]-z[0]);duration=float(t[b]-t[a]);horizontal=np.ptp(p[:,:2],axis=0);backtrack=float(np.max(np.maximum.accumulate(z)-z));terms[f'stroke{k}_extent']=.15<=extent<=.45;terms[f'stroke{k}_duration']=.2<=duration<=2.;terms[f'stroke{k}_vertical']=bool(np.max(horizontal)<=.5*extent);terms[f'stroke{k}_no_extra_reverse']=backtrack<=.03;strokes.append(dict(direction=run['sign'],onset_s=float(t[a]),end_s=float(t[b]),extent_widths=extent,duration_s=duration,horizontal_ranges_widths=horizontal.tolist(),backtrack_widths=backtrack))
 terms['final_hold_after_movement']=bool(runs and len(t)-1-runs[-1]['last']>=3)
 result['terms']={k:bool(v) for k,v in terms.items()};result['metrics']=dict(ready_s=float(t[ready]),pose_fraction=float(good[ready:].mean()),strokes=strokes)
 if all(result['terms'].values()):result['authored_task_success']='PASS*'
 return result

def evaluate(run,out):
 run,out=Path(run),Path(out);v=json.loads((run/'verification.json').read_text())
 if v.get('mode')=='astra':
  row=next(x for x in json.loads((ROOT/'motion_player/index.json').read_text())['samples'] if x['number']==v['clip'])
  if row['dataset']!='autsl' or row['action']!='wise':raise ValueError('wrong language/class')
 if v['status']!='EXECUTED' or v['pose_updates_after_reset']!=0:raise ValueError('invalid physical episode')
 trace=json.loads((run/'trace.json').read_text());series=observe(trace,v);r=check(series)
 from signing_hand_body_guard_v1 import HandBodyGuard,__file__ as guard_module
 guard=HandBodyGuard();physical=guard.observe(trace,v);r['terms']['hand_head_torso_and_interhand_nonpenetration']=all(f['nonpenetration'] for f in physical)
 if not all(r['terms'].values()):r['authored_task_success']='FAIL'
 r.update(body_guard_sha256=sha(guard_module),body_guard_source_hashes=guard.source_hashes,nonpenetration_max_intersection_inradius_m=max(f['max_intersection_inradius_m'] for f in physical))
 out.mkdir(parents=True,exist_ok=False);(out/'timeseries.json').write_text(json.dumps(series,allow_nan=False));r.update(checker_sha256=sha(__file__),phase_module_sha256=sha(Path(__file__).with_name('signing_phases_v5.py')),trace_sha256=sha(run/'trace.json'),verification_sha256=sha(run/'verification.json'),timeseries_sha256=sha(out/'timeseries.json'),landmarks_sha256=sha(LANDMARKS));(out/'result.json').write_text(json.dumps(r,indent=2));return r
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--out',required=True);a=p.parse_args();print(json.dumps(evaluate(a.run,a.out)))
