"""Candidate source-grounded TID AFIYET OLSUN robot manual form.

Right open hand circles over abdomen, then palm turns upward and moves forward.
Not a native language recognizer, source-motion or persona certification.
"""
import argparse,json,os
from pathlib import Path
import numpy as np
from signing_heavy_v7 import observe as base_observe
from signing_tid_v5 import LANDMARKS
from signing_measured_v2 import sha
from signing_phases_v5 import phases
ROOT=Path(os.environ.get('PRB_RUNTIME_ROOT',Path(__file__).resolve().parents[1]))
VERSION='TID-AFIYET-CIRCLE-THEN-PALMUP-FORWARD-AND-NONPENETRATION-14.3'

def observe(trace,verification):
 series=base_observe(trace,verification)
 mesh=next(x for x in json.loads(LANDMARKS.read_text())['mesh_landmarks'] if x['path'].endswith('/torso_link/torso_link'))
 anterior=float(np.asarray(mesh['bbox_corners_in_torso']).max(0)[0])
 for f in series:
  h=f['hands']['right'];gap=(h['palm_torso_m'][0]-anterior)/f['shoulder_width_m']
  h['meal_surface_gap_widths']=gap
  h['meal_open_crossbody']=bool(h['heavy_open_five'] and h['index_axis_body'][1]>=.7 and h['fingers_parallel_in_palm_plane'])
  h['meal_circle_pose']=bool(h['meal_open_crossbody'] and h['palm_normal_body'][0]<=-.85 and h['abdomen_proxy'] and -.02<=gap<=.2)
  h['meal_up_pose']=bool(h['meal_open_crossbody'] and h['palm_normal_body'][2]>=.85 and h['heavy_front_band'])
 return series

def circle_geometry(points):
 """Fit entire observed prefix; no best-window or known-trajectory matching."""
 p=np.asarray(points,float)
 if p.ndim!=2 or p.shape[1]!=2 or len(p)<12 or not np.isfinite(p).all():raise ValueError('finite planar circle samples required')
 A=np.c_[2*p,np.ones(len(p))];coef,_,rank,_=np.linalg.lstsq(A,np.sum(p*p,axis=1),rcond=None)
 if rank<3:return dict(valid=False,reason='degenerate planar path')
 center=coef[:2];rad2=coef[2]+center@center
 if rad2<=0:return dict(valid=False,reason='nonpositive fitted radius')
 radius=float(np.sqrt(rad2));vectors=p-center;radii=np.linalg.norm(vectors,axis=1)
 angles=np.unwrap(np.arctan2(vectors[:,1],vectors[:,0]));winding=float(angles[-1]-angles[0]);direction=1 if winding>=0 else -1
 progress=angles*direction;backtrack=float(np.max(np.maximum.accumulate(progress)-progress))
 residual=float(np.max(abs(radii-radius))/radius);closure=float(np.linalg.norm(p[-1]-p[0])/radius);length=float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum()/radius)
 terms=dict(nonzero_radius=.12<=radius<=.4,near_circular=residual<=.2,one_complete_winding=1.75*np.pi<=abs(winding)<=2.25*np.pi,closed_path=closure<=.2,limited_backtrack=backtrack<=.15,bounded_circumference=5.4<=length<=7.2)
 return dict(valid=all(terms.values()),terms=terms,center=center.tolist(),radius_widths=radius,max_radial_error_fraction=residual,closure_fraction=closure,winding_rad=winding,backtrack_rad=backtrack,length_radius_ratio=length)

def check(series):
 if len(series)<15:raise ValueError('insufficient measured frames')
 t=np.asarray([f['t'] for f in series],float)
 if not np.isfinite(t).all() or not np.allclose(np.diff(t),1/30,atol=1e-6):raise ValueError('finite30fps series required')
 palms={s:np.asarray([f['hands'][s]['palm_body'] for f in series],float) for s in ['left','right']}
 if any(p.shape!=(len(t),3) or not np.isfinite(p).all() for p in palms.values()):raise ValueError('finite palm positions required')
 right=palms['right'];left=palms['left'];dt=np.diff(t);velocity=np.linalg.norm(np.diff(right,axis=0),axis=1)/dt
 circle=np.asarray([f['hands']['right']['meal_circle_pose'] for f in series]);up=np.asarray([f['hands']['right']['meal_up_pose'] for f in series]);opened=np.asarray([f['hands']['right']['meal_open_crossbody'] for f in series])
 quiet=velocity+.005<=.04
 first=next((i for i in range(len(t)-5) if circle[i:i+6].all() and quiet[i:i+5].all()),None)
 result=dict(version=VERSION,authored_task_success='FAIL',general_linguistic_recognition='NOT_VALIDATED',source_persona_success='N/A',terms={'stationary_open_abdomen_ready':first is not None},metrics={})
 if first is None:return result
 ready=first+5;terms=result['terms'];mask=np.zeros(len(t),bool);mask[first:first+6]=True
 # A sustained turn away from the abdomen ends the entire circle segment.
 inward=np.asarray([f['hands']['right']['palm_normal_body'][0]<=-.85 for f in series])
 turn=next((i for i in range(ready+1,len(t)-2) if not inward[i:i+3].any()),None)
 terms['turn_after_circle']=turn is not None
 terms['right_open_crossbody_throughout']=bool(opened[ready:].mean()>=.95)
 terms['left_inactive']=bool(np.max(np.linalg.norm(left[ready:]-left[ready],axis=1))<=.05)
 terms['final_palm_up_and_quiet']=bool(up[-3:].all() and quiet[-3:].all())
 if turn is None:return result
 stops=[i+5 for i in range(ready,turn-4) if circle[i:i+6].all() and quiet[i:i+5].all()]
 end=stops[-1] if stops else ready
 path=right[ready:end+1];geometry=circle_geometry(path[:,1:]) if len(path)>=12 else dict(valid=False,reason='short circle')
 terms['one_closed_abdomen_circle']=geometry['valid']
 terms['circle_source_pose_and_region']=bool(circle[ready:end+1].mean()>=.95)
 terms['circle_front_back_drift']=bool(np.ptp(path[:,0])<=.1)
 terms['circle_duration']=bool(1.<=t[end]-t[ready]<=6.)
 adjustment=right[end:turn+1,1:]
 terms['no_extra_inward_gesture_after_circle']=bool(np.linalg.norm(np.diff(adjustment,axis=0),axis=1).sum()<=.15 and np.max(np.linalg.norm(adjustment-adjustment[0],axis=1))<=.1)
 up_first=next((i for i in range(turn,len(t)-5) if up[i:i+6].all() and quiet[i:i+5].all()),None)
 terms['stationary_palm_up_ready_before_forward']=up_first is not None
 result['metrics']=dict(ready_s=float(t[ready]),turn_s=float(t[turn]),circle_end_s=float(t[end]),circle=geometry)
 if up_first is None:return result
 mask[:]=False;mask[up_first:up_first+6]=True
 runs=[]
 for run in phases(t,right[:,[1,0,2]],mask)['runs']:
  if runs and run['sign']==runs[-1]['sign']:runs[-1]['last']=run['last']
  else:runs.append(dict(run))
 terms['one_forward_stroke']=bool(len(runs)==1 and runs[0]['sign']==1)
 forward={}
 if len(runs)==1:
  a,b=runs[0]['first'],runs[0]['last'];delta=float(right[b,0]-right[a,0]);duration=float(t[b]-t[a]);other=np.ptp(right[a:b+1,1:],axis=0)
  terms['forward_after_circle_and_turn']=bool(a>turn and up[a:b+1].mean()>=.95)
  transition=right[end:a+1]
  travel=float(np.linalg.norm(np.diff(transition,axis=0),axis=1).sum()) if a>=end else None
  excursion=float(np.max(np.linalg.norm(transition-transition[0],axis=1))) if a>=end else None
  terms['bounded_turn_without_extra_gesture']=bool(a>=end and t[a]-t[end]<=3. and travel<=.5 and excursion<=.25)
  terms['forward_extent']=delta>=.4
  terms['forward_dominant']=bool(np.max(other)<=.5*delta)
  terms['forward_duration']=.3<=duration<=3.
  terms['forward_no_reverse']=bool(np.max(np.maximum.accumulate(right[a:b+1,0])-right[a:b+1,0])<=.05)
  terms['final_hold_after_forward']=len(t)-1-b>=3
  terms['palm_up_after_forward_start']=bool(up[a:].mean()>=.95)
  forward=dict(onset_s=float(t[a]),end_s=float(t[b]),extent_widths=delta,duration_s=duration,lateral_vertical_ranges_widths=other.tolist(),turn_travel_widths=travel,turn_excursion_widths=excursion)
 result['terms']={k:bool(v) for k,v in terms.items()};result['metrics']=dict(ready_s=float(t[ready]),turn_s=float(t[turn]),circle=geometry,forward=forward,pose_fraction=float(opened[ready:].mean()))
 if all(result['terms'].values()):result['authored_task_success']='PASS*'
 return result

def evaluate(run,out):
 run,out=Path(run),Path(out);v=json.loads((run/'verification.json').read_text())
 if v.get('mode')=='astra':
  row=next(x for x in json.loads((ROOT/'motion_player/index.json').read_text())['samples'] if x['number']==v['clip'])
  if row['dataset']!='autsl' or row['action']!='enjoy_your_meal':raise ValueError('wrong source/class')
 if v['status']!='EXECUTED' or v['pose_updates_after_reset']!=0:raise ValueError('invalid physical episode')
 trace=json.loads((run/'trace.json').read_text());series=observe(trace,v);r=check(series)
 from signing_hand_body_guard_v1 import HandBodyGuard,__file__ as guard_module
 guard=HandBodyGuard();physical=guard.observe(trace,v);r['terms']['hand_head_torso_and_interhand_nonpenetration']=all(f['nonpenetration'] for f in physical)
 if not all(r['terms'].values()):r['authored_task_success']='FAIL'
 r.update(body_guard_sha256=sha(guard_module),body_guard_source_hashes=guard.source_hashes,nonpenetration_max_intersection_inradius_m=max(f['max_intersection_inradius_m'] for f in physical))
 out.mkdir(parents=True,exist_ok=False);(out/'timeseries.json').write_text(json.dumps(series,allow_nan=False))
 r.update(checker_sha256=sha(__file__),phase_module_sha256=sha(Path(__file__).with_name('signing_phases_v5.py')),trace_sha256=sha(run/'trace.json'),verification_sha256=sha(run/'verification.json'),timeseries_sha256=sha(out/'timeseries.json'),landmarks_sha256=sha(LANDMARKS));(out/'result.json').write_text(json.dumps(r,indent=2));return r
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--out',required=True);a=p.parse_args();print(json.dumps(evaluate(a.run,a.out)))
