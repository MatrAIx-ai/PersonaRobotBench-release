"""Candidate selected Lifeprint BEFORE-(prior to), not PAST.

Independent text: left stationary, right moves bodyward, both hands slightly
bent at knuckles. Numbered priorto1..4 images define inward palms, opposed
horizontal finger directions and extended thumbs. Physical gate is required.
"""
import argparse,json,os
from pathlib import Path
import numpy as np
from signing_go_v3 import observe as geometry,sha
from signing_tid_v5 import LANDMARKS
from signing_digit_geometry_v8 import measure as digit_geometry
from signing_measured_v2 import rotation,unit
from signing_hand_contact_v7 import HandMeshes
from signing_phases_v5 import phases
ROOT=Path(os.environ.get('PRB_RUNTIME_ROOT',Path(__file__).resolve().parents[1]))
MAP=ROOT/'outputs/claims/full_plan_20261022/book_v7/hand_collision_map.json'
VERSION='ASL-BEFORE-PRIOR-TO-CANDIDATE-16.1'
def observe(trace,v):
 series=geometry(trace,v);meshes=HandMeshes(json.loads(MAP.read_text()));names=[Path(x).name for x in v['link_paths']]
 corners=np.array(next(x for x in json.loads(LANDMARKS.read_text())['mesh_landmarks'] if x['path'].endswith('/torso_link/torso_link'))['bbox_corners_in_torso']);lo,hi=corners.min(0),corners.max(0)
 for raw,f in zip(trace,series):
  p=dict(zip(names,map(np.array,raw['link_positions_m'])));q=dict(zip(names,raw['link_quaternions_wxyz']));mcp=digit_geometry(raw,v);width=f['shoulder_width_m'];valid=[]
  f['hand_nonpenetration']=meshes.measure(raw,v)['inter_hand_nonpenetration']
  for side,h in f['hands'].items():
   local=rotation(q['torso_link']).T@(p[side+'_hand_C_MC']-p['torso_link']);h['palm_torso_m']=local.tolist()
   region=bool(hi[0]-.1*width<=local[0]<=hi[0]+1.5*width and abs(local[1])<=1.25*width and lo[2]+.5*(hi[2]-lo[2])<=local[2]<=hi[2])
   fingers=['index','middle','ring','pinky'];axes=[unit(p[side+'_'+d+'_fingertip']-p[side+'_'+d+'_PP']) for d in fingers]
   shape=all(h['digits'][d]['curvature_deg']<=25 and h['digits'][d]['reach_ratio']>=.9 and .15<=mcp[side][d]['mcp_palmar_bend_rad']<=.65 for d in fingers)
   aligned=min(float(a@b) for a,b in zip(axes,axes[1:]))>=.95
   thumb=h['thumb_tip_palm_span'];extended=bool(h['digits']['thumb']['curvature_deg']<=25 and h['digits']['thumb']['reach_ratio']>=.9 and thumb[0]>=.5 and abs(thumb[2])<=.5)
   inward=bool(h['palm_normal_body'][0]<=-.85);direction=bool(h['index_axis_body'][1]>=.8 if side=='right' else h['index_axis_body'][1]<=-.8)
   h['before_pose_terms']=dict(chest_region=region,slightly_bent_four_fingers=shape,parallel_fingers=aligned,extended_thumb=extended,inward_palm=inward,horizontal_fingers=direction)
   valid.append(all(h['before_pose_terms'].values()))
  f['manual_pose']=bool(all(valid))
  left=f['hands']['left'];right=f['hands']['right'];span=.5*(left['hand_span_m']+right['hand_span_m'])
  f['opposed_index_tip_lateral_gap_spans']=abs(left['digits']['index']['tip_body'][1]-right['digits']['index']['tip_body'][1])*width/span
 return series

def check(s):
 if len(s)<15:raise ValueError('insufficient measured states')
 t=np.array([f['t'] for f in s]);l=np.array([f['hands']['left']['palm_body'] for f in s]);r=np.array([f['hands']['right']['palm_body'] for f in s]);good=np.array([f['manual_pose'] for f in s]);safe=np.array([f['hand_nonpenetration'] for f in s])
 if not all(np.isfinite(x).all() for x in [t,l,r]) or not np.allclose(np.diff(t),1/30,atol=1e-6):raise ValueError('finite 30fps measurements required')
 quiet=np.ones(len(t)-1,bool)
 for x in [l,r]:quiet &= np.linalg.norm(np.diff(x,axis=0),axis=1)/np.diff(t)+.005<=.04
 # Right starts in front of the stationary reference, at the same chest level.
 adjacent=np.array([f['opposed_index_tip_lateral_gap_spans'] for f in s],float)
 if not np.isfinite(adjacent).all():raise ValueError('invalid paired fingertip relationship')
 ready_pose=good & safe & (adjacent<=.5) & (r[:,0]-l[:,0]>=.1) & (r[:,0]-l[:,0]<=.5) & (np.abs(r[:,2]-l[:,2])<=.15)
 window=None
 for i in range(len(t)-5):
  if ready_pose[i:i+6].all() and quiet[i:i+5].all():window=i;break
 out=dict(version=VERSION,authored_task_success='FAIL',general_linguistic_recognition='NOT_VALIDATED',source_persona_success='N/A',terms={'stationary_right_in_front_ready':window is not None},metrics={})
 if window is None:return out
 ready=window+5;mask=np.zeros(len(t),bool);mask[window:window+6]=True
 # phases uses its second coordinate as the signed axis: here body-forward X.
 phase=phases(t,r[:,[1,0,2]],mask);runs=phase['runs'];terms=out['terms']
 terms.update(single_bodyward_stroke=len(runs)==1 and runs[0]['sign']==-1,manual_pose_throughout=bool(good[ready:].mean()>=.95),left_stationary=bool(np.max(np.linalg.norm(l[ready:]-l[ready],axis=1))<=.08),no_hand_mesh_penetration=bool(safe.all()),final_bodyward_of_reference=bool((r[-3:,0]<=l[-3:,0]-.1).all()),final_pose_and_hold=bool(good[-3:].all() and quiet[-3:].all()))
 if len(runs)==1:
  a,b=runs[0]['first'],runs[0]['last'];drop=float(r[a,0]-r[b,0]);duration=float(t[b]-t[a]);sideways=np.ptp(r[a:b+1,1:],axis=0)
  terms.update(nonvacuous_retreat=.25<=drop<=.8,bounded_stroke_time=.25<=duration<=3.,bodyward_dominant=bool(max(sideways)<=.6*drop),no_forward_backtrack=float(np.max(r[a:b+1,0]-np.minimum.accumulate(r[a:b+1,0])))<=.05,post_stroke_hold=len(t)-1-b>=3)
  out['metrics'].update(retreat_widths=drop,duration_s=duration,transverse_range_widths=sideways.tolist())
 out['metrics'].update(ready_s=float(t[ready]),phase=phase,pose_fraction=float(good[ready:].mean()));out['terms']={k:bool(v) for k,v in terms.items()}
 if all(out['terms'].values()):out['authored_task_success']='PASS*'
 return out

def evaluate(run,out):
 run=Path(run);out=Path(out);v=json.loads((run/'verification.json').read_text());trace=json.loads((run/'trace.json').read_text())
 if v['status']!='EXECUTED' or v['pose_updates_after_reset']!=0:raise ValueError('invalid physical episode')
 if v['mode']=='astra':
  row=next(x for x in json.loads((ROOT/'motion_player/index.json').read_text())['samples'] if x['number']==v['clip'])
  if row['dataset']!='wlasl' or row['action']!='before':raise ValueError('wrong class/language')
 s=observe(trace,v);r=check(s);out.mkdir(parents=True,exist_ok=False);(out/'timeseries.json').write_text(json.dumps(s,allow_nan=False));r.update(checker_sha256=sha(__file__),trace_sha256=sha(run/'trace.json'),verification_sha256=sha(run/'verification.json'),timeseries_sha256=sha(out/'timeseries.json'));(out/'result.json').write_text(json.dumps(r,indent=2));return r
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--out',required=True);a=p.parse_args();print(json.dumps(evaluate(a.run,a.out)))
