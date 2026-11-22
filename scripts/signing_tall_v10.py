"""Candidate Lifeprint general TALL: index rises from opposite palm.

Selected talld variant only, not very-TALL flat hand above head/gaze.
Needs independent physical controls before prospective task acceptance.
"""
import argparse,json,os
from pathlib import Path
import numpy as np
from signing_go_v3 import observe as base_observe,sha
from signing_tid_v5 import flat_directions,LANDMARKS
from signing_digit_geometry_v8 import measure as mcp_measure
from signing_measured_v2 import rotation,unit
from signing_hand_contact_v7 import HandMeshes
from signing_surface_queries_v10 import SurfaceQueries
from signing_phases_v5 import phases
ROOT=Path(os.environ.get('PRB_RUNTIME_ROOT',Path(__file__).resolve().parents[1]))
VERSION='ASL-TALL-INDEX-FROM-PALM-10.0'
MAP=ROOT/'outputs/claims/full_plan_20261022/book_v7/hand_collision_map.json'

def observe(trace,v):
 s=base_observe(trace,v);mapping=json.loads(MAP.read_text());meshes=HandMeshes(mapping);queries=SurfaceQueries(mapping);names=[Path(x).name for x in v['link_paths']];lm=json.loads(LANDMARKS.read_text());corners=np.array(next(x for x in lm['mesh_landmarks'] if x['path'].endswith('/torso_link/torso_link'))['bbox_corners_in_torso']);lo,hi=corners.min(0),corners.max(0)
 for raw,f in zip(trace,s):
  p=dict(zip(names,map(np.array,raw['link_positions_m'])));q=dict(zip(names,raw['link_quaternions_wxyz']));mcp=mcp_measure(raw,v);left,right=f['hands']['left'],f['hands']['right'];width=f['shoulder_width_m'];f['hand_nonpenetration']=meshes.measure(raw,v)['inter_hand_nonpenetration']
  for side,h in f['hands'].items():
   local=rotation(q['torso_link']).T@(p[side+'_hand_C_MC']-p['torso_link']);h['tall_front_region']=bool(hi[0]-.1*width<=local[0]<=hi[0]+1.5*width and abs(local[1])<=1.25*width and lo[2]<=local[2]<=hi[2]+(.6*width if side=='right' else 0))
   thumb=h['thumb_tip_palm_span'];h['extended_thumb']=bool(h['digits']['thumb']['curvature_deg']<=25 and h['digits']['thumb']['reach_ratio']>=.9 and thumb[0]>=.5 and abs(thumb[2])<=.5)
  left['tall_flat']=bool(all(left['digits'][d]['curvature_deg']<=25 and left['digits'][d]['reach_ratio']>=.9 and abs(mcp['left'][d]['mcp_palmar_bend_rad'])<=.25 for d in ['index','middle','ring','pinky']) and flat_directions(p,'left')['fingers_parallel_in_palm_plane'] and left['extended_thumb'])
  right['tall_index']=bool(right['digits']['index']['curvature_deg']<=25 and right['digits']['index']['reach_ratio']>=.9 and abs(mcp['right']['index']['mcp_palmar_bend_rad'])<=.25 and all(right['digits'][d]['curvature_deg']>=60 and right['digits'][d]['reach_ratio']<=.75 and mcp['right'][d]['mcp_palmar_bend_rad']>=.6 for d in ['middle','ring','pinky']) and right['extended_thumb'])
  f['manual_pose']=bool(left['tall_flat'] and right['tall_index'] and all(h['tall_front_region'] and h['palm_normal_body'][0]>=.85 and h['index_axis_body'][2]>=.85 for h in [left,right]))
  contact=queries.pair(raw,v,'left_hand_C_MC','right_index_elastomer');span=left['hand_span_m'];delta=np.array(contact['second_core_center_world_m'])-contact['first_core_center_world_m'];radial=unit(p['left_index_PP']-p['left_pinky_PP']);distal=unit(p['left_middle_PP']-p['left_hand_C_MC']);normal=-unit(np.cross(radial,distal));contact['right_index_in_front_of_left_palm']=float(delta@normal)>=0
  f['index_palm_contact']=contact;f['contact_ready']=bool(contact['gap_m']<=.15*span and contact['right_index_in_front_of_left_palm'])
 return s

def check(s):
 if len(s)<15:raise ValueError('insufficient measured states')
 t=np.array([f['t'] for f in s]);left=np.array([f['hands']['left']['palm_body'] for f in s]);right=np.array([f['hands']['right']['palm_body'] for f in s]);tip=np.array([f['hands']['right']['digits']['index']['tip_body'] for f in s]);good=np.array([f['manual_pose'] for f in s]);ready_pose=good & np.array([f['contact_ready'] and f['hand_nonpenetration'] for f in s])
 if not all(np.isfinite(x).all() for x in [t,left,right,tip]) or not np.allclose(np.diff(t),1/30,atol=1e-6):raise ValueError('finite 30fps data required')
 quiet=np.ones(len(t)-1,bool)
 for x in [left,right]:quiet &= np.linalg.norm(np.diff(x,axis=0),axis=1)/np.diff(t)+.005<=.04
 window=None
 for i in range(len(t)-5):
  if ready_pose[i:i+6].all() and quiet[i:i+5].all():window=i;break
 result=dict(version=VERSION,authored_task_success='FAIL',general_linguistic_recognition='NOT_VALIDATED',source_persona_success='N/A',terms={'stationary_index_at_palm_ready':window is not None},metrics={})
 if window is None:return result
 mask=np.zeros(len(t),bool);mask[window:window+6]=True;phase=phases(t,right[:,[0,2,1]],mask);runs=phase['runs'];ready=window+5;terms=result['terms'];terms.update(one_upward_stroke=len(runs)==1 and runs[0]['sign']==1,manual_pose_throughout=bool(good[ready:].mean()>=.95),left_stationary=bool(np.max(np.linalg.norm(left[ready:]-left[ready],axis=1))<=.1),no_hand_mesh_penetration=all(f['hand_nonpenetration'] for f in s),final_pose_and_hold=bool(good[-3:].all() and quiet[-3:].all()))
 if len(runs)==1:
  a,b=runs[0]['first'],runs[0]['last'];rise=float(tip[b,2]-tip[a,2]);duration=float(t[b]-t[a]);transverse=np.ptp(tip[a:b+1,:2],axis=0);terms.update(few_inches_upward_extent=.25<=rise<=.8,upward_dominant=bool(np.max(transverse)<=.4*rise),bounded_stroke_time=.25<=duration<=3.,no_downward_backtrack=float(np.max(np.maximum.accumulate(tip[a:b+1,2])-tip[a:b+1,2]))<=.05,post_stroke_hold=len(t)-1-b>=3);result['metrics'].update(rise_shoulder_widths=rise,duration_s=duration,transverse_range_widths=transverse.tolist())
 result['metrics'].update(ready_s=float(t[ready]),phase=phase,pose_fraction=float(good[ready:].mean()));result['terms']={k:bool(v) for k,v in terms.items()}
 if all(result['terms'].values()):result['authored_task_success']='PASS*'
 return result

def evaluate(run,out):
 run=Path(run);out=Path(out);v=json.loads((run/'verification.json').read_text());t=json.loads((run/'trace.json').read_text())
 if v['status']!='EXECUTED' or v['pose_updates_after_reset']!=0:raise ValueError('physical execution failure')
 if v['mode']=='astra':
  row=next(x for x in json.loads((ROOT/'motion_player/index.json').read_text())['samples'] if x['number']==v['clip'])
  if row['dataset']!='wlasl' or row['action']!='tall':raise ValueError('wrong class or language')
 s=observe(t,v);r=check(s);out.mkdir(parents=True,exist_ok=False);(out/'timeseries.json').write_text(json.dumps(s,allow_nan=False));r.update(checker_sha256=sha(__file__),trace_sha256=sha(run/'trace.json'),verification_sha256=sha(run/'verification.json'),timeseries_sha256=sha(out/'timeseries.json'),landmarks_sha256=sha(LANDMARKS));(out/'result.json').write_text(json.dumps(r,indent=2));return r
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--out',required=True);a=p.parse_args();print(json.dumps(evaluate(a.run,a.out)))
