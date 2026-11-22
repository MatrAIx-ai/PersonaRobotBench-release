"""Candidate MEB ABLA second variant: two open fingers at chin, then lift.
Uses an explicit released robot lower-head collider proxy, not human recognition.
Physical controls and independent source gate are mandatory before model use.
"""
import argparse,json,os
from pathlib import Path
import numpy as np
from signing_go_v3 import observe as base_observe,sha
from signing_digit_geometry_v8 import measure as digits
from signing_collider_regions_v29 import mapping,world_point
from signing_shell_guard_v26 import ShellGuard
from signing_hand_body_guard_v1 import HandBodyGuard
from signing_phases_v5 import phases
from signing_measured_v2 import unit
ROOT=Path(os.environ.get('PRB_RUNTIME_ROOT',Path(__file__).resolve().parents[1]));BASE=ROOT/'outputs/claims/full_plan_20261022';VERSION='TID-ABLA-SECOND-VARIANT-CANDIDATE-27.0'
def observe(trace,v):
 s=base_observe(trace,v);m=mapping(BASE/'body_surface_v8/mesh_map.json',BASE/'head_regions_v21/landmarks_candidate.json');hand=json.loads((BASE/'book_v7/hand_collision_map.json').read_text());body=json.loads((BASE/'body_surface_v8/mesh_map.json').read_text());shell=next(x for x in body['meshes'] if x['path']==m['collision_mesh_path']);surface=ShellGuard(hand,shell);physical=HandBodyGuard();names=[Path(x).name for x in v['link_paths']]
 for raw,f in zip(trace,s):
  p=dict(zip(names,map(np.array,raw['link_positions_m'])));h=f['hands']['right'];mc=digits(raw,v)['right'];fold=all(h['digits'][d]['curvature_deg']>=60 and h['digits'][d]['reach_ratio']<=.75 and mc[d]['mcp_palmar_bend_rad']>=.6 for d in ['ring','pinky']);opened=all(h['digits'][d]['curvature_deg']<=25 and h['digits'][d]['reach_ratio']>=.9 and abs(mc[d]['mcp_palmar_bend_rad'])<=.25 for d in ['index','middle']);thumb=h['thumb_tip_palm_span'];dist=[]
  for d in ['ring','pinky']:
   points=[p['right_'+d+'_'+part] for part in ['PP','MP','DP','fingertip']]
   for a,b in zip(points,points[1:]):
    z=b-a;u=np.clip((p['right_thumb_fingertip']-a)@z/(z@z),0,1);dist.append(np.linalg.norm(p['right_thumb_fingertip']-a-u*z)/h['hand_span_m'])
  folded_thumb=bool(-1.1<=thumb[0]<=.1 and -.5<=thumb[1]<=.8 and .1<=thumb[2]<=1.5 and min(dist)<=.35 and h['thumb_distal_radial_alignment']<=-.2 and h['digits']['thumb']['curvature_deg']>=30)
  f['manual_pose']=bool(fold and opened and folded_thumb and h['palm_normal_body'][0]<=-.8 and h['index_axis_body'][2]>=.8)
  point=world_point(raw,v,m);f['two_tip_lower_shell_gaps_span']=[surface.point_gap(raw,v,'right_'+d+'_elastomer',point)/h['hand_span_m'] for d in ['index','middle']];f['active_tip_body']=np.mean([h['digits'][d]['tip_body'] for d in ['index','middle']],axis=0).tolist();f['actual_collider_guard']=physical.measure(raw,v);f['body_nonpenetration']=f['actual_collider_guard']['nonpenetration']
 return s

def check(s):
 if len(s)<15:raise ValueError('insufficient measured frames')
 t=np.array([f['t'] for f in s]);p=np.array([f['active_tip_body'] for f in s]);g=np.array([f['two_tip_lower_shell_gaps_span'] for f in s]);good=np.array([f['manual_pose'] for f in s],bool);clear=np.array([f['body_nonpenetration'] for f in s],bool)
 if p.shape!=(len(s),3) or g.shape!=(len(s),2) or not all(np.isfinite(x).all() for x in [t,p,g]) or not np.allclose(np.diff(t),1/30,atol=1e-6):raise ValueError('finite dense measurements required')
 phase=phases(t,p[:,[0,2,1]],good&clear&(g.max(axis=1)<=.15));start=phase['ready_frame'];runs=phase['runs'];r=dict(version=VERSION,authored_task_success='FAIL',general_linguistic_recognition='NOT_VALIDATED',source_persona_success='N/A',terms={'quiet_two_finger_lower_shell_contact':start is not None},metrics={'phase':phase})
 if start is None:return r
 quiet=np.linalg.norm(np.diff(p,axis=0),axis=1)/np.diff(t)+.005<=.04;terms=r['terms'];terms.update(one_upward_stroke=len(runs)==1 and runs[0]['sign']==1,manual_pose_throughout=good[start:].mean()>=.95,actual_collider_nonpenetration=clear.all(),final_hold=good[-3:].all() and quiet[-3:].all(),no_downward_reversal=np.max(np.maximum.accumulate(p[start:,2])-p[start:,2])<=.05)
 if len(runs)==1:
  a,b=runs[0]['first'],runs[0]['last'];rise=float(p[b,2]-p[a,2]);side=np.ptp(p[a:b+1,[0,1]],axis=0);duration=float(t[b]-t[a]);terms.update(upward_extent=.15<=rise<=.7,upward_dominant=bool(max(side)<=.5*rise),bounded_time=.25<=duration<=3.,poststroke_hold=len(t)-1-b>=3);r['metrics'].update(rise_widths=rise,horizontal_ranges_widths=side.tolist(),duration_s=duration)
 r['terms']={k:bool(x) for k,x in terms.items()}
 if all(r['terms'].values()):r['authored_task_success']='PASS*'
 return r

def evaluate(run,out):
 run,out=Path(run),Path(out);v=json.loads((run/'verification.json').read_text());trace=json.loads((run/'trace.json').read_text())
 if v['status']!='EXECUTED' or v.get('pose_updates_after_reset')!=0:raise ValueError('physical failure')
 if v['mode']=='astra':
  row=next(x for x in json.loads((ROOT/'motion_player/index.json').read_text())['samples'] if x['number']==v['clip'])
  if row['dataset']!='autsl' or row['action']!='sister':raise ValueError('wrong class or language')
 s=observe(trace,v);r=check(s);out.mkdir(parents=True,exist_ok=False);(out/'timeseries.json').write_text(json.dumps(s,allow_nan=False));r.update(checker_sha256=sha(__file__),trace_sha256=sha(run/'trace.json'),verification_sha256=sha(run/'verification.json'),timeseries_sha256=sha(out/'timeseries.json'));(out/'result.json').write_text(json.dumps(r,indent=2));return r
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=evaluate(a.run,a.out);print(r['authored_task_success'],r['terms'])
