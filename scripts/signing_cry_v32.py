"""Candidate sourced MEB AGLAMAK: right V fingers at paired shell proxies, lower.
Not ASL CRY, source-video reconstruction or human facial anatomy certification.
"""
import argparse,json,os
from pathlib import Path
import numpy as np
from signing_sister_v27 import observe as sister_observe
from signing_front_collider_regions_v32 import mapping,world_point
from signing_shell_guard_v26 import ShellGuard
from signing_phases_v5 import phases
from signing_go_v3 import sha
ROOT=Path(os.environ.get('PRB_RUNTIME_ROOT',Path(__file__).resolve().parents[1]));BASE=ROOT/'outputs/claims/full_plan_20261022';VERSION='TID-AGLAMAK-PAIRED-FRONT-SHELL-CANDIDATE-32.0'
def observe(trace,v):
 s=sister_observe(trace,v);m=mapping(BASE/'body_surface_v8/mesh_map.json',BASE/'head_regions_v21/landmarks_candidate.json');hand=json.loads((BASE/'book_v7/hand_collision_map.json').read_text());body=json.loads((BASE/'body_surface_v8/mesh_map.json').read_text());guard=ShellGuard(hand,next(x for x in body['meshes'] if x['path']==m['collision_mesh_path']))
 for raw,f in zip(trace,s):
  h=f['hands']['right'];f['paired_upper_shell_gaps_span']=[guard.point_gap(raw,v,'right_'+digit+'_elastomer',world_point(raw,v,m['regions'][side]))/h['hand_span_m'] for digit,side in [('index','right'),('middle','left')]]
 return s

def check(s):
 if len(s)<15:raise ValueError('insufficient measured frames')
 t=np.array([f['t'] for f in s]);p=np.array([f['active_tip_body'] for f in s]);g=np.array([f['paired_upper_shell_gaps_span'] for f in s]);good=np.array([f['manual_pose'] for f in s],bool);clear=np.array([f['body_nonpenetration'] for f in s],bool)
 if p.shape!=(len(s),3) or g.shape!=(len(s),2) or not all(np.isfinite(x).all() for x in [t,p,g]) or not np.allclose(np.diff(t),1/30,atol=1e-6):raise ValueError('finite30fps states required')
 phase=phases(t,p[:,[0,2,1]],good&clear&(g.max(axis=1)<=.15));start=phase['ready_frame'];runs=phase['runs'];r=dict(version=VERSION,authored_task_success='FAIL',general_linguistic_recognition='NOT_VALIDATED',source_persona_success='N/A',terms={'both_fingertips_at_paired_upper_shell':start is not None},metrics={'phase':phase})
 if start is None:return r
 quiet=np.linalg.norm(np.diff(p,axis=0),axis=1)/np.diff(t)+.005<=.04;terms=r['terms'];terms.update(one_downward_stroke=len(runs)==1 and runs[0]['sign']==-1,manual_pose_throughout=good[start:].mean()>=.95,actual_collider_nonpenetration=clear.all(),final_hold=good[-3:].all() and quiet[-3:].all(),no_upward_reversal=np.max(p[start:,2]-np.minimum.accumulate(p[start:,2]))<=.05)
 if len(runs)==1:
  a,b=runs[0]['first'],runs[0]['last'];drop=float(p[a,2]-p[b,2]);side=np.ptp(p[a:b+1,[0,1]],axis=0);duration=float(t[b]-t[a]);terms.update(downward_extent=.15<=drop<=.7,downward_dominant=bool(max(side)<=.5*drop),bounded_time=.25<=duration<=3.,poststroke_hold=len(t)-1-b>=3);r['metrics'].update(drop_widths=drop,horizontal_ranges_widths=side.tolist(),duration_s=duration)
 r['terms']={k:bool(x) for k,x in terms.items()}
 if all(r['terms'].values()):r['authored_task_success']='PASS*'
 return r

def evaluate(run,out):
 run,out=Path(run),Path(out);v=json.loads((run/'verification.json').read_text());t=json.loads((run/'trace.json').read_text())
 if v['status']!='EXECUTED' or v.get('pose_updates_after_reset')!=0:raise ValueError('physical failure')
 if v['mode']=='astra':
  row=next(x for x in json.loads((ROOT/'motion_player/index.json').read_text())['samples'] if x['number']==v['clip'])
  if row['dataset']!='autsl' or row['action']!='cry':raise ValueError('wrong language/class')
 s=observe(t,v);r=check(s);out.mkdir(parents=True,exist_ok=False);(out/'timeseries.json').write_text(json.dumps(s,allow_nan=False));r.update(checker_sha256=sha(__file__),trace_sha256=sha(run/'trace.json'),verification_sha256=sha(run/'verification.json'),timeseries_sha256=sha(out/'timeseries.json'));(out/'result.json').write_text(json.dumps(r,indent=2));return r
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=evaluate(a.run,a.out);print(r['authored_task_success'],r['terms'])
