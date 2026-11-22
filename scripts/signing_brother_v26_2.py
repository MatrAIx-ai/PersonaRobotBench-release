"""Candidate sourced MEB ABI manual form, with explicit robot lower-shell proxy.
Not native recognition or reconstruction of AUTSL agabey recordings.
"""
import argparse,json,os
from pathlib import Path
import numpy as np
from signing_go_v3 import observe as base_observe,sha
from signing_digit_geometry_v8 import measure as digits
from signing_head_regions_v21 import load,measure as anchors
from signing_shell_surface_v28 import ShellSurface
from signing_shell_guard_v26 import ShellGuard
from signing_phases_v5 import phases
from signing_measured_v2 import unit
ROOT=Path(os.environ.get('PRB_RUNTIME_ROOT',Path(__file__).resolve().parents[1]));BASE=ROOT/'outputs/claims/full_plan_20261022';VERSION='TID-ABI-THUMB-DOWN-FORWARD-CANDIDATE-26.2'
def observe(trace,v):
 s=base_observe(trace,v);mapping=load(BASE/'head_regions_v21/landmarks_candidate.json',ROOT);hand=json.loads((BASE/'book_v7/hand_collision_map.json').read_text());body=json.loads((BASE/'body_surface_v8/mesh_map.json').read_text());head=next(m for m in body['meshes'] if m['path']==mapping['mesh_path']);torso=next(m for m in body['meshes'] if m['path'].endswith('/torso_link/torso_link/torso_link'));guard=ShellSurface(hand,head);torso_guard=ShellGuard(hand,torso)
 for raw,f in zip(trace,s):
  names=[Path(x).name for x in v['link_paths']];positions=dict(zip(names,map(np.array,raw['link_positions_m'])));left=unit(positions['left_shoulder_pitch_link']-positions['right_shoulder_pitch_link']);up=unit(np.array(f['head_center_m'])-positions['pelvis']-left*((np.array(f['head_center_m'])-positions['pelvis'])@left));f['thumb_up_dot']=float(unit(positions['right_thumb_fingertip']-positions['right_thumb_DP'])@up)
  h=f['hands']['right'];mcp=digits(raw,v)['right'];thumb=h['thumb_tip_palm_span'];shape=all(h['digits'][d]['curvature_deg']>=60 and h['digits'][d]['reach_ratio']<=.75 and mcp[d]['mcp_palmar_bend_rad']>=.6 for d in ['index','middle','ring','pinky']);extended=h['digits']['thumb']['curvature_deg']<=25 and h['digits']['thumb']['reach_ratio']>=.9 and thumb[0]>=.5 and abs(thumb[2])<=.5
  f['manual_pose']=bool(shape and extended);point=anchors(raw,v,mapping)['anchors_world_m']['front_lower_rim'];f['thumb_to_lower_shell_gap_span']=guard.point_gap(raw,v,'right_thumb_elastomer',point)/h['hand_span_m'];f['head_guard']=guard.measure(raw,v);f['torso_guard']=torso_guard.measure(raw,v);f['body_nonpenetration']=f['head_guard']['nonpenetration'] and f['torso_guard']['nonpenetration']
 return s

def check(s):
 if len(s)<15:raise ValueError('insufficient states')
 t=np.array([f['t'] for f in s]);p=np.array([f['hands']['right']['digits']['thumb']['tip_body'] for f in s]);good=np.array([f['manual_pose'] for f in s]);gap=np.array([f['thumb_to_lower_shell_gap_span'] for f in s]);clear=np.array([f['body_nonpenetration'] for f in s]);quiet=np.linalg.norm(np.diff(p,axis=0),axis=1)/np.diff(t)+.005<=.04
 if not all(np.isfinite(x).all() for x in [t,p,gap]) or not np.allclose(np.diff(t),1/30,atol=1e-6):raise ValueError('finite 30fps data required')
 ready=good & clear & (gap<=.15) & np.array([f['thumb_up_dot']>=.8 for f in s]);phase=phases(t,p[:,[1,2,0]],ready);start=phase['ready_frame'];runs=phase['runs'];r=dict(version=VERSION,authored_task_success='FAIL',general_linguistic_recognition='NOT_VALIDATED',source_persona_success='N/A',terms={'quiet_thumb_at_lower_shell_ready':start is not None},metrics={'phase':phase})
 if start is None:return r
 terms=r['terms'];terms.update(one_downward_stroke=len(runs)==1 and runs[0]['sign']==-1,manual_pose_throughout=bool(good[start:].mean()>=.95),no_head_or_torso_envelope_penetration=bool(clear.all()),final_pose_and_hold=bool(good[-3:].all() and quiet[-3:].all()))
 if len(runs)==1:
  a,b=runs[0]['first'],runs[0]['last'];forward=float(p[b,0]-p[a,0]);down=float(p[a,2]-p[b,2]);duration=float(t[b]-t[a]);side=float(np.ptp(p[a:b+1,1]));terms.update(down_extent=.15<=down<=.7,forward_extent=.15<=forward<=.7,diagonal_not_only_sideways=side<=.5*min(down,forward),bounded_time=.25<=duration<=3.,no_upward_reversal=float(np.max(p[start:,2]-np.minimum.accumulate(p[start:,2])))<=.05,no_backward_reversal=float(np.max(np.maximum.accumulate(p[start:,0])-p[start:,0]))<=.05,poststroke_hold=len(t)-1-b>=3);r['metrics'].update(down_widths=down,forward_widths=forward,lateral_range_widths=side,duration_s=duration)
 r['terms']={k:bool(x) for k,x in terms.items()}
 if all(r['terms'].values()):r['authored_task_success']='PASS*'
 return r

def evaluate(run,out):
 run=Path(run);out=Path(out);v=json.loads((run/'verification.json').read_text());t=json.loads((run/'trace.json').read_text())
 if v['status']!='EXECUTED' or v['pose_updates_after_reset']!=0:raise ValueError('physical execution failure')
 if v['mode']=='astra':
  row=next(r for r in json.loads((ROOT/'motion_player/index.json').read_text())['samples'] if r['number']==v['clip'])
  if row['dataset']!='autsl' or row['action']!='brother':raise ValueError('wrong language/class')
 series=observe(t,v);r=check(series);out.mkdir(exist_ok=False,parents=True);(out/'timeseries.json').write_text(json.dumps(series,allow_nan=False));r.update(checker_sha256=sha(__file__),trace_sha256=sha(run/'trace.json'),verification_sha256=sha(run/'verification.json'),timeseries_sha256=sha(out/'timeseries.json'));(out/'result.json').write_text(json.dumps(r,indent=2));return r
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=evaluate(a.run,a.out);print(r['authored_task_success'],r['terms'])
