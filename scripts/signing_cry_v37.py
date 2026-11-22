"""Source-grounded MEB AGLAMAK (official AUTSL aglamak/class7) authored robot manual form.

Selected variant (MEB printed13/PDF28): right hand at face level, index and middle
fingers open, other fingers closed; the fingertips touch the eyes, then the hand is
lowered. Robot eye-role locations are the two released upper-front head-shell rim
vertices projected forward onto the ACTUAL enabled convex head collider (explicit
authored proxies; the robot has no eyes). Every measured frame is evaluated; there
is no best-window search and no use of action/phase text. Not ASL CRY, native TID
recognition, AUTSL recording reconstruction, nonmanual/emotion or persona.
"""
import argparse,json,os
from pathlib import Path
import numpy as np
from signing_go_v3 import observe as base_observe,sha
from signing_digit_geometry_v8 import measure as digit_geometry
from signing_front_collider_regions_v32 import mapping as eye_role_mapping,__file__ as EYE_MODULE
from signing_collider_regions_v29 import world_point
from signing_shell_guard_v26 import ShellGuard
from signing_hand_body_guard_v1 import HandBodyGuard,__file__ as GUARD_MODULE
from signing_phases_v5 import phases
ROOT=Path(os.environ.get('PRB_RUNTIME_ROOT',Path(__file__).resolve().parents[1]));BASE=ROOT/'outputs/claims/full_plan_20261022'
BODY_MAP=BASE/'body_surface_v8/mesh_map.json';VISUAL_MAP=BASE/'head_regions_v21/landmarks_candidate.json';HAND_MAP=BASE/'book_v7/hand_collision_map.json'
VERSION='TID-AGLAMAK-V-TIPS-AT-PAIRED-EYE-PROXIES-THEN-DOWN-AND-NONPENETRATION-37.0'
THRESHOLDS=dict(extended_curvature_max_deg=25.,extended_reach_min=.9,extended_mcp_abs_max_rad=.25,folded_curvature_min_deg=60.,folded_reach_max=.75,folded_mcp_min_rad=.6,thumb_radial_span=(-1.1,.1),thumb_distal_span=(-.5,.8),thumb_palmar_span=(.1,1.5),thumb_folded_bone_distance_max_span=.35,thumb_distal_radial_alignment_max=-.2,thumb_curvature_min_deg=30.,eye_contact_gap_max_span=.15,quiet_speed_plus_noise_max=.04,velocity_noise=.005,drop_widths=(.15,.7),horizontal_range_max_fraction_of_drop=.5,stroke_seconds=(.25,3.),upward_reversal_max_widths=.05,left_displacement_max_widths=.05,manual_pose_fraction_min=.95,final_quiet_frames=3,poststroke_hold_frames=3)

def shape_terms(h,mcp,p):
 T=THRESHOLDS;extended=all(h['digits'][d]['curvature_deg']<=T['extended_curvature_max_deg'] and h['digits'][d]['reach_ratio']>=T['extended_reach_min'] and abs(mcp[d]['mcp_palmar_bend_rad'])<=T['extended_mcp_abs_max_rad'] for d in ['index','middle'])
 folded=all(h['digits'][d]['curvature_deg']>=T['folded_curvature_min_deg'] and h['digits'][d]['reach_ratio']<=T['folded_reach_max'] and mcp[d]['mcp_palmar_bend_rad']>=T['folded_mcp_min_rad'] for d in ['ring','pinky'])
 tip=p['right_thumb_fingertip'];distances=[]
 for d in ['ring','pinky']:
  chain=[p[f'right_{d}_{j}'] for j in ['PP','MP','DP','fingertip']]
  for a,b in zip(chain,chain[1:]):
   z=b-a;u=np.clip((tip-a)@z/(z@z),0,1);distances.append(float(np.linalg.norm(tip-a-u*z)/h['hand_span_m']))
 th=h['thumb_tip_palm_span'];(r0,r1),(d0,d1),(n0,n1)=T['thumb_radial_span'],T['thumb_distal_span'],T['thumb_palmar_span']
 closed=bool(r0<=th[0]<=r1 and d0<=th[1]<=d1 and n0<=th[2]<=n1 and min(distances)<=T['thumb_folded_bone_distance_max_span'] and h['thumb_distal_radial_alignment']<=T['thumb_distal_radial_alignment_max'] and h['digits']['thumb']['curvature_deg']>=T['thumb_curvature_min_deg'])
 return dict(index_middle_extended=bool(extended),ring_pinky_folded=bool(folded),thumb_closed=closed),min(distances)

def paired_gap(g):
 """One DISTINCT extended fingertip at each eye-role proxy; finger-to-eye assignment is not specified by the source."""
 return float(min(max(g['index_right'],g['middle_left']),max(g['index_left'],g['middle_right'])))

def observe(trace,v):
 s=base_observe(trace,v);m=eye_role_mapping(BODY_MAP,VISUAL_MAP);body=json.loads(BODY_MAP.read_text());hand=json.loads(HAND_MAP.read_text())
 shell=ShellGuard(hand,next(x for x in body['meshes'] if x['path']==m['collision_mesh_path']));guard=HandBodyGuard();names=[Path(x).name for x in v['link_paths']]
 for raw,f in zip(trace,s):
  p=dict(zip(names,map(np.asarray,raw['link_positions_m'])));h=f['hands']['right'];terms,bone=shape_terms(h,digit_geometry(raw,v)['right'],p)
  h['cry_shape_terms']=terms;h['cry_thumb_to_ring_pinky_span']=bone;f['manual_pose']=bool(all(terms.values()))
  eyes={side:world_point(raw,v,m['regions'][side]) for side in ['right','left']}
  g={f'{d}_{side}':float(shell.point_gap(raw,v,f'right_{d}_elastomer',eyes[side])/h['hand_span_m']) for d in ['index','middle'] for side in ['right','left']}
  f['eye_proxy_gaps_span']=g;f['paired_eye_gap_span']=paired_gap(g)
  f['active_tip_body']=np.mean([h['digits'][d]['tip_body'] for d in ['index','middle']],axis=0).tolist()
  c=guard.measure(raw,v);f['body_nonpenetration']=bool(c['nonpenetration']);f['body_max_intersection_inradius_m']=float(c['max_intersection_inradius_m']);f['body_overlap_pairs']=c['overlap_pairs']
 return s

def check(s):
 T=THRESHOLDS
 if len(s)<15:raise ValueError('insufficient measured states')
 t=np.array([f['t'] for f in s],float);p=np.array([f['active_tip_body'] for f in s],float);left=np.array([f['hands']['left']['palm_body'] for f in s],float);gap=np.array([f['paired_eye_gap_span'] for f in s],float);good=np.array([f['manual_pose'] for f in s],bool);clear=np.array([f['body_nonpenetration'] for f in s],bool)
 if p.shape!=(len(t),3) or left.shape!=(len(t),3) or not all(np.isfinite(x).all() for x in [t,p,left,gap]) or not np.allclose(np.diff(t),1/30,atol=1e-6):raise ValueError('finite dense 30fps measurements required')
 contact=good&(gap<=T['eye_contact_gap_max_span']);phase=phases(t,p[:,[0,2,1]],contact);start=phase['ready_frame'];runs=phase['runs']
 quiet=np.linalg.norm(np.diff(p,axis=0),axis=1)/np.diff(t)+T['velocity_noise']<=T['quiet_speed_plus_noise_max']
 r=dict(version=VERSION,authored_task_success='FAIL',general_linguistic_recognition='NOT_VALIDATED',source_persona_success='N/A',terms={'quiet_v_fingertips_at_paired_eye_proxies':start is not None},metrics=dict(phase=phase,min_paired_eye_gap_span=float(gap.min()),contact_pose_frames=int(contact.sum()),manual_pose_fraction_all_frames=float(good.mean())))
 terms=r['terms']
 if start is not None:
  r['metrics'].update(ready_s=float(t[start]),ready_frame=int(start),ready_paired_eye_gap_span=float(gap[start]),ready_eye_proxy_gaps_span=s[start]['eye_proxy_gaps_span'],manual_pose_fraction_after_ready=float(good[start:].mean()))
  terms.update(exactly_one_downward_stroke=len(runs)==1 and runs[0]['sign']==-1,manual_pose_throughout=bool(good[start:].mean()>=T['manual_pose_fraction_min']),left_hand_inactive=bool(np.max(np.linalg.norm(left[start:]-left[start],axis=1))<=T['left_displacement_max_widths']),no_upward_reversal=bool(np.max(p[start:,2]-np.minimum.accumulate(p[start:,2]))<=T['upward_reversal_max_widths']),final_pose_and_hold=bool(good[-T['final_quiet_frames']:].all() and quiet[-T['final_quiet_frames']:].all()))
  r['metrics'].update(left_max_displacement_widths=float(np.max(np.linalg.norm(left[start:]-left[start],axis=1))),max_upward_reversal_widths=float(np.max(p[start:,2]-np.minimum.accumulate(p[start:,2]))),runs=[dict(sign=x['sign'],onset_s=float(t[x['first']]),end_s=float(t[x['last']])) for x in runs])
  if runs:
   a=runs[0]['first'];r['metrics'].update(stroke_onset_paired_eye_gap_span=float(gap[a]),prestroke_drift_widths=float(np.max(np.linalg.norm(p[start:a+1]-p[start],axis=1))))
  if len(runs)==1:
   a,b=runs[0]['first'],runs[0]['last'];drop=float(p[a,2]-p[b,2]);side=np.ptp(p[start:,:2],axis=0);duration=float(t[b]-t[a])
   terms.update(downward_extent=T['drop_widths'][0]<=drop<=T['drop_widths'][1],downward_dominant=bool(np.max(side)<=T['horizontal_range_max_fraction_of_drop']*drop),bounded_stroke_time=T['stroke_seconds'][0]<=duration<=T['stroke_seconds'][1],poststroke_hold=len(t)-1-b>=T['poststroke_hold_frames'])
   r['metrics'].update(drop_widths=drop,horizontal_ranges_after_ready_widths=side.tolist(),stroke_horizontal_ranges_widths=np.ptp(p[a:b+1,:2],axis=0).tolist(),stroke_duration_s=duration,stroke_onset_s=float(t[a]),stroke_end_s=float(t[b]))
 terms['hand_head_torso_and_interhand_nonpenetration']=bool(clear.all())
 r['metrics'].update(nonpenetration_max_intersection_inradius_m=float(max(f['body_max_intersection_inradius_m'] for f in s)),guard_failed_frames=[int(i) for i in np.where(~clear)[0]])
 r['terms']={k:bool(x) for k,x in terms.items()}
 if start is not None and len(runs)==1 and all(r['terms'].values()):r['authored_task_success']='PASS*'
 return r

def evaluate(run,out):
 run,out=Path(run),Path(out);v=json.loads((run/'verification.json').read_text())
 if v.get('status')!='EXECUTED' or v.get('pose_updates_after_reset')!=0:raise ValueError('physical execution failure')
 if v['mode']=='astra':
  row=next(x for x in json.loads((ROOT/'motion_player/index.json').read_text())['samples'] if x['number']==v['clip'])
  if row['dataset']!='autsl' or row['action']!='cry':raise ValueError('wrong language/class')
 trace=json.loads((run/'trace.json').read_text());s=observe(trace,v);r=check(s);out.mkdir(parents=True,exist_ok=False);(out/'timeseries.json').write_text(json.dumps(s,allow_nan=False))
 r.update(checker_sha256=sha(__file__),phase_module_sha256=sha(Path(__file__).with_name('signing_phases_v5.py')),eye_role_proxy_module_sha256=sha(EYE_MODULE),body_guard_sha256=sha(GUARD_MODULE),body_guard_source_hashes=HandBodyGuard().source_hashes,trace_sha256=sha(run/'trace.json'),verification_sha256=sha(run/'verification.json'),timeseries_sha256=sha(out/'timeseries.json'))
 (out/'result.json').write_text(json.dumps(r,indent=2));return r

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--run',required=True);a.add_argument('--out',required=True);a=a.parse_args();r=evaluate(a.run,a.out);print(r['authored_task_success'],json.dumps(r['terms']))
