"""Candidate sourced MEB ABLA second variant (TID 'abla', official AUTSL class 0).

Selected MEB printed2/PDF17 '2. ISARET' only: right index and middle open and
adjacent, ring/pinky and thumb closed, palm toward the signer with the open
fingers upward; both open finger pads touch the explicit lower-front robot
head-shell (chin-role) proxy, then the hand is raised upward once and held.
The first variant (spread V, right chin edge to right cheek) is not mixed in.
Explicit authored robot anatomical proxy; not native TID recognition, AUTSL
signer style, persona or source-recording reconstruction.
"""
import argparse,json,os
from pathlib import Path
import numpy as np
from signing_go_v3 import observe as base_observe,sha
from signing_digit_geometry_v8 import measure as digit_geometry
from signing_collider_regions_v29 import mapping as collider_mapping,world_point
from signing_shell_guard_v26 import ShellGuard
from signing_hand_body_guard_v1 import HandBodyGuard
from signing_phases_v5 import phases
from signing_measured_v2 import unit
ROOT=Path(os.environ.get('PRB_RUNTIME_ROOT',Path(__file__).resolve().parents[1]));BASE=ROOT/'outputs/claims/full_plan_20261022'
VERSION='TID-ABLA-SECOND-VARIANT-CHIN-TOUCH-RISE-38.0'
GUARD_TERM='hand_head_torso_and_interhand_nonpenetration'
T=dict(open_curvature_max_deg=25,open_reach_min=.9,open_abs_mcp_bend_max_rad=.25,open_pair_axis_dot_min=.95,closed_curvature_min_deg=60,closed_reach_max=.75,closed_mcp_bend_min_rad=.6,
 thumb_radial_span=(-1.1,.1),thumb_distal_span=(-.5,.8),thumb_palmar_span=(.1,1.5),thumb_to_ring_pinky_bone_max_span=.35,thumb_distal_radial_alignment_max=-.2,thumb_curvature_min_deg=30,
 palm_forward_dot_max=-.7071,open_finger_up_dot_min=.7071,pad_anchor_gap_max_span=.15,ready_speed_max=.04,velocity_uncertainty=.005,rise_widths=(.15,.7),horizontal_range_max_fraction_of_rise=.5,
 rise_seconds=(.25,3.),ready_stationary_max_widths=.02,downward_reversal_max_widths=.05,pose_fraction_min=.95,left_inactive_max_widths=.05,final_hold_frames=3)

def observe(trace,v):
 s=base_observe(trace,v);m=collider_mapping(BASE/'body_surface_v8/mesh_map.json',BASE/'head_regions_v21/landmarks_candidate.json')
 hand=json.loads((BASE/'book_v7/hand_collision_map.json').read_text());body=json.loads((BASE/'body_surface_v8/mesh_map.json').read_text())
 shell=next(x for x in body['meshes'] if x['path']==m['collision_mesh_path']);surface=ShellGuard(hand,shell);physical=HandBodyGuard();names=[Path(x).name for x in v['link_paths']]
 for raw,f in zip(trace,s):
  p=dict(zip(names,map(np.array,raw['link_positions_m'])));h=f['hands']['right'];mcp=digit_geometry(raw,v)['right'];span=h['hand_span_m']
  head=np.array(f['head_center_m']);left=unit(p['left_shoulder_pitch_link']-p['right_shoulder_pitch_link']);up=unit((head-p['pelvis'])-left*((head-p['pelvis'])@left));axes=np.stack([unit(np.cross(left,up)),left,up])
  axis={d:unit(p['right_'+d+'_fingertip']-p['right_'+d+'_PP']) for d in ['index','middle']}
  opened=all(h['digits'][d]['curvature_deg']<=T['open_curvature_max_deg'] and h['digits'][d]['reach_ratio']>=T['open_reach_min'] and abs(mcp[d]['mcp_palmar_bend_rad'])<=T['open_abs_mcp_bend_max_rad'] for d in ['index','middle'])
  pair_dot=float(axis['index']@axis['middle'])
  closed=all(h['digits'][d]['curvature_deg']>=T['closed_curvature_min_deg'] and h['digits'][d]['reach_ratio']<=T['closed_reach_max'] and mcp[d]['mcp_palmar_bend_rad']>=T['closed_mcp_bend_min_rad'] for d in ['ring','pinky'])
  tip=p['right_thumb_fingertip'];bones=[]
  for d in ['ring','pinky']:
   chain=[p['right_'+d+'_'+part] for part in ['PP','MP','DP','fingertip']]
   for a,b in zip(chain,chain[1:]):
    z=b-a;u=np.clip((tip-a)@z/(z@z),0,1);bones.append(float(np.linalg.norm(tip-a-u*z)/span))
  thumb=h['thumb_tip_palm_span']
  thumb_closed=bool(T['thumb_radial_span'][0]<=thumb[0]<=T['thumb_radial_span'][1] and T['thumb_distal_span'][0]<=thumb[1]<=T['thumb_distal_span'][1] and T['thumb_palmar_span'][0]<=thumb[2]<=T['thumb_palmar_span'][1] and min(bones)<=T['thumb_to_ring_pinky_bone_max_span'] and h['thumb_distal_radial_alignment']<=T['thumb_distal_radial_alignment_max'] and h['digits']['thumb']['curvature_deg']>=T['thumb_curvature_min_deg'])
  up_dots=[float((axes@axis[d])[2]) for d in ['index','middle']]
  palm=h['palm_normal_body'][0]<=T['palm_forward_dot_max'];fingers_up=min(up_dots)>=T['open_finger_up_dot_min']
  shape=dict(index_middle_open=bool(opened),index_middle_adjacent=bool(pair_dot>=T['open_pair_axis_dot_min']),ring_pinky_closed=bool(closed),thumb_closed=thumb_closed,palm_toward_signer=bool(palm),open_fingers_up=bool(fingers_up))
  point=world_point(raw,v,m);gaps=[surface.point_gap(raw,v,'right_'+d+'_elastomer',point)/span for d in ['index','middle']];guard=physical.measure(raw,v)
  f['abla']=dict(shape_terms=shape,manual_pose=bool(all(shape.values())),pair_axis_dot=pair_dot,open_finger_up_dots=up_dots,thumb_to_ring_pinky_bone_span=min(bones),pad_anchor_gaps_span=gaps,anchor_world_m=point.tolist(),active_tip_body=np.mean([h['digits'][d]['tip_body'] for d in ['index','middle']],axis=0).tolist(),nonpenetration=bool(guard['nonpenetration']),max_intersection_inradius_m=float(guard['max_intersection_inradius_m']),overlap_pairs=guard['overlap_pairs'])
 return s

def check(s):
 if len(s)<15:raise ValueError('insufficient measured frames')
 t=np.array([f['t'] for f in s],float);tip=np.array([f['abla']['active_tip_body'] for f in s],float);gap=np.array([f['abla']['pad_anchor_gaps_span'] for f in s],float);left=np.array([f['hands']['left']['palm_body'] for f in s],float)
 good=np.array([f['abla']['manual_pose'] for f in s],bool);clear=np.array([f['abla']['nonpenetration'] for f in s],bool)
 if tip.shape!=(len(s),3) or gap.shape!=(len(s),2) or left.shape!=(len(s),3) or not all(np.isfinite(x).all() for x in [t,tip,gap,left]) or not np.allclose(np.diff(t),1/30,atol=1e-6):raise ValueError('finite dense 30fps measurements required')
 contact=good&clear&(gap.max(axis=1)<=T['pad_anchor_gap_max_span']);phase=phases(t,tip[:,[0,2,1]],contact);start=phase['ready_frame'];runs=phase['runs']
 r=dict(version=VERSION,authored_task_success='FAIL',general_linguistic_recognition='NOT_VALIDATED',source_persona_success='N/A',terms={'quiet_two_finger_chin_contact_ready':start is not None,GUARD_TERM:bool(clear.all())},metrics=dict(phase=phase,max_intersection_inradius_m=max(f['abla']['max_intersection_inradius_m'] for f in s),first_overlap_frame=next((i for i,c in enumerate(clear) if not c),None),frames_with_contact_pose=int(contact.sum())))
 if start is not None:
  quiet=np.linalg.norm(np.diff(tip,axis=0),axis=1)/np.diff(t)+T['velocity_uncertainty']<=T['ready_speed_max'];z=tip[start:,2];terms=r['terms']
  terms.update(exactly_one_upward_stroke=len(runs)==1 and runs[0]['sign']==1,manual_pose_throughout=float(good[start:].mean())>=T['pose_fraction_min'],left_hand_inactive=float(np.max(np.linalg.norm(left[start:]-left[start],axis=1)))<=T['left_inactive_max_widths'],no_downward_reversal=float(np.max(np.maximum.accumulate(z)-z))<=T['downward_reversal_max_widths'],final_pose_and_hold=bool(good[-T['final_hold_frames']:].all() and quiet[-T['final_hold_frames']:].all()))
  r['metrics'].update(ready_s=float(t[start]),pose_fraction=float(good[start:].mean()),left_max_displacement_widths=float(np.max(np.linalg.norm(left[start:]-left[start],axis=1))),max_downward_reversal_widths=float(np.max(np.maximum.accumulate(z)-z)),ready_pad_anchor_gaps_span=gap[start].tolist(),ready_open_finger_up_dots=s[start]['abla']['open_finger_up_dots'],ready_palm_normal_body=s[start]['hands']['right']['palm_normal_body'],run_signs=[x['sign'] for x in runs])
  if runs:
   a,b=runs[0]['first'],runs[0]['last'];rise=float(tip[b,2]-tip[a,2]);ranges=np.ptp(tip[a:b+1,:2],axis=0);duration=float(t[b]-t[a])
   terms.update(rise_extent=T['rise_widths'][0]<=rise<=T['rise_widths'][1],rise_upward_dominant=bool(rise>0 and float(np.max(ranges))<=T['horizontal_range_max_fraction_of_rise']*rise),rise_duration=T['rise_seconds'][0]<=duration<=T['rise_seconds'][1],rise_departs_from_ready_contact=float(np.max(np.linalg.norm(tip[start:a+1]-tip[start],axis=1)))<=T['ready_stationary_max_widths'],poststroke_hold=len(t)-1-b>=T['final_hold_frames'])
   r['metrics'].update(predeparture_drift_widths=float(np.max(np.linalg.norm(tip[start:a+1]-tip[start],axis=1))),onset_s=float(t[a]),end_s=float(t[b]),rise_widths=rise,horizontal_ranges_widths=ranges.tolist(),duration_s=duration)
  else:terms.update(rise_extent=False,rise_upward_dominant=False,rise_duration=False,rise_departs_from_ready_contact=False,poststroke_hold=False)
 r['terms']={k:bool(x) for k,x in r['terms'].items()}
 if all(r['terms'].values()):r['authored_task_success']='PASS*'
 return r

def evaluate(run,out):
 run,out=Path(run),Path(out);v=json.loads((run/'verification.json').read_text());trace=json.loads((run/'trace.json').read_text())
 if v['status']!='EXECUTED' or v.get('pose_updates_after_reset')!=0:raise ValueError('physical execution failure')
 if v['mode']=='astra':
  row=next(x for x in json.loads((ROOT/'motion_player/index.json').read_text())['samples'] if x['number']==v['clip'])
  if row['dataset']!='autsl' or row['action']!='sister':raise ValueError('wrong class or language')
 s=observe(trace,v);r=check(s);out.mkdir(parents=True,exist_ok=False);(out/'timeseries.json').write_text(json.dumps(s,allow_nan=False))
 import signing_hand_body_guard_v1,signing_phases_v5
 r.update(checker_sha256=sha(__file__),body_guard_sha256=sha(signing_hand_body_guard_v1.__file__),phase_module_sha256=sha(signing_phases_v5.__file__),trace_sha256=sha(run/'trace.json'),verification_sha256=sha(run/'verification.json'),timeseries_sha256=sha(out/'timeseries.json'));(out/'result.json').write_text(json.dumps(r,indent=2));return r
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=evaluate(a.run,a.out);print(r['authored_task_success'],json.dumps(r['terms']))
