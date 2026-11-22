"""Candidate authored ASL COMPUTER (Lifeprint nationwide variant, timed GIF): right C-hand circles
on the back of the stationary palm-down left fist/wrist, thumb brushing the base at the bottom.

Selected primary: Lifeprint computer.htm text + first-linked gifs/c/computer.gif (11 timed frames).
Not native ASL recognition, the archived tape-reel or C-on-forehead variants, the flat-base
computerb1..5 depiction, or original-source/persona reconstruction. Physical gates required.
"""
import argparse,json,os
for _name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ.setdefault(_name,'1')
from pathlib import Path
import numpy as np
from scipy.optimize import linprog,minimize
from scipy.spatial import ConvexHull
from signing_go_v3 import observe as base_observe,sha
from signing_digit_geometry_v8 import measure as digit_geometry
from signing_measured_v2 import rotation,unit
ROOT=Path(os.environ.get('PRB_RUNTIME_ROOT',Path(__file__).resolve().parents[1]))
BASE=ROOT/'outputs/claims/full_plan_20261022'
LANDMARKS=ROOT/'outputs/claims/signing_semantics_v2_20261019/asset_calibration/landmarks.json'
HAND_MAP=BASE/'book_v7/hand_collision_map.json';ARM_MAP=BASE/'arm_surface_v17/mesh_map.json'
VERSION='ASL-COMPUTER-C-CIRCLE-ON-BASE-WRIST-CANDIDATE-38.0'
FINGERS=['index','middle','ring','pinky']
T=dict(c_curvature_deg=(40.,120.),c_mcp_bend_rad=(.15,1.),c_aperture_spans=(.5,1.6),c_thumb_palmar_min_spans=.5,
 c_palm_left_min=.3,c_thumb_below_fingertips_min_spans=.3,
 base_curvature_min_deg=60.,base_reach_max=.75,base_mcp_min_rad=.6,base_thumb_to_index_middle_max_spans=.45,base_palm_down_max=-.7,base_distal_lateral_max=-.6,
 contact_gap_max_base_spans=.15,ready_thumb_to_base_max_widths=1.,bottom_pass_tolerance_rad=.1*np.pi,quiet_speed_plus_noise=.04,velocity_noise=.005,active_speed_minus_noise=.08,ready_frames=6,
 radius_widths=(.06,.35),radial_residual_max_fraction=.35,revolutions=(1,3),winding_tolerance_rad=.1*np.pi,backtrack_max_rad=.25*np.pi,
 plane_normal_forward_min_abs=.7,plane_aspect_min=.4,bottom_window_rad=.25*np.pi,base_motion_max_widths=.05,pose_fraction_min=.95,
 lexical_seconds=(.4,12.),final_quiet_intervals=3)

def _hulls():
 """Released convexHull colliders; every released asset byte hash is re-verified (no silent geometry drift)."""
 out={}
 for path in [HAND_MAP,ARM_MAP]:
  mapping=json.loads(path.read_text())
  for asset,digest in mapping['asset_hashes'].items():
   if sha(ROOT/asset)!=digest:raise ValueError('released collider asset changed: '+asset)
  for m in mapping['meshes']:
   if m.get('collision_approximation')!='convexHull':raise ValueError('actual convexHull collider required')
   pts=np.asarray(m['points_local_m'],float);h=ConvexHull(pts);out[m['body']]=dict(points=pts[h.vertices],planes=h.equations)
 return out

def _world(h,p,R,body):
 Rb=R[body];pts=h['points']@Rb.T+p[body];normals=h['planes'][:,:3]@Rb.T;return dict(points=pts,normals=normals,offset=h['planes'][:,3]-normals@p[body],lo=pts.min(0),hi=pts.max(0))

def _inradius(a,b):
 normals=np.r_[a['normals'],b['normals']];offset=np.r_[a['offset'],b['offset']]
 fit=linprog([0.,0.,0.,-1.],A_ub=np.c_[normals,np.ones(len(normals))],b_ub=-offset,bounds=[(None,None)]*4,method='highs')
 if not fit.success or not np.isfinite(fit.x).all():raise ValueError('convex intersection solver failed')
 return float(fit.x[3])

def _separated(a,b,margin):
 """True if a face plane of either actual hull has every vertex of the other beyond margin."""
 if np.any((b['points']@a['normals'].T+a['offset']).min(0)>margin):return True
 return bool(np.any((a['points']@b['normals'].T+b['offset']).min(0)>margin))

def _gap_lower_bound(a,b):
 """Face-plane separation of either hull: a valid lower bound on the convex hull distance."""
 return max(0.,float((b['points']@a['normals'].T+a['offset']).min(0).max()),float((a['points']@b['normals'].T+b['offset']).min(0).max()))

def _gap(a,b,uncertainty):
 A=np.zeros((len(a['normals'])+len(b['normals']),6));A[:len(a['normals']),:3]=a['normals'];A[len(a['normals']):,3:]=b['normals'];off=np.r_[a['offset'],b['offset']]
 fun=lambda x:float((x[:3]-x[3:])@(x[:3]-x[3:]));jac=lambda x:np.r_[2*(x[:3]-x[3:]),-2*(x[:3]-x[3:])]
 fit=minimize(fun,np.r_[a['points'].mean(0),b['points'].mean(0)],jac=jac,constraints=[dict(type='ineq',fun=lambda x:-off-A@x,jac=lambda x:-A)],method='SLSQP',options=dict(ftol=1e-13,maxiter=200))
 if not fit.success or np.max(A@fit.x+off)>uncertainty:raise ValueError('surface-distance solver failed')
 return float(np.sqrt(max(0.,fit.fun))),fit.x[:3],fit.x[3:]

def _chain_distance(tip,chain):
 best=np.inf
 for a,b in zip(chain,chain[1:]):
  v=b-a;u=np.clip((tip-a)@v/(v@v),0,1);best=min(best,float(np.linalg.norm(tip-a-u*v)))
 return best

def observe(trace,v):
 series=base_observe(trace,v);names=[Path(x).name for x in v['link_paths']];hulls=_hulls()
 corners=np.array(next(x for x in json.loads(LANDMARKS.read_text())['mesh_landmarks'] if x['path'].endswith('/torso_link/torso_link'))['bbox_corners_in_torso']);lo,hi=corners.min(0),corners.max(0)
 arm=[k for k in hulls if 'wrist' in k or 'elbow' in k];right=[k for k in hulls if k.startswith('right_')];left=[k for k in hulls if k.startswith('left_')]
 for raw,f in zip(trace,series):
  p=dict(zip(names,map(np.array,raw['link_positions_m'])));q=dict(zip(names,raw['link_quaternions_wxyz']));R={n:rotation(q[n]) for n in set(hulls)|{'torso_link'}};width=f['shoulder_width_m']
  lateral=unit(p['left_shoulder_pitch_link']-p['right_shoulder_pitch_link']);head=np.array(f['head_center_m']);up=head-p['pelvis'];up=unit(up-lateral*(up@lateral));axes=np.stack([unit(np.cross(lateral,up)),lateral,up])
  body=lambda x:(axes@(x-p['pelvis'])/width).tolist();mcp=digit_geometry(raw,v)
  # Dominant right C-hand.
  h=f['hands']['right'];span=h['hand_span_m'];radial=unit(p['right_index_PP']-p['right_pinky_PP']);distal=unit(p['right_middle_PP']-p['right_hand_C_MC']);distal=unit(distal-radial*(radial@distal));normal=unit(np.cross(radial,distal))
  thumb=p['right_thumb_fingertip'];tips={d:p['right_'+d+'_fingertip'] for d in FINGERS}
  aperture=float(np.linalg.norm(thumb-tips['index'])/span);below=float(min((tips[d]-thumb)@up for d in FINGERS)/span)
  curved={d:bool(T['c_curvature_deg'][0]<=h['digits'][d]['curvature_deg']<=T['c_curvature_deg'][1] and T['c_mcp_bend_rad'][0]<=mcp['right'][d]['mcp_palmar_bend_rad']<=T['c_mcp_bend_rad'][1]) for d in FINGERS}
  thumb_palmar=float((thumb-p['right_index_PP'])@normal/span)
  c_shape=bool(all(curved.values()) and T['c_aperture_spans'][0]<=aperture<=T['c_aperture_spans'][1] and thumb_palmar>=T['c_thumb_palmar_min_spans'])
  c_orient=bool(h['palm_normal_body'][1]>=T['c_palm_left_min'] and below>=T['c_thumb_below_fingertips_min_spans'])
  h.update(computer_thumb_tip_body=body(thumb),computer_c_terms=dict(curved=curved,aperture_spans=aperture,thumb_palmar_spans=thumb_palmar,thumb_below_fingertips_spans=below),computer_c_shape=c_shape,computer_c_orientation=c_orient)
  # Base left fist, palm down, across the body in front of the torso.
  b=f['hands']['left'];bspan=b['hand_span_m'];bradial=unit(p['left_index_PP']-p['left_pinky_PP']);bdistal=unit(p['left_middle_PP']-p['left_hand_C_MC']);bdistal=unit(bdistal-bradial*(bradial@bdistal));bnormal=-unit(np.cross(bradial,bdistal))
  folded=all(b['digits'][d]['curvature_deg']>=T['base_curvature_min_deg'] and b['digits'][d]['reach_ratio']<=T['base_reach_max'] and mcp['left'][d]['mcp_palmar_bend_rad']>=T['base_mcp_min_rad'] for d in FINGERS)
  closed=min(_chain_distance(p['left_thumb_fingertip'],[p[f'left_{d}_{j}'] for j in ['PP','MP','DP','fingertip']]) for d in ['index','middle'])/bspan
  local=rotation(q['torso_link']).T@(p['left_hand_C_MC']-p['torso_link']);region=bool(hi[0]-.1*width<=local[0]<=hi[0]+1.5*width and abs(local[1])<=1.25*width and lo[2]<=local[2]<=hi[2])
  bdistal_body=axes@bdistal;base=bool(folded and closed<=T['base_thumb_to_index_middle_max_spans'] and b['palm_normal_body'][2]<=T['base_palm_down_max'] and bdistal_body[1]<=T['base_distal_lateral_max'] and region)
  b.update(computer_base_terms=dict(four_folded=bool(folded),thumb_to_index_middle_spans=float(closed),palm_down=bool(b['palm_normal_body'][2]<=T['base_palm_down_max']),distal_body=bdistal_body.tolist(),torso_front_region=region),computer_base_pose=base)
  # Actual collider geometry: thumb-to-dorsal base gap and dominant-versus-base forearm/wrist overlap.
  world={k:_world(hulls[k],p,R,k) for k in hulls};uncertainty=float(8*np.finfo(np.float32).eps*max(1.,max(abs(w['points']).max() for w in world.values())))
  best=None;limit=T['contact_gap_max_base_spans']*bspan
  for a_ in ['right_thumb_elastomer','right_thumb_DP']:
   for b_ in ['left_hand_C_MC','left_wrist_yaw_link']:
    bound=_gap_lower_bound(world[a_],world[b_])
    if bound>2*limit:row=(bound,a_,b_,None,None,False)
    else:
     g,pa,pb=_gap(world[a_],world[b_],uncertainty);row=(g,a_,b_,pa,pb,True)
    if best is None or row[0]<best[0]:best=row
  dorsal=float((best[3]-p['left_hand_C_MC'])@(-bnormal)) if best[5] else None
  tip_offset=thumb-p['left_hand_C_MC'];f['computer_ready_region']=bool(float(tip_offset@(-bnormal))>0 and float(np.linalg.norm(tip_offset))/width<=T['ready_thumb_to_base_max_widths'])
  f['computer_contact']=dict(gap_m=best[0],gap_exact=best[5],gap_base_spans=best[0]/bspan,thumb_part=best[1],base_part=best[2],thumb_point_dorsal_m=dorsal,dorsal_contact=bool(best[5] and best[0]<=limit and dorsal>0))
  worst=0.;pairs=[]
  for a_ in right:
   for b_ in left:
    if a_ not in arm and b_ not in arm:continue
    A=world[a_];Bw=world[b_]
    if np.any(A['hi']<Bw['lo']-uncertainty) or np.any(Bw['hi']<A['lo']-uncertainty) or _separated(A,Bw,uncertainty):continue
    r=_inradius(A,Bw);worst=max(worst,r)
    if r>uncertainty:pairs.append([a_,b_,r])
  f['computer_cross_arm']=dict(nonpenetration=not pairs,max_intersection_inradius_m=worst,overlap_pairs=pairs,uncertainty_m=uncertainty)
 return series

def circle(points):
 """Algebraic least-squares circle on body (left,up) coordinates of the whole post-ready path."""
 p=np.asarray(points,float);A=np.c_[2*p,np.ones(len(p))];coef,_,rank,_=np.linalg.lstsq(A,np.sum(p*p,axis=1),rcond=None)
 if rank<3:return None
 c=coef[:2];rad2=coef[2]+c@c
 if rad2<=0:return None
 return c,float(np.sqrt(rad2))

def check(s):
 if len(s)<15:raise ValueError('insufficient measured states')
 t=np.array([f['t'] for f in s]);thumb=np.array([f['hands']['right']['computer_thumb_tip_body'] for f in s]);rp=np.array([f['hands']['right']['palm_body'] for f in s]);lp=np.array([f['hands']['left']['palm_body'] for f in s]);gap=np.array([f['computer_contact']['gap_base_spans'] for f in s])
 if not all(np.isfinite(x).all() for x in [t,thumb,rp,lp,gap]) or not np.allclose(np.diff(t),1/30,atol=1e-6):raise ValueError('finite 30fps measurements required')
 c_shape=np.array([f['hands']['right']['computer_c_shape'] for f in s]);c_orient=np.array([f['hands']['right']['computer_c_orientation'] for f in s]);base=np.array([f['hands']['left']['computer_base_pose'] for f in s]);contact=np.array([f['computer_contact']['dorsal_contact'] for f in s]);near=np.array([f['computer_ready_region'] for f in s]);cross=np.array([f['computer_cross_arm']['nonpenetration'] for f in s])
 dt=np.diff(t);quiet=np.ones(len(t)-1,bool)
 for x in [rp,lp,thumb]:quiet&=np.linalg.norm(np.diff(x,axis=0),axis=1)/dt+T['velocity_noise']<=T['quiet_speed_plus_noise']
 ready_pose=c_shape&c_orient&base&near&cross
 first=next((i for i in range(len(t)-5) if ready_pose[i:i+6].all() and quiet[i:i+5].all()),None)
 r=dict(version=VERSION,authored_task_success='FAIL',general_linguistic_recognition='NOT_VALIDATED',source_persona_success='N/A',terms={'stationary_formed_hands_over_base_ready':first is not None},metrics={})
 terms=r['terms'];terms['dominant_forearm_wrist_clear_of_base_arm']=bool(cross.all())
 if first is None:
  r['terms']={k:bool(x) for k,x in terms.items()};return r
 ready=first+5;post=slice(ready,len(t));path=thumb[post];yz=path[:,1:]
 terms.update(c_handshape_and_orientation_held=bool((c_shape&c_orient)[post].mean()>=T['pose_fraction_min']),base_fist_palm_down_across_held=bool(base[post].mean()>=T['pose_fraction_min']),base_stationary=bool(np.max(np.linalg.norm(lp[post]-lp[ready],axis=1))<=T['base_motion_max_widths']),final_pose_and_hold=bool((c_shape&c_orient&base)[-3:].all() and quiet[-T['final_quiet_intervals']:].all()))
 speed=np.linalg.norm(np.diff(thumb,axis=0),axis=1)/dt;active=np.where(speed[ready:]-T['velocity_noise']>T['active_speed_minus_noise'])[0]+ready
 metrics=r['metrics'];metrics.update(ready_s=float(t[ready]),pose_fraction=float((c_shape&c_orient)[post].mean()),base_fraction=float(base[post].mean()),max_base_motion_widths=float(np.max(np.linalg.norm(lp[post]-lp[ready],axis=1))),max_cross_arm_inradius_m=float(max(f['computer_cross_arm']['max_intersection_inradius_m'] for f in s)))
 terms['nonvacuous_movement']=len(active)>=3
 if len(active)<3:
  r['terms']={k:bool(x) for k,x in terms.items()};return r
 centered=path-path.mean(0);_,sv,vt=np.linalg.svd(centered,full_matrices=False);plane_normal=vt[2];aspect=float(sv[1]/sv[0]) if sv[0]>0 else 0.
 duration=float(t[active[-1]+1]-t[active[0]])
 terms.update(frontal_plane_along_base_forearm=bool(abs(plane_normal[0])>=T['plane_normal_forward_min_abs'] and aspect>=T['plane_aspect_min']),bounded_lexical_time=T['lexical_seconds'][0]<=duration<=T['lexical_seconds'][1])
 metrics.update(plane_normal_body=plane_normal.tolist(),plane_aspect=aspect,lexical_seconds=duration,active_first_s=float(t[active[0]]),active_last_s=float(t[active[-1]+1]))
 fit=circle(yz) if len(yz)>=12 else None
 terms['fitted_circle']=fit is not None
 if fit is None:
  r['terms']={k:bool(x) for k,x in terms.items()};return r
 center,radius=fit;vec=yz-center;radii=np.linalg.norm(vec,axis=1);angles=np.unwrap(np.arctan2(vec[:,1],vec[:,0]));winding=float(angles[-1]-angles[0])
 progress=angles*np.sign(winding if winding!=0 else 1.);backtrack=float(np.max(np.maximum.accumulate(progress)-progress))
 revolutions=int(np.floor((abs(winding)+T['winding_tolerance_rad'])/(2*np.pi)))
 # Every traversed pass through the lowest part of the fitted circle must brush the dorsal base surface.
 lo_angle,hi_angle=float(angles.min())-T['bottom_pass_tolerance_rad'],float(angles.max())+T['bottom_pass_tolerance_rad'];passes=[]
 for k in range(int(np.ceil((lo_angle+np.pi/2)/(2*np.pi))),int(np.floor((hi_angle+np.pi/2)/(2*np.pi)))+1):
  beta=-np.pi/2+2*np.pi*k;window=np.abs(angles-beta)<=T['bottom_window_rad']
  passes.append(dict(angle_rad=float(beta),frames=int(window.sum()),min_gap_base_spans=float(gap[post][window].min()) if window.any() else None,dorsal_contact=bool(contact[post][window].any()) if window.any() else False))
 terms.update(circle_size=T['radius_widths'][0]<=radius<=T['radius_widths'][1],round_closed_path=bool(np.max(np.abs(radii-radius))/radius<=T['radial_residual_max_fraction']),
  source_direction_left_at_bottom=winding>0,complete_revolutions=T['revolutions'][0]<=revolutions<=T['revolutions'][1],no_circling_reversal=backtrack<=T['backtrack_max_rad'],
  brush_each_bottom_pass=bool(passes and len(passes)>=max(1,revolutions) and all(x['dorsal_contact'] for x in passes)))
 metrics.update(circle_center_left_up_widths=center.tolist(),radius_widths=radius,max_radial_residual_fraction=float(np.max(np.abs(radii-radius))/radius),winding_rad=winding,revolutions=revolutions,backtrack_rad=backtrack,bottom_passes=passes,ready_gap_base_spans=float(gap[ready]))
 r['terms']={k:bool(x) for k,x in terms.items()}
 if all(r['terms'].values()):r['authored_task_success']='PASS*'
 return r

def evaluate(run,out):
 run=Path(run);out=Path(out);v=json.loads((run/'verification.json').read_text());trace=json.loads((run/'trace.json').read_text())
 if v['status']!='EXECUTED' or v['pose_updates_after_reset']!=0:raise ValueError('physical execution failure')
 if v['mode']=='astra':
  row=next(x for x in json.loads((ROOT/'motion_player/index.json').read_text())['samples'] if x['number']==v['clip'])
  if row['dataset']!='wlasl' or row['action']!='computer':raise ValueError('wrong class/language')
 s=observe(trace,v);r=check(s)
 from signing_hand_body_guard_v1 import HandBodyGuard,__file__ as guard_module
 guard=HandBodyGuard();physical=guard.observe(trace,v)
 for f,g in zip(s,physical):f['actual_collider_guard']=dict(nonpenetration=g['nonpenetration'],max_intersection_inradius_m=g['max_intersection_inradius_m'],overlap_pairs=g['overlap_pairs'])
 r['terms']['hand_head_torso_and_interhand_nonpenetration']=all(g['nonpenetration'] for g in physical)
 r['authored_task_success']='PASS*' if all(r['terms'].values()) else 'FAIL'
 r.update(thresholds={k:(list(x) if isinstance(x,tuple) else x) for k,x in T.items()},body_guard_sha256=sha(guard_module),body_guard_source_hashes=guard.source_hashes,nonpenetration_max_intersection_inradius_m=max(g['max_intersection_inradius_m'] for g in physical),collider_maps={str(HAND_MAP.relative_to(ROOT)):sha(HAND_MAP),str(ARM_MAP.relative_to(ROOT)):sha(ARM_MAP)})
 out.mkdir(parents=True,exist_ok=False);(out/'timeseries.json').write_text(json.dumps(s,allow_nan=False));r.update(checker_sha256=sha(__file__),trace_sha256=sha(run/'trace.json'),verification_sha256=sha(run/'verification.json'),timeseries_sha256=sha(out/'timeseries.json'),landmarks_sha256=sha(LANDMARKS));(out/'result.json').write_text(json.dumps(r,indent=2));return r
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=evaluate(a.run,a.out);print(r['authored_task_success'],json.dumps(r['terms']))
