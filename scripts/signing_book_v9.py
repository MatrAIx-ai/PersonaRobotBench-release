"""ASL BOOK 9.0: unchanged BOOK8 double-opening manual criterion plus measured physical safety.

Every BOOK8 manual term, threshold, segmentation rule and observation is imported unchanged from the
frozen scripts/signing_book_v8.py (no copy, no edit). Two physical terms are added for the WHOLE
episode (preparation, sign and hold):
 * hand_head_torso_and_interhand_nonpenetration: common calibrated signing_hand_body_guard_v1 guard
   (either hand versus enabled head/torso convexHull colliders, and left versus right hand).
 * no_wrist_forearm_hull_overlap: class-specific. The eight released G1 wrist/forearm convexHull
   colliders (elbow, wrist roll/pitch/yaw links; arm_surface_v17 export, every released asset byte
   hash re-verified) must not intersect (a) any collider of the opposite arm or hand, or (b) the
   enabled torso/head convexHull colliders. Intersection = largest inscribed ball of the two actual
   convex hulls (linear program) above the analytic float32 transform-rounding uncertainty.
Self-collision is disabled in the declared simulation; that is not permission to intersect.
Only measured rigid states and time are used: no phase text, actions or source trajectories.
"""
import argparse,json,os
for _name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ.setdefault(_name,'1')
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull
import signing_book_v8 as book8
from signing_go_v3 import sha
from signing_measured_v2 import rotation
ROOT=Path(os.environ.get('PRB_RUNTIME_ROOT',Path(__file__).resolve().parents[1]))
BASE=ROOT/'outputs/claims/full_plan_20261022'
LANDMARKS=book8.LANDMARKS
HAND_MAP=BASE/'book_v7/hand_collision_map.json';ARM_MAP=BASE/'arm_surface_v17/mesh_map.json';BODY_MAP=BASE/'body_surface_v8/mesh_map.json'
VERSION='ASL-BOOK-DOUBLE-OPEN-ARM-CLEAR-9.0'
ARM_LINKS=['elbow_link','wrist_roll_link','wrist_pitch_link','wrist_yaw_link']

def _hulls():
 """Released convexHull colliders; every released asset byte hash is re-verified (no silent geometry drift)."""
 out={}
 for path in [HAND_MAP,ARM_MAP]:
  mapping=json.loads(path.read_text())
  for asset,digest in mapping['asset_hashes'].items():
   if sha(ROOT/asset)!=digest:raise ValueError('released collider asset changed: '+asset)
  for m in mapping['meshes']:
   if m.get('collision_approximation')!='convexHull':raise ValueError('actual convexHull collider required')
   if m['body'] in out:raise ValueError('duplicate collider body '+m['body'])
   pts=np.asarray(m['points_local_m'],float);h=ConvexHull(pts);out[m['body']]=dict(body=m['body'],points=pts[h.vertices],planes=h.equations)
 body=json.loads(BODY_MAP.read_text());kinds=[]
 for m in body['meshes']:
  if not m['collision_enabled']:continue
  part=Path(m['path']).name;kind='torso' if part=='torso_link' else ('head' if part.startswith('head_link') else None)
  if kind is None:continue
  pts=np.asarray(m['points_in_rigid_parent_m'],float);h=ConvexHull(pts);out[kind]=dict(body=m['rigid_parent'],points=pts[h.vertices],planes=h.equations);kinds.append(kind)
 if sorted(kinds)!=['head','torso']:raise ValueError('exactly one enabled torso and head collider required')
 arm=[s+'_'+x for s in ['left','right'] for x in ARM_LINKS]
 if any(k not in out for k in arm):raise ValueError('released wrist/forearm colliders missing')
 return out

def _world(h,p,R):
 Rb=R[h['body']];pts=h['points']@Rb.T+p[h['body']];normals=h['planes'][:,:3]@Rb.T;return dict(points=pts,normals=normals,offset=h['planes'][:,3]-normals@p[h['body']],lo=pts.min(0),hi=pts.max(0))

def _separated(a,b,margin):
 if np.any((b['points']@a['normals'].T+a['offset']).min(0)>margin):return True
 return bool(np.any((a['points']@b['normals'].T+b['offset']).min(0)>margin))

def _inradius(a,b):
 normals=np.r_[a['normals'],b['normals']];offset=np.r_[a['offset'],b['offset']]
 fit=linprog([0.,0.,0.,-1.],A_ub=np.c_[normals,np.ones(len(normals))],b_ub=-offset,bounds=[(None,None)]*4,method='highs')
 if not fit.success or not np.isfinite(fit.x).all():raise ValueError('convex intersection solver failed')
 return float(fit.x[3])

def pairs(hulls):
 """Every pair containing a released wrist/forearm hull and either an opposite-side collider or torso/head."""
 arm=[k for k in hulls if any(k==s+'_'+x for s in ['left','right'] for x in ARM_LINKS)];out=[]
 for a in arm:
  side=a.split('_')[0];other='right_' if side=='left' else 'left_'
  out+=[(a,b) for b in hulls if b.startswith(other) and not (b in arm and b<a)]
  out+=[(a,b) for b in ['torso','head']]
 return sorted(set(out))

def arm_clearance(trace,v):
 hulls=_hulls();todo=pairs(hulls);names=[Path(x).name for x in v['link_paths']];rows=[]
 for raw in trace:
  p=dict(zip(names,map(np.array,raw['link_positions_m'])));R={n:rotation(q) for n,q in zip(names,raw['link_quaternions_wxyz'])}
  world={k:_world(h,p,R) for k,h in hulls.items()};uncertainty=float(8*np.finfo(np.float32).eps*max(1.,max(abs(w['points']).max() for w in world.values())))
  worst=0.;overlaps=[];tested=0
  for a,b in todo:
   A,Bw=world[a],world[b]
   if np.any(A['hi']<Bw['lo']-uncertainty) or np.any(Bw['hi']<A['lo']-uncertainty) or _separated(A,Bw,uncertainty):continue
   tested+=1;r=_inradius(A,Bw);worst=max(worst,r)
   if r>uncertainty:overlaps.append(dict(first=a,second=b,intersection_inradius_m=r))
  rows.append(dict(t=float(raw['t']),nonpenetration=not overlaps,max_intersection_inradius_m=worst,overlap_pairs=overlaps,tested_hull_pairs=tested,candidate_pairs=len(todo),numerical_uncertainty_m=uncertainty))
 return rows

def observe(trace,v):
 series=book8.observe(trace,v)
 for f,row in zip(series,arm_clearance(trace,v)):f['wrist_forearm_clearance']=row
 return series

def check(series):
 r=book8.check(series);r['book8_version_unchanged']=r['version'];r['version']=VERSION
 rows=[f['wrist_forearm_clearance'] for f in series]
 r['terms']['no_wrist_forearm_hull_overlap']=all(x['nonpenetration'] for x in rows)
 r['metrics']['max_wrist_forearm_intersection_inradius_m']=max(x['max_intersection_inradius_m'] for x in rows)
 r['metrics']['wrist_forearm_overlap_frames']=[i for i,x in enumerate(rows) if not x['nonpenetration']]
 r['terms']={k:bool(x) for k,x in r['terms'].items()}
 r['authored_task_success']='PASS*' if all(r['terms'].values()) else 'FAIL'
 return r

def evaluate(run,out):
 run=Path(run);out=Path(out);v=json.loads((run/'verification.json').read_text());trace=json.loads((run/'trace.json').read_text())
 if v.get('mode')=='astra':
  row=next(x for x in json.loads((ROOT/'motion_player/index.json').read_text())['samples'] if x['number']==v['clip'])
  if row['dataset']!='wlasl' or row['action']!='book':raise ValueError('wrong language or label')
 if v['status']!='EXECUTED' or v['pose_updates_after_reset']!=0:raise ValueError('physical failure')
 series=observe(trace,v);r=check(series)
 from signing_hand_body_guard_v1 import HandBodyGuard,__file__ as guard_module
 guard=HandBodyGuard();physical=guard.observe(trace,v)
 for f,g in zip(series,physical):f['actual_collider_guard']=dict(nonpenetration=g['nonpenetration'],max_intersection_inradius_m=g['max_intersection_inradius_m'],overlap_pairs=g['overlap_pairs'])
 r['terms']['hand_head_torso_and_interhand_nonpenetration']=all(g['nonpenetration'] for g in physical)
 r['authored_task_success']='PASS*' if all(r['terms'].values()) else 'FAIL'
 r.update(body_guard_sha256=sha(guard_module),body_guard_source_hashes=guard.source_hashes,nonpenetration_max_intersection_inradius_m=max(g['max_intersection_inradius_m'] for g in physical),
  book8_checker_sha256=sha(book8.__file__),collider_maps={str(p.relative_to(ROOT)):sha(p) for p in [HAND_MAP,ARM_MAP,BODY_MAP]})
 out.mkdir(parents=True,exist_ok=False);(out/'timeseries.json').write_text(json.dumps(series,allow_nan=False))
 r.update(checker_sha256=sha(__file__),trace_sha256=sha(run/'trace.json'),verification_sha256=sha(run/'verification.json'),timeseries_sha256=sha(out/'timeseries.json'),landmarks_sha256=sha(LANDMARKS));(out/'result.json').write_text(json.dumps(r,indent=2));return r

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=evaluate(a.run,a.out);print(r['authored_task_success'],json.dumps(r['terms']))
