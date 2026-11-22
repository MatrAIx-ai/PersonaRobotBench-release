"""Actual convex collider nonpenetration for signing hands and head/torso.

Also checks left/right hand collisions. No sign labels, source motion, force,
balance or full arm/self-collision certification. Torso/head approximation is
independently read from composed USD as convexHull; no bounding-box verdicts.
"""
import argparse,json,hashlib,os
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from scipy.optimize import linprog
from signing_measured_v2 import rotation
ROOT=Path(os.environ.get('PRB_RUNTIME_ROOT',Path(__file__).resolve().parents[1]))
HAND_MAP=ROOT/'outputs/claims/full_plan_20261022/book_v7/hand_collision_map.json'
BODY_MAP=ROOT/'outputs/claims/full_plan_20261022/body_surface_v8/mesh_map.json'
VERSION='SIGNING-HAND-HEAD-TORSO-AND-INTERHAND-NONPENETRATION-1.0'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def intersection_radius(normals_a,offsets_a,normals_b,offsets_b):
 normals=np.r_[normals_a,normals_b];offset=np.r_[offsets_a,offsets_b]
 fit=linprog([0.,0.,0.,-1.],A_ub=np.c_[normals,np.ones(len(normals))],b_ub=-offset,bounds=[(None,None)]*4,method='highs')
 if not fit.success or not np.isfinite(fit.x).all():raise ValueError('convex intersection solver did not certify a finite result')
 return float(fit.x[3])
class HandBodyGuard:
 def __init__(self,hand_map=None,body_map=None):
  hand_path=Path(hand_map or HAND_MAP);body_path=Path(body_map or BODY_MAP)
  self.meshes=[];hand=json.loads(hand_path.read_text());body=json.loads(body_path.read_text())
  for i,m in enumerate(hand['meshes']):
   kind='left_hand' if m['body'].startswith('left_') else 'right_hand' if m['body'].startswith('right_') else None
   if kind is None:raise ValueError('ambiguous hand rigid body')
   self.add(m['points_local_m'],m['body'],f'hand:{i}:{m["body"]}',kind)
  selected=[]
  for m in body['meshes']:
   if not m['collision_enabled']:continue
   part=Path(m['path']).name
   if part=='torso_link':kind='torso'
   elif part.startswith('head_link'):kind='head'
   else:continue
   self.add(m['points_in_rigid_parent_m'],m['rigid_parent'],m['path'],kind);selected.append(kind)
  if set(selected)!={'torso','head'}:raise ValueError('both actual enabled torso/head collision hulls are required')
  if {m['kind'] for m in self.meshes if m['kind'].endswith('_hand')}!={'left_hand','right_hand'}:raise ValueError('both hands required')
  self.source_hashes={str(hand_path.relative_to(ROOT)):sha(hand_path),str(body_path.relative_to(ROOT)):sha(body_path)}
 def add(self,points,body,label,kind):
  points=np.asarray(points,float)
  if points.ndim!=2 or points.shape[1]!=3 or len(points)<4 or not np.isfinite(points).all():raise ValueError('finite three-dimensional collider vertices required')
  hull=ConvexHull(points);self.meshes.append(dict(body=body,label=label,kind=kind,points=points[hull.vertices],planes=hull.equations))
 def measure(self,frame,v):
  names=[Path(x).name for x in v['link_paths']];positions=np.asarray(frame['link_positions_m'],float);quats=np.asarray(frame['link_quaternions_wxyz'],float)
  if len(names)!=len(set(names)) or positions.shape!=(len(names),3) or quats.shape!=(len(names),4) or not np.isfinite(positions).all() or not np.isfinite(quats).all() or np.any(abs(np.linalg.norm(quats,axis=1)-1)>1e-3):raise ValueError('invalid actual rigid poses')
  p=dict(zip(names,positions));R=dict(zip(names,map(rotation,quats)));world=[]
  for m in self.meshes:
   if m['body'] not in p:raise ValueError('required collision rigid body missing')
   points=m['points']@R[m['body']].T+p[m['body']];normals=m['planes'][:,:3]@R[m['body']].T;offset=m['planes'][:,3]-normals@p[m['body']]
   world.append(dict(body=m['body'],label=m['label'],kind=m['kind'],points=points,normals=normals,offset=offset,lo=points.min(0),hi=points.max(0)))
  uncertainty=float(8*np.finfo(np.float32).eps*max(1.,max(abs(m['points']).max() for m in world)))
  overlaps=[];maximum=0.;tested=0
  for i,a in enumerate(world):
   for b in world[i+1:]:
    hands=a['kind'].endswith('_hand') and b['kind'].endswith('_hand')
    eligible=(hands and a['kind']!=b['kind']) or (a['kind'].endswith('_hand') and b['kind'] in ['torso','head']) or (b['kind'].endswith('_hand') and a['kind'] in ['torso','head'])
    if not eligible:continue
    if np.any(a['hi']<b['lo']-uncertainty) or np.any(b['hi']<a['lo']-uncertainty):continue
    tested+=1;radius=intersection_radius(a['normals'],a['offset'],b['normals'],b['offset']);maximum=max(maximum,radius)
    if radius>uncertainty:overlaps.append(dict(first=a['label'],second=b['label'],first_body=a['body'],second_body=b['body'],intersection_inradius_m=radius))
  return dict(nonpenetration=not overlaps,max_intersection_inradius_m=maximum,numerical_uncertainty_m=uncertainty,tested_hull_pairs=tested,overlap_pairs=overlaps)
 def observe(self,trace,v):
  return [dict(t=float(f['t']),**self.measure(f,v)) for f in trace]
def audit(run,out):
 run,out=Path(run),Path(out);v=json.loads((run/'verification.json').read_text())
 if v['status']!='EXECUTED' or v.get('pose_updates_after_reset')!=0:raise ValueError('not an actual completed physical episode')
 trace=json.loads((run/'trace.json').read_text());t=np.asarray([f['t'] for f in trace]);
 if len(t)<2 or not np.isfinite(t).all() or not np.allclose(np.diff(t),1/30,atol=1e-6):raise ValueError('dense actual30fps trace required')
 guard=HandBodyGuard();series=guard.observe(trace,v);bad=[i for i,f in enumerate(series) if not f['nonpenetration']];worst=max(range(len(series)),key=lambda i:series[i]['max_intersection_inradius_m'])
 result=dict(version=VERSION,clip=v['clip'],status='PASS_MEASURED_NONPENETRATION' if not bad else 'FAIL_MEASURED_PENETRATION',passed=not bad,frames=len(series),failed_frames=bad,max_intersection_inradius_m=series[worst]['max_intersection_inradius_m'],worst_frame=worst,worst_frame_details=series[worst],detector_sha256=sha(__file__),source_hashes=guard.source_hashes,trace_sha256=sha(run/'trace.json'),verification_sha256=sha(run/'verification.json'),scope='Actual enabled convex collision hulls: either hand versus torso/head, and left versus right hand. Not bounding boxes, forces, balance, arm-arm, same-hand self-contact, source-persona or full natural physics certification.',geometry_applicability='Unchanged released local collider vertices; rigid mounting rotation/translation is supported by measured poses. Scaling or new geometry requires re-export and independent validation.',metric_definition='Intersection inradius is the largest ball inside two convex collider hulls, not a surface penetration depth. Threshold is analytic float32 transform-rounding uncertainty, not a tuned millimeter tolerance.')
 out.mkdir(parents=True,exist_ok=False);(out/'timeseries.json').write_text(json.dumps(series,allow_nan=False));result['timeseries_sha256']=sha(out/'timeseries.json');(out/'result.json').write_text(json.dumps(result,indent=2));return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=audit(a.run,a.out);print(json.dumps({k:r[k] for k in ['version','status','frames','max_intersection_inradius_m','worst_frame']}))
