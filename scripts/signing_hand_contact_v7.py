"""Actual-state bilateral convex collision geometry, no action or sign targets."""
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from scipy.optimize import linprog,minimize
from signing_measured_v2 import rotation,unit
class HandMeshes:
 def __init__(self,mapping):
  self.meshes=[]
  for m in mapping['meshes']:
   points=np.array(m['points_local_m'],float)
   if not np.isfinite(points).all():raise ValueError('nonfinite asset')
   hull=ConvexHull(points);self.meshes.append(dict(body=m['body'],points=points[hull.vertices],planes=hull.equations))
 def measure(self,frame,v):
  names=[Path(x).name for x in v['link_paths']];p=dict(zip(names,map(np.array,frame['link_positions_m'])));R=dict(zip(names,map(rotation,frame['link_quaternions_wxyz'])));sides={'left':[],'right':[]};centers={}
  for m in self.meshes:
   name=m['body'];side='left' if name.startswith('left_') else 'right';points=m['points']@R[name].T+p[name];normals=m['planes'][:,:3]@R[name].T;offset=m['planes'][:,3]-normals@p[name];sides[side].append(dict(body=name,points=points,normals=normals,offset=offset,lo=points.min(axis=0),hi=points.max(axis=0)))
   if name==side+'_hand_C_MC':centers[side]=points.mean(axis=0)
  if len(centers)!=2:raise ValueError('palm collision cores missing')
  uncertainty=8*np.finfo(np.float32).eps*max(1,max(abs(m['points']).max() for group in sides.values() for m in group));overlaps=[];max_radius=0.
  for a in sides['left']:
   for b in sides['right']:
    if np.any(a['hi']<b['lo']-uncertainty) or np.any(b['hi']<a['lo']-uncertainty):continue
    normals=np.r_[a['normals'],b['normals']];offset=np.r_[a['offset'],b['offset']]
    # Largest inscribed ball in intersection of actual convex collision hulls.
    fit=linprog([0,0,0,-1],A_ub=np.c_[normals,np.ones(len(normals))],b_ub=-offset,bounds=[(None,None)]*4,method='highs')
    if not fit.success:raise ValueError('collision feasibility solver failed')
    radius=float(fit.x[3]);max_radius=max(max_radius,radius)
    if radius>uncertainty:overlaps.append(dict(left=a['body'],right=b['body'],intersection_inradius_m=radius))
  def surface_gap(part):
   a=next(x for x in sides['left'] if x['body']=='left_'+part);b=next(x for x in sides['right'] if x['body']=='right_'+part)
   def fun(x):d=x[:3]-x[3:];return float(d@d)
   def jac(x):d=x[:3]-x[3:];return np.r_[2*d,-2*d]
   A=np.zeros((len(a['normals'])+len(b['normals']),6));A[:len(a['normals']),:3]=a['normals'];A[len(a['normals']):,3:]=b['normals'];offset=np.r_[a['offset'],b['offset']]
   fit=minimize(fun,np.r_[a['points'].mean(axis=0),b['points'].mean(axis=0)],jac=jac,constraints=[dict(type='ineq',fun=lambda x:-offset-A@x,jac=lambda x:-A)],method='SLSQP',options=dict(ftol=1e-13,maxiter=100))
   if not fit.success or np.max(A@fit.x+offset)>uncertainty:raise ValueError('surface distance solver failed')
   return float(np.sqrt(max(0,fit.fun)))
  gaps={part:surface_gap(part) for part in ['hand_C_MC','pinky_PP','pinky_elastomer']}
  delta=centers['right']-centers['left'];normal={}
  for side in sides:
   radial=unit(p[side+'_index_PP']-p[side+'_pinky_PP']);distal=unit(p[side+'_middle_PP']-p[side+'_hand_C_MC']);normal[side]=unit(np.cross(radial,distal))*(-1 if side=='left' else 1)
  facing={'left':float(normal['left']@unit(delta)),'right':float(normal['right']@unit(-delta))} if np.linalg.norm(delta)>uncertainty else {'left':-1.,'right':-1.}
  return dict(surface_gaps_m=gaps,palm_centers_world_m={k:x.tolist() for k,x in centers.items()},palm_facing_other_dot=facing,inter_hand_nonpenetration=not overlaps,max_intersection_inradius_m=max_radius,numerical_uncertainty_m=float(uncertainty),overlap_pairs=overlaps)
