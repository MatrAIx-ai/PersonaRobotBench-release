"""Generic measured hand-to-released-shell convex envelope guard.

The shell convex envelope is conservative for concavities. No anatomy labels,
force contact, source trajectories, model targets, or lexical success.
"""
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from scipy.optimize import linprog,minimize
from signing_measured_v2 import rotation
class ShellGuard:
 def __init__(self,hand_map,shell_mesh):
  self.parent=shell_mesh['rigid_parent'];self.path=shell_mesh['path'];self.shell=self.hull(shell_mesh['points_in_rigid_parent_m']);self.hands=[]
  for m in hand_map['meshes']:self.hands.append((m['body'],self.hull(m['points_local_m'])))
 @staticmethod
 def hull(points):
  p=np.asarray(points,float)
  if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all():raise ValueError('invalid mesh')
  h=ConvexHull(p);return p[h.vertices],h.equations
 @staticmethod
 def world(hull,position,quaternion):
  p,e=hull;R=rotation(quaternion);w=p@R.T+position;n=e[:,:3]@R.T;return w,n,e[:,3]-n@position
 def measure(self,frame,v):
  names=[Path(x).name for x in v['link_paths']];p=np.asarray(frame['link_positions_m'],float);q=np.asarray(frame['link_quaternions_wxyz'],float)
  if len(names)!=len(set(names)) or p.shape!=(len(names),3) or q.shape!=(len(names),4) or not np.isfinite(p).all() or not np.isfinite(q).all():raise ValueError('invalid measured links')
  data={n:(a,b) for n,a,b in zip(names,p,q)}
  if self.parent not in data:raise ValueError('missing shell rigid parent')
  sw,sn,so=self.world(self.shell,*data[self.parent]);overlaps=[];maximum=0.;uncertainty=8*np.finfo(np.float32).eps*max(1,float(abs(p).max()),float(abs(sw).max()))
  for body,hull in self.hands:
   if body not in data:raise ValueError('missing hand rigid link')
   w,n,o=self.world(hull,*data[body])
   if np.any(w.max(0)<sw.min(0)-uncertainty) or np.any(sw.max(0)<w.min(0)-uncertainty):continue
   norms=np.r_[sn,n];offset=np.r_[so,o];fit=linprog([0,0,0,-1],A_ub=np.c_[norms,np.ones(len(norms))],b_ub=-offset,bounds=[(None,None)]*4,method='highs')
   if not fit.success or not np.isfinite(fit.x).all():raise ValueError('intersection solver failed')
   depth=float(fit.x[3]);maximum=max(maximum,depth)
   if depth>uncertainty:overlaps.append({'hand':body,'intersection_inradius_m':depth})
  return dict(nonpenetration=not overlaps,max_intersection_inradius_m=maximum,numerical_uncertainty_m=uncertainty,overlaps=overlaps,shell_mesh=self.path,scope='Conservative convex shell envelope, actual rigid transforms; no human anatomy or force contact claim')

 def point_gap(self,frame,v,body,point_world):
  names=[Path(x).name for x in v['link_paths']];point=np.asarray(point_world,float)
  if len(names)!=len(set(names)) or body not in names or point.shape!=(3,) or not np.isfinite(point).all():raise ValueError('invalid point/surface')
  i=names.index(body);hull=next(h for n,h in self.hands if n==body);w,n,o=self.world(hull,np.asarray(frame['link_positions_m'][i]),frame['link_quaternions_wxyz'][i])
  if not np.isfinite(w).all():raise ValueError('invalid measured surface')
  fit=minimize(lambda x:float((x-point)@(x-point)),w.mean(0),jac=lambda x:2*(x-point),constraints=[dict(type='ineq',fun=lambda x:-o-n@x,jac=lambda x:-n)],method='SLSQP',options=dict(ftol=1e-13,maxiter=100))
  if not fit.success or not np.isfinite(fit.x).all() or np.max(n@fit.x+o)>1e-6:raise ValueError('point distance solver failed')
  return float(np.linalg.norm(fit.x-point))
