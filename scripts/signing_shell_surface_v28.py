"""Exact released closed triangle-shell versus measured convex hand guard.

Preserves shell concavities; no guessed anatomical surface or convex-envelope
substitution. Requires a closed two-manifold mesh. No force/semantic claim.
"""
import numpy as np
from pathlib import Path
from scipy.optimize import linprog
from signing_measured_v2 import rotation
from signing_shell_guard_v26 import ShellGuard
class ShellSurface(ShellGuard):
 def __init__(self,hand_map,shell_mesh):
  super().__init__(hand_map,shell_mesh)
  if set(shell_mesh['face_counts'])!={3}:raise ValueError('triangle shell required')
  points=np.asarray(shell_mesh['points_in_rigid_parent_m'],float);faces=np.asarray(shell_mesh['face_indices'],int).reshape(-1,3)
  if faces.min()<0 or faces.max()>=len(points):raise ValueError('invalid faces')
  # Released vertices are exact here; do not weld unrelated nearby surfaces.
  edges=np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1);_,count=np.unique(edges,axis=0,return_counts=True)
  if not np.all(count==2):raise ValueError('closed two-manifold shell required')
  self.triangles=points[faces];self.lo=self.triangles.min(1);self.hi=self.triangles.max(1)
  self.e1=self.triangles[:,1]-self.triangles[:,0];self.e2=self.triangles[:,2]-self.triangles[:,0]
  if np.any(np.linalg.norm(np.cross(self.e1,self.e2),axis=1)<1e-14):raise ValueError('degenerate shell triangle')
 def inside(self,point):
  votes=[]
  for direction in [np.array([1.,.371,.529]),np.array([.239,1.,.613]),np.array([.433,.173,1.])]:
   direction/=np.linalg.norm(direction);h=np.cross(np.broadcast_to(direction,self.e2.shape),self.e2);det=np.einsum('ij,ij->i',self.e1,h);valid=abs(det)>1e-12;inv=np.zeros_like(det);inv[valid]=1/det[valid];s=point-self.triangles[:,0];u=inv*np.einsum('ij,ij->i',s,h);q=np.cross(s,self.e1);v=inv*(q@direction);distance=inv*np.einsum('ij,ij->i',self.e2,q);hit=valid&(u>=-1e-10)&(v>=-1e-10)&(u+v<=1+1e-10)&(distance>1e-9)
   # Two triangles sharing an edge produce one physical ray crossing.
   distances=np.sort(distance[hit]);crossings=0 if len(distances)==0 else 1+int(np.sum(np.diff(distances)>1e-8));votes.append(bool(crossings%2))
  if len(set(votes))!=1:raise ValueError('ambiguous shell containment rays')
  return votes[0]
 def measure(self,frame,v):
  names=[Path(x).name for x in v['link_paths']];p=np.asarray(frame['link_positions_m'],float);q=np.asarray(frame['link_quaternions_wxyz'],float)
  if len(names)!=len(set(names)) or p.shape!=(len(names),3) or q.shape!=(len(names),4) or not np.isfinite(p).all() or not np.isfinite(q).all():raise ValueError('invalid measured links')
  data={n:(a,b) for n,a,b in zip(names,p,q)}
  if self.parent not in data:raise ValueError('missing shell rigid parent')
  origin,quat=data[self.parent];R=rotation(quat);uncertainty=8*np.finfo(np.float32).eps*max(1,float(abs(p).max()));overlaps=[];maximum=0.
  for body,hull in self.hands:
   if body not in data:raise ValueError('missing hand link')
   world,nworld,oworld=self.world(hull,*data[body]);w=(world-origin)@R;n=nworld@R;o=oworld+nworld@origin
   if np.any(w.max(0)<self.lo.min(0)-uncertainty) or np.any(w.min(0)>self.hi.max(0)+uncertainty):continue
   candidates=np.flatnonzero(np.all(self.hi>=w.min(0)-uncertainty,axis=1)&np.all(self.lo<=w.max(0)+uncertainty,axis=1));depth=0.;cause=None
   for k in candidates:
    tri=self.triangles[k];signed=tri@n.T+o
    if np.any(signed.min(0)>uncertainty):continue
    # Barycentric triangle point maximally inside all hand planes.
    A=np.c_[n@tri.T,np.ones(len(n))];fit=linprog([0,0,0,-1],A_ub=A,b_ub=-o,A_eq=[[1,1,1,0]],b_eq=[1],bounds=[(0,None)]*3+[(None,None)],method='highs')
    if not fit.success or not np.isfinite(fit.x).all():raise ValueError('triangle intersection solver failed')
    depth=max(depth,float(fit.x[3]))
    if depth>uncertainty:cause='shell_triangle_inside_hand';break
   if cause is None and self.inside(w.mean(0)):cause='hand_center_inside_closed_shell'
   maximum=max(maximum,depth)
   if cause:overlaps.append(dict(hand=body,reason=cause,intersection_inradius_lower_bound_m=depth))
  return dict(nonpenetration=not overlaps,max_intersection_inradius_m=maximum,numerical_uncertainty_m=uncertainty,overlaps=overlaps,shell_mesh=self.path,scope='Actual closed released triangle surface and measured convex hands; concavities retained. Reported radius is a witness lower bound, not global maximal penetration. No human anatomy, force contact or semantic claim.')
