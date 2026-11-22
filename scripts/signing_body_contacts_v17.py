"""Measured generic convex-body surface gap AND nonpenetration.

For wrist/forearm and hand contacts using independently exported released
collision hulls. No sign label, target trajectory, anatomical guess or force
contact inference. Existing frozen hand checkers are untouched.
"""
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from signing_surface_queries_v10 import SurfaceQueries
from signing_measured_v2 import rotation

class BodyContacts(SurfaceQueries):
 def pair(self,frame,verification,first,second):
  if first==second:raise ValueError('distinct rigid bodies required')
  result=super().pair(frame,verification,first,second)
  names=[Path(x).name for x in verification['link_paths']];p=dict(zip(names,map(np.asarray,frame['link_positions_m'])));R=dict(zip(names,map(rotation,frame['link_quaternions_wxyz'])));normals=[];offsets=[]
  for name in [first,second]:
   mesh=next(x for x in self.meshes if x['body']==name);n=mesh['planes'][:,:3]@R[name].T;normals.extend(n);offsets.extend(mesh['planes'][:,3]-n@p[name])
  # Maximal inscribed-ball radius of the intersection; negative for disjoint
  # hulls. Positive beyond float32 transform-rounding uncertainty is overlap.
  fit=linprog([0,0,0,-1],A_ub=np.c_[np.asarray(normals),np.ones(len(normals))],b_ub=-np.asarray(offsets),bounds=[(None,None)]*4,method='highs')
  if not fit.success or not np.isfinite(fit.x).all():raise ValueError('body intersection solver failed')
  radius=float(fit.x[3]);result.update(intersection_inradius_m=max(0.,radius),nonpenetration=radius<=result['numerical_uncertainty_m'],scope='Geometric closest hull surfaces and overlap from measured transforms only. No force/contact sensor or human anatomy claim.')
  return result
