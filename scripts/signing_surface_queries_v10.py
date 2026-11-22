"""Generic closest points between released hand collision hulls.

Actual rigid transforms only; exposes geometry for independently specified
contact tasks. No sign/class labels, body targets or acceptance thresholds.
"""
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from signing_measured_v2 import rotation
from signing_hand_contact_v7 import HandMeshes

class SurfaceQueries:
    def __init__(self,mapping):
        self.meshes=HandMeshes(mapping).meshes
    def pair(self,frame,verification,first,second):
        names=[Path(x).name for x in verification['link_paths']]
        positions=np.asarray(frame['link_positions_m'],float);quats=np.asarray(frame['link_quaternions_wxyz'],float)
        if len(set(names))!=len(names) or positions.shape!=(len(names),3) or quats.shape!=(len(names),4) or not np.isfinite(positions).all() or not np.isfinite(quats).all():raise ValueError('invalid measured state')
        p=dict(zip(names,positions));R=dict(zip(names,map(rotation,quats)));world=[]
        for name in [first,second]:
            matches=[m for m in self.meshes if m['body']==name]
            if len(matches)!=1 or name not in p:raise ValueError('unknown or ambiguous surface')
            m=matches[0];points=m['points']@R[name].T+p[name];normals=m['planes'][:,:3]@R[name].T;offset=m['planes'][:,3]-normals@p[name];world.append(dict(points=points,normals=normals,offset=offset))
        a,b=world;A=np.zeros((len(a['normals'])+len(b['normals']),6));A[:len(a['normals']),:3]=a['normals'];A[len(a['normals']):,3:]=b['normals'];offset=np.r_[a['offset'],b['offset']]
        def fun(x):d=x[:3]-x[3:];return float(d@d)
        def jac(x):d=x[:3]-x[3:];return np.r_[2*d,-2*d]
        fit=minimize(fun,np.r_[a['points'].mean(0),b['points'].mean(0)],jac=jac,constraints=[dict(type='ineq',fun=lambda x:-offset-A@x,jac=lambda x:-A)],method='SLSQP',options=dict(ftol=1e-13,maxiter=100))
        uncertainty=8*np.finfo(np.float32).eps*max(1,max(abs(m['points']).max() for m in world))
        if not fit.success or np.max(A@fit.x+offset)>uncertainty:raise ValueError('surface-distance solver failed')
        return dict(first=first,second=second,gap_m=float(np.sqrt(max(0,fit.fun))),first_point_world_m=fit.x[:3].tolist(),second_point_world_m=fit.x[3:].tolist(),first_core_center_world_m=a['points'].mean(0).tolist(),second_core_center_world_m=b['points'].mean(0).tolist(),numerical_uncertainty_m=float(uncertainty),meaning='Closest convex collision-surface points. Zero distance alone does not prove nonpenetration or force contact; use independent overlap test.')
