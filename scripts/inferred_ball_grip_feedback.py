"""Explicit physical-finger command adapter; never object/body commands.

Uses measured sphere center only, no task trajectory, target hoop, reward or
identity. All finger targets are inferred, force-limited by separate drives.
"""
import numpy as np
from scipy.optimize import least_squares
from pxr import UsdPhysics
from interaction_geometry import hand_collision_samples,forward_kinematics
from fit_repair50_bimanual_ball_cs01 import ConvexSurface

class SphereGripFeedback:
    def __init__(self,stage,initial,rate_limit=3.,maximum_delta=.25):
        self.palm,self.graph,samples=hand_collision_samples(stage,'right')
        self.names=[j[2] for j in self.graph if j[5]]
        assert set(self.names)==set(initial)
        self.initial=np.array([initial[n] for n in self.names],float)
        self.q=self.initial.copy();self.rate_limit=rate_limit
        joints={p.GetName():UsdPhysics.RevoluteJoint(p) for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)}
        self.lower=np.maximum(np.deg2rad([joints[n].GetLowerLimitAttr().Get() for n in self.names]),self.initial-maximum_delta)
        self.upper=np.minimum(np.deg2rad([joints[n].GetUpperLimitAttr().Get() for n in self.names]),self.initial+maximum_delta)
        self.shapes=[(path,ConvexSurface(points)) for path,points in samples]
        self.elapsed=0.;self.update_count=0;self.first_contact_gaps_m=None;self.last_predicted_gaps_m=None
    def advance(self,palm_world,measured_center_world,radius,step):
        self.elapsed+=step
        if self.elapsed<1/60-1e-10:return dict(zip(self.names,self.q.tolist()))
        elapsed=self.elapsed;self.elapsed=0.
        center=(np.asarray(measured_center_world)-palm_world[:3,3])@palm_world[:3,:3]
        def gaps(q):
            poses=forward_kinematics(np.eye(4),self.graph,dict(zip(self.names,q)),self.palm)
            return np.array([shape.query((center-poses[path][:3,3])@poses[path][:3,:3])[0]-radius for path,shape in self.shapes])
        current=gaps(self.q)
        if self.first_contact_gaps_m is None:self.first_contact_gaps_m=current.tolist()
        # Track existing nearby contact patches; do not chase a departed object.
        near=np.flatnonzero(current<.012)
        if not len(near) or np.linalg.norm(center)>.3:
            self.last_predicted_gaps_m=current.tolist()
            return dict(zip(self.names,self.q.tolist()))
        lo=np.maximum(self.lower,self.q-self.rate_limit*elapsed)
        hi=np.minimum(self.upper,self.q+self.rate_limit*elapsed)
        def residual(q):
            g=gaps(q)
            return np.r_[(g[near]+.0015)*100.,np.minimum(g+.002,0)*500.,(q-self.q)*.05,(q-self.initial)*.01]
        fit=least_squares(residual,np.clip(self.q,lo+1e-9,hi-1e-9),bounds=(lo,hi),max_nfev=12)
        self.q=fit.x.copy();self.update_count+=1;self.last_predicted_gaps_m=gaps(self.q).tolist()
        return dict(zip(self.names,self.q.tolist()))
