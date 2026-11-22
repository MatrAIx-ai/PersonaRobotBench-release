"""Opt-in, unobserved Dex3 contact following. Never commands the object/body.

Only the seven right finger angles are returned. The caller bounds angle rates
at every physics substep and records the executed inference separately.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull


class CylinderGripFeedback:
    def __init__(self, stage, initial, velocity_limit=4., update_hz=60.):
        from pxr import UsdPhysics
        from interaction_geometry import hand_collision_samples
        self.palm,self.graph,samples=hand_collision_samples(stage,'right')
        self.names=[j[2] for j in self.graph if j[5]]
        assert set(self.names)==set(initial), 'Feedback accepts right Dex3 fingers only'
        joints={p.GetName():UsdPhysics.RevoluteJoint(p) for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)}
        self.low=np.deg2rad([joints[n].GetLowerLimitAttr().Get() for n in self.names])+1e-8
        self.high=np.deg2rad([joints[n].GetUpperLimitAttr().Get() for n in self.names])-1e-8
        self.state=np.clip([initial[n] for n in self.names],self.low,self.high);self.nominal=self.state.copy()
        self.goal=self.state.copy();self.rate=velocity_limit;self.period=1/update_hz;self.elapsed=self.period
        self.samples=[(path,pts[np.linspace(0,len(pts)-1,min(400,len(pts)),dtype=int)],
                       np.unique(np.round(ConvexHull(pts).equations,8),axis=0)) for path,pts in samples]
        self.update_count=0

    def advance(self, palm_world, object_world, shape, step):
        from interaction_geometry import forward_kinematics
        assert shape['kind']=='cylinder' and shape['name']=='Grip'
        self.elapsed+=step
        if self.elapsed>=self.period:
            self.elapsed=0.;self.update_count+=1
            shape_from_palm=np.asarray(shape['shape_from_body'])@np.linalg.inv(object_world)@palm_world
            palm_from_shape=np.linalg.inv(shape_from_palm)
            axis='XYZ'.index(shape['axis']);other=[i for i in range(3) if i!=axis]
            radius=shape['radius_m'];half=shape['half_height_m'];theta=np.arange(24)*2*np.pi/24
            surface=np.zeros((120,3));surface[:,axis]=np.repeat(np.linspace(-half,half,5),24)
            surface[:,other[0]]=np.tile(radius*np.cos(theta),5);surface[:,other[1]]=np.tile(radius*np.sin(theta),5)
            palm_surface=surface@palm_from_shape[:3,:3].T+palm_from_shape[:3,3]
            previous=self.state.copy()
            def residual(x):
                poses=forward_kinematics(np.eye(4),self.graph,dict(zip(self.names,x)),self.palm)
                values=[]
                for path,points,planes in self.samples:
                    m=poses[path];palm_points=points@m[:3,:3].T+m[:3,3]
                    v=palm_points@shape_from_palm[:3,:3].T+shape_from_palm[:3,3]
                    radial=np.linalg.norm(v[:,other],axis=1)-radius;axial=abs(v[:,axis])-half
                    sdf=np.hypot(np.maximum(radial,0),np.maximum(axial,0))+np.minimum(np.maximum(radial,axial),0)
                    local=(palm_surface-m[:3,3])@m[:3,:3]
                    reverse=np.max(local@planes[:,:3].T+planes[:,3],axis=1)
                    d=min(float(sdf.min()),float(reverse.min()))
                    self.last_contact_gaps[path]=d
                    # Positive tangency target, no intended deep penetration.
                    values.append(min(0,d+.0001)*3000)
                    if path.endswith(('index_1_link','middle_1_link','thumb_2_link')):
                        values.append((d-.00035)*300)
                return np.r_[values,.2*(x-previous),.5*(x-self.nominal)]
            low=np.maximum(self.low,previous-self.rate*self.period)
            high=np.minimum(self.high,previous+self.rate*self.period)
            start=np.clip(previous,low+1e-10,high-1e-10)
            self.last_contact_gaps={};residual(start)
            if self.update_count==1:self.first_contact_gaps_m=dict(self.last_contact_gaps)
            self.goal=least_squares(residual,start,bounds=(low,high),max_nfev=3).x
        # Do not teleport fingers at the slower feedback update frequency.
        self.state+=np.clip(self.goal-self.state,-self.rate*step,self.rate*step)
        return dict(zip(self.names,map(float,self.state)))
