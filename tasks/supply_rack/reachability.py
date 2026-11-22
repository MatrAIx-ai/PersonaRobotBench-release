"""USD-derived kinematics and optimistic reach audit; no collision-free guarantee."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares

ROOT=Path(__file__).resolve().parent

def quat(q):
    return Rotation.from_quat([*q[1:],q[0]]).as_matrix()

def transform(p,q):
    t=np.eye(4);t[:3,:3]=quat(q);t[:3,3]=p
    return t

class Model:
    def __init__(self,data):
        self.data=data;self.by_child={j['child']:j for j in data['joints']}
        self.base=transform(data['base_position'],data['base_orientation_wxyz'])
        self.frames={j['child']:(transform(j['p0'],j['q0']),np.linalg.inv(transform(j['p1'],j['q1']))) for j in data['joints']}
    def chain(self,body):
        c=[]
        while body in self.by_child:
            j=self.by_child[body];c.insert(0,j);body=j['parent']
        return c
    def fk(self,body,values):
        t=self.base.copy()
        for j in self.chain(body):
            a,b=self.frames[j['child']];r=np.eye(4)
            if j['axis']:
                axis=np.eye(3)['XYZ'.index(j['axis'])]
                r[:3,:3]=Rotation.from_rotvec(axis*values.get(j['name'],0.)).as_matrix()
            t=t@a@r@b
        return t
    def solve(self,side,target,starts=12,offset=(.11,0,0)):
        body=f'{side}_hand_palm_link';js=[j for j in self.chain(body) if j['axis']]
        names=[j['name'] for j in js];lo=np.array([j['limits'][0] for j in js]);hi=np.array([j['limits'][1] for j in js])
        def residual(q):
            t=self.fk(body,dict(zip(names,q)))
            return t[:3,:3]@offset+t[:3,3]-target
        rng=np.random.default_rng(17);best=None
        for i in range(starts):
            q=np.clip(np.zeros(len(names)) if i==0 else rng.uniform(lo,hi),lo+1e-8,hi-1e-8)
            fit=least_squares(residual,q,bounds=(lo,hi),max_nfev=160,ftol=1e-9,gtol=1e-9,xtol=1e-9)
            error=float(np.linalg.norm(fit.fun))
            if best is None or error<best['error_m']:
                best={'side':side,'error_m':error,'joint_targets_rad':dict(zip(names,fit.x.tolist())),'achieved_position':(np.array(target)+fit.fun).tolist(),'target':list(target)}
            if error<.0005:break
        return best

def export_model():
    from pxr import Usd,UsdPhysics,UsdGeom,Gf
    s=Usd.Stage.Open(str(ROOT/'scenes/supply_rack_g1.usda'))
    data={'joints':[],'collision_radii':{}}
    def qlist(q):return [float(q.GetReal()),*map(float,q.GetImaginary())]
    for p in Usd.PrimRange(s.GetPrimAtPath('/World/Robot')):
        if not p.IsA(UsdPhysics.Joint):continue
        j=UsdPhysics.Joint(p);p0=list(j.GetLocalPos0Attr().Get());p1=list(j.GetLocalPos1Attr().Get());q0=qlist(j.GetLocalRot0Attr().Get());q1=qlist(j.GetLocalRot1Attr().Get())
        a=j.GetBody0Rel().GetTargets();b=j.GetBody1Rel().GetTargets()
        if not a:
            data.update(base_position=p0,base_orientation_wxyz=q0);continue
        axis=p.GetAttribute('physics:axis').Get()
        data['joints'].append({'name':p.GetName(),'parent':a[0].name,'child':b[0].name,'p0':p0,'p1':p1,'q0':q0,'q1':q1,'axis':axis,'limits':np.deg2rad([p.GetAttribute('physics:lowerLimit').Get(),p.GetAttribute('physics:upperLimit').Get()]).tolist() if axis else None})
    cache=UsdGeom.XformCache()
    for p in Usd.PrimRange(s.GetPrimAtPath('/World/Robot')):
        if not p.HasAPI(UsdPhysics.CollisionAPI) or p.GetAttribute('physics:collisionEnabled').Get() is False:continue
        body=p
        while body and not body.HasAPI(UsdPhysics.RigidBodyAPI):body=body.GetParent()
        if not body:continue
        if p.IsA(UsdGeom.Mesh):points=UsdGeom.Mesh(p).GetPointsAttr().Get()
        elif p.IsA(UsdGeom.Cube):
            from itertools import product
            half=UsdGeom.Cube(p).GetSizeAttr().Get()/2;points=list(product((-half,half),repeat=3))
        elif p.IsA(UsdGeom.Sphere):
            from itertools import product
            half=UsdGeom.Sphere(p).GetRadiusAttr().Get();points=list(product((-half,half),repeat=3))
        elif p.IsA(UsdGeom.Cylinder) or p.IsA(UsdGeom.Capsule):
            from itertools import product
            shape=UsdGeom.Cylinder(p) if p.IsA(UsdGeom.Cylinder) else UsdGeom.Capsule(p)
            radius=shape.GetRadiusAttr().Get();h=[radius]*3
            h['XYZ'.index(shape.GetAxisAttr().Get())]=shape.GetHeightAttr().Get()/2+(radius if p.IsA(UsdGeom.Capsule) else 0)
            points=list(product(*[(-v,v) for v in h]))
        else:raise ValueError(f'Unhandled collider {p.GetPath()}')
        mat=cache.GetLocalToWorldTransform(p)*cache.GetLocalToWorldTransform(body).GetInverse()
        matrix=np.array(mat);vertices=np.array(points,dtype=float)
        radius=float(np.linalg.norm(vertices@matrix[:3,:3]+matrix[3,:3],axis=1).max())
        name=body.GetName();data['collision_radii'][name]=max(data['collision_radii'].get(name,0),float(radius))
    (ROOT/'config/robot_kinematics.json').write_text(json.dumps(data,indent=2))
    return data

def main():
    data=export_model();model=Model(data);cfg=json.loads((ROOT/'config/task.json').read_text())
    # Triangle inequality upper bound: allow every joint unlimited orientation.
    bounds={}
    for body,radius in data['collision_radii'].items():
        bounds[body]=float(radius+sum(np.linalg.norm(j['p0'])+np.linalg.norm(j['p1']) for j in model.chain(body)))
    hand_bound=max(v for n,v in bounds.items() if '_hand_' in n)
    report={'method':'Position-only multi-start IK with joint limits; ignores obstacles. Sphere bound permits unlimited rotations and is conservative. No reach result establishes grasp feasibility.','hand_reach_upper_bound_m':hand_bound,'body_reach_upper_bounds_m':bounds,'objects':{}}
    for name,c in cfg['objects'].items():
        center=np.array(c['initial_position']);half=np.array(c['size'])/2;base=np.array(data['base_position'])
        nearest=np.maximum(np.abs(center-base)-half,0);dist=float(np.linalg.norm(nearest))
        record={'base_to_nearest_box_point_m':dist,'outside_conservative_hand_sphere':dist>hand_bound,'ik':{}}
        for side in ['left','right']:
            record['ik'][side]=model.solve(side,center)
        report['objects'][name]=record
        print(name,'sphere gap',dist-hand_bound,'IK errors',[r['error_m'] for r in record['ik'].values()],flush=True)
    (ROOT/'validation/reachability.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':main()
