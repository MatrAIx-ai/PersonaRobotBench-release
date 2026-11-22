"""Joint two-hand/object initial geometry search, never task success or source edits."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from pxr import Usd,UsdGeom,UsdPhysics
from interaction_geometry import hand_collision_samples,forward_kinematics
from fit_sports_initial_contact import source_for
from audit_initial_prop_overlaps import solid_points
from fit_racket_scene_objects import matrix_pose,hull,depth
from ball_grasp_wrench import static_load_test

class ConvexSurface:
    """Exact convex-solid distance with cached triangle geometry and gradient."""
    def __init__(self,points):
        ch=ConvexHull(points);self.planes=ch.equations
        tri=np.asarray(points)[ch.simplices];self.a,self.b,self.c=tri[:,0],tri[:,1],tri[:,2]
        self.ab=self.b-self.a;self.ac=self.c-self.a
        normal=np.cross(self.ab,self.ac);self.normal=normal/np.linalg.norm(normal,axis=1)[:,None]
        self.d00=np.sum(self.ab*self.ab,axis=1);self.d01=np.sum(self.ab*self.ac,axis=1);self.d11=np.sum(self.ac*self.ac,axis=1)
        self.den=self.d00*self.d11-self.d01**2
        self.edges=[(s,e-s,np.sum((e-s)**2,axis=1)) for s,e in [(self.a,self.b),(self.b,self.c),(self.c,self.a)]]
    def query(self,point):
        planes=self.planes[:,:3]@point+self.planes[:,3]
        if planes.max()<=0:return 0.,self.planes[planes.argmax(),:3]
        signed=np.sum((point-self.a)*self.normal,axis=1)
        projection=point-signed[:,None]*self.normal;v=projection-self.a
        d20=np.sum(v*self.ab,axis=1);d21=np.sum(v*self.ac,axis=1)
        u=(self.d11*d20-self.d01*d21)/self.den;w=(self.d00*d21-self.d01*d20)/self.den
        inside=(u>=-1e-10)&(w>=-1e-10)&(u+w<=1+1e-10)
        candidates=[projection[inside]]
        for start,edge,squared in self.edges:
            t=np.clip(np.sum((point-start)*edge,axis=1)/squared,0,1)
            candidates.append(start+t[:,None]*edge)
        candidates=np.concatenate(candidates);delta=point-candidates;dist=np.linalg.norm(delta,axis=1);i=dist.argmin()
        return float(dist[i]),delta[i]/max(float(dist[i]),1e-12)

    def query_signed(self,point):
        # Distance-to-solid is flat at zero inside a hull. That API is correct
        # for outside clearance, but gives an optimizer no escape gradient
        # when an initial ball-center seed lies inside a robot collider.
        planes=self.planes[:,:3]@point+self.planes[:,3]
        if planes.max()<=0:
            i=planes.argmax();return float(planes[i]),self.planes[i,:3]
        return self.query(point)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--number',type=int,required=True)
    parser.add_argument('--input',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--center-span-m',type=float,default=.12)
    parser.add_argument('--geometric-center-seeds',action='store_true')
    parser.add_argument('--authored-ball-radius-m',type=float,help='Separate authored object-size variant; never an observed source size')
    args=parser.parse_args();assert args.number in [605,606]
    assert .05<=args.center_span_m<=.3
    root=Path(__file__).resolve().parents[1];source,motion,sha=source_for(args.number)
    row=next(r for r in json.loads((root/'motion_player/task_models/index.json').read_text())['samples'] if r['number']==args.number)
    asset=Usd.Stage.Open(str(root/row['scene']/'initial.usda'))
    stage=Usd.Stage.Open(Usd.Stage.Open(str(args.input/'initial.usdc')).Flatten());cache=UsdGeom.XformCache()
    args.output.mkdir(parents=True,exist_ok=False);(args.output/'fitter_snapshot.py').write_bytes(Path(__file__).read_bytes())
    ball=stage.GetPrimAtPath('/World/Objects/basketball');sphere=next(p for p in Usd.PrimRange(ball) if p.IsA(UsdGeom.Sphere))
    radius=float(UsdGeom.Sphere(sphere).GetRadiusAttr().Get());assert abs(radius-.105)<1e-8
    original_radius=radius
    if args.authored_ball_radius_m is not None:
        assert .085<=args.authored_ball_radius_m<=.13
        radius=args.authored_ball_radius_m;UsdGeom.Sphere(sphere).GetRadiusAttr().Set(radius)
    center=np.asarray(cache.GetLocalToWorldTransform(sphere)).T[:3,3]
    joints={p.GetName():UsdPhysics.RevoluteJoint(p) for p in asset.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)}
    original={str(p.GetPath()):np.asarray(cache.GetLocalToWorldTransform(p)).T for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')) if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    hands={};names=[];lo=[];hi=[];moving=set()
    for side in ['left','right']:
        palm,graph,samples=hand_collision_samples(asset,side);joint_names=[j[2] for j in graph if j[5]]
        hands[side]=dict(palm=palm,matrix=original[palm],graph=graph,names=joint_names,
            shapes=[(path,ConvexSurface(points)) for path,points in samples])
        names+=joint_names
        lo+=np.deg2rad([joints[n].GetLowerLimitAttr().Get() for n in joint_names]).tolist()
        hi+=np.deg2rad([joints[n].GetUpperLimitAttr().Get() for n in joint_names]).tolist()
        moving.update(path for path,_ in samples)
    fixed=[]
    for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')):
        if not(prim.HasAPI(UsdPhysics.CollisionAPI) and prim.IsA(UsdGeom.Boundable)):continue
        owner=prim
        while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):owner=owner.GetParent()
        if str(owner.GetPath()) in moving:continue
        points=solid_points(prim,cache)
        gap=np.linalg.norm(np.maximum(np.maximum(points.min(0)-center,center-points.max(0)),0))
        if gap<radius+.25:fixed.append((str(prim.GetPath()),ConvexSurface(points)))
    lo=np.r_[lo,center-args.center_span_m];hi=np.r_[hi,center+args.center_span_m]
    terminal=('thumb_2_link','index_1_link','middle_1_link')
    def evaluate(x):
        finger=dict(zip(names,x[:-3]));c=x[-3:];gaps=[];tips=[];normals={};poses={};records=[]
        for side,hand in hands.items():
            pm=hand['matrix'];local=(c-pm[:3,3])@pm[:3,:3]
            fk=forward_kinematics(np.eye(4),hand['graph'],finger,hand['palm']);poses.update({path:pm@m for path,m in fk.items() if path!=hand['palm']})
            normals[side]=[]
            for path,shape in hand['shapes']:
                m=fk[path];d,n=shape.query_signed((local-m[:3,3])@m[:3,:3]);gap=d-radius;gaps.append(gap)
                if path.endswith(terminal):
                    world_normal=pm[:3,:3]@m[:3,:3]@n;tips.append(gap);normals[side].append(world_normal)
                    records.append(dict(side=side,path=path,gap_m=float(gap),normal_world=world_normal.tolist()))
        for path,shape in fixed:gaps.append(shape.query_signed(c)[0]-radius)
        means=[np.mean(normals[s],axis=0) for s in ['left','right']]
        means=[v/max(np.linalg.norm(v),1e-12) for v in means]
        return poses,np.asarray(gaps),np.asarray(tips),float(np.dot(*means)),records
    def residual(x):
        poses,gaps,tips,opposed,records=evaluate(x)
        return np.r_[np.minimum(gaps-.00015,0)*2000,(tips-.0003)*50.,max(0,opposed+.6)*5.,x[:-3]*.001]
    fits=[]
    centers=[center.copy() for _ in range(3)];fractions=[0.,.3,.65]
    if args.geometric_center_seeds:
        midpoint=np.mean([h['matrix'][:3,3] for h in hands.values()],axis=0)
        forward=np.mean([h['matrix'][:3,0] for h in hands.values()],axis=0)
        forward=forward/max(np.linalg.norm(forward),1e-12)
        centers=[center,midpoint+.1*forward,midpoint+.1*forward+[0,0,.08],midpoint+.1*forward-[0,0,.04]]
        fractions=[0.,.3,.65,.5]
    for i,(fraction,seed_center) in enumerate(zip(fractions,centers)):
        x=np.r_[(lo[:-3]+hi[:-3])/2*fraction,seed_center]
        fit=least_squares(residual,np.clip(x,lo+1e-7,hi-1e-7),bounds=(lo,hi),max_nfev=180)
        fits.append(fit);print('BIMANUAL_FIT',args.number,i,float(np.linalg.norm(fit.fun)),flush=True)
        (args.output/'progress.json').write_text(json.dumps(dict(completed_seeds=i+1,last_residual=float(np.linalg.norm(fit.fun)),physical_success='NOT_VALIDATED'),indent=2))
    best=min(fits,key=lambda f:np.linalg.norm(f.fun));poses,gaps,tips,opposed,contacts=evaluate(best.x)
    finger=dict(zip(names,map(float,best.x[:-3])));newcenter=best.x[-3:]
    for path,m in poses.items():matrix_pose(stage.GetPrimAtPath(path),m);UsdGeom.Xformable(stage.GetPrimAtPath(path)).SetResetXformStack(True)
    m=np.asarray(cache.GetLocalToWorldTransform(ball)).T;m[:3,3]+=newcenter-center;matrix_pose(ball,m)
    cache=UsdGeom.XformCache();actual_gaps=[];hand_hulls=[]
    for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')):
        if not(p.HasAPI(UsdPhysics.CollisionAPI) and p.IsA(UsdGeom.Boundable)):continue
        points=solid_points(p,cache);actual_gaps.append(dict(path=str(p.GetPath()),gap_m=ConvexSurface(points).query(newcenter)[0]-radius))
        if '/left_hand/' in str(p.GetPath()) or '/right_hand/' in str(p.GetPath()):hand_hulls.append((str(p.GetPath()),points))
    hits=[]
    for i,(path,points) in enumerate(hand_hulls):
        for other,vertices in hand_hulls[i+1:]:
            left_finger=next((s for s in ['thumb','index','middle'] if s in path),None)
            right_finger=next((s for s in ['thumb','index','middle'] if s in other),None)
            if left_finger is None or right_finger is None:continue
            if path.split('/')[3]==other.split('/')[3] and left_finger==right_finger:continue
            if (np.minimum(points.max(0),vertices.max(0))-np.maximum(points.min(0),vertices.min(0))<=0).any():continue
            interior=depth(hull(points),hull(vertices))
            if interior>.0003:hits.append(dict(a=path,b=other,interior_radius_m=interior))
    contacts_near=[c for c in contacts if abs(c['gap_m'])<.001]
    per_hand={s:sum(c['side']==s for c in contacts_near) for s in ['left','right']}
    wrench=static_load_test([c['normal_world'] for c in contacts_near],radius,float(UsdPhysics.MassAPI(ball).GetMassAttr().Get())) if len(contacts_near)>=2 else None
    report=dict(number=args.number,status='CLEARANCE_CANDIDATE' if not hits and min(v['gap_m'] for v in actual_gaps)>=-1e-7 else 'REJECTED_INITIAL_OVERLAP',
        source_arrays_or_timestamps_modified=False,source_motion_sha256=sha,source_body_modified=False,
        sphere_center_m=newcenter.tolist(),sphere_radius_m=radius,contact_terminals=contacts,
        authored_object_size_variant=dict(original_radius_m=original_radius,requested_radius_m=args.authored_ball_radius_m,
            source_size_observed=False,source_model_unchanged=True),
        contacts_within_1mm_by_hand=per_hand,between_hand_mean_normal_dot=opposed,
        initial_finger_cross_collisions=hits,minimum_ball_robot_gap_m=min(v['gap_m'] for v in actual_gaps),
        static_point_contact_load_test=wrench,physical_success='NOT_VALIDATED',
        search_scope=dict(seeds=len(centers),center_span_per_axis_m=args.center_span_m,geometric_center_seeds=args.geometric_center_seeds,
            optimizer_geometry='Signed convex surface distance gives interior seeds an escape gradient; exact final overlap gate unchanged',
            outcome='Failure is not an infeasibility proof; no task outcomes used'))
    assert hashlib.sha256(motion.read_bytes()).hexdigest()==sha
    (args.output/'fit_report.json').write_text(json.dumps(report,indent=2))
    adapter=dict(schema='inferred-dex3-constant-v1',number=args.number,observed=False,source_motion_sha256=sha,
        original_timestamp_sha256=hashlib.sha256(source['target_times_seconds'].tobytes()).hexdigest(),
        finger_positions_rad=finger,provenance='Independent geometry-inferred bimanual Dex3 layer; no body or time edits')
    (args.output/'finger_adapter.json').write_text(json.dumps(adapter,indent=2))
    stage.GetRootLayer().Export(str(args.output/'private_adapted_initial.usdc'))
    print(json.dumps(report),flush=True)

if __name__=='__main__':main()
