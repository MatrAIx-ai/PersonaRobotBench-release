"""Fit an authored static G1 hand/ball initialization against collider surfaces.

No source motion is read. Candidate geometry is not a physical grasp certificate.
Existing input scenes and robot drive gains/limits/colliders remain unchanged.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from scipy.optimize import least_squares


def surface(points):
    h=ConvexHull(points);return h.equations,np.asarray(points)[h.simplices]


def distance(point,geometry):
    # Same convex-solid triangle/finite-edge method as fit_sports_in_hand.py.
    planes,triangles=geometry
    if np.max(planes[:,:3]@point+planes[:,3])<=0:return 0.
    a,b,c=triangles[:,0],triangles[:,1],triangles[:,2];ab=b-a;ac=c-a
    normals=np.cross(ab,ac);normals/=np.linalg.norm(normals,axis=1)[:,None]
    signed=np.sum((point-a)*normals,axis=1);v=point-signed[:,None]*normals-a
    d00=np.sum(ab*ab,1);d01=np.sum(ab*ac,1);d11=np.sum(ac*ac,1);den=d00*d11-d01*d01
    u=(d11*np.sum(v*ab,1)-d01*np.sum(v*ac,1))/den
    w=(d00*np.sum(v*ac,1)-d01*np.sum(v*ab,1))/den
    inside=(u>=-1e-10)&(w>=-1e-10)&(u+w<=1+1e-10)
    result=float(np.abs(signed[inside]).min()) if inside.any() else float('inf')
    for start,end in ((a,b),(b,c),(c,a)):
        edge=end-start;t=np.clip(np.sum((point-start)*edge,1)/np.sum(edge*edge,1),0,1)
        result=min(result,float(np.linalg.norm(point-start-t[:,None]*edge,axis=1).min()))
    return result


def adapt(scene,output):
    from pxr import Usd,UsdGeom,UsdPhysics,Gf,Sdf
    try:
        from .interaction_geometry import joint_graph,forward_kinematics,author_pose
        from .audit_initial_prop_overlaps import solid_points
    except ImportError:
        from interaction_geometry import joint_graph,forward_kinematics,author_pose
        from audit_initial_prop_overlaps import solid_points
    scene=Path(scene).resolve(strict=True);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    report=json.loads((scene.parent/'build.json').read_text());assert sha(scene)==report['output_scene_sha256']
    assert report['schema']=='b07_mobile_g1_sports_scene.v1'
    stage=Usd.Stage.Open(Usd.Stage.Open(str(scene)).Flatten());root,graph=joint_graph(stage)
    original=dict(report['initial_robot_joint_targets_rad']);joints={p.GetName():p for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')) if p.IsA(UsdPhysics.RevoluteJoint)}
    cache=UsdGeom.XformCache();shapes=[]
    center=np.asarray(report['initial_ball_center_m'],float);radius=report['ball_radius_m']
    for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot'),Usd.TraverseInstanceProxies()):
        if not p.HasAPI(UsdPhysics.CollisionAPI):continue
        points=solid_points(p,cache)
        if np.linalg.norm(np.maximum(np.maximum(points.min(0)-center,center-points.max(0)),0))>radius+.16:continue
        body=p
        while not body.HasAPI(UsdPhysics.RigidBodyAPI):body=body.GetParent()
        m=np.asarray(cache.GetLocalToWorldTransform(body)).T;local=(points-m[:3,3])@m[:3,:3]
        shapes.append({'path':str(p.GetPath()),'body':str(body.GetPath()),'surface':surface(local),
                       'side':'left' if '/left_hand/' in str(p.GetPath()) else 'right' if '/right_hand/' in str(p.GetPath()) else None})
    suffixes=['index_0','index_1','middle_0','middle_1','thumb_0','thumb_1','thumb_2'];lower=[];upper=[]
    for suffix in suffixes:
        ranges=[]
        for side,sign in (('left',-1),('right',1)):
            sign=sign if not suffix.startswith('thumb') else -sign
            j=UsdPhysics.RevoluteJoint(joints[f'{side}_hand_{suffix}_joint'])
            bounds=np.deg2rad([j.GetLowerLimitAttr().Get(),j.GetUpperLimitAttr().Get()])/sign
            ranges.append(sorted(bounds))
        lower.append(max(x[0] for x in ranges)+.01);upper.append(min(x[1] for x in ranges)-.01)
    lower+= [-.08,-.08];upper+=[.08,.08];lower=np.asarray(lower);upper=np.asarray(upper)
    def state(x):
        q=original.copy()
        for side,sign in (('left',-1),('right',1)):
            for i,suffix in enumerate(suffixes):q[f'{side}_hand_{suffix}_joint']=(sign if not suffix.startswith('thumb') else -sign)*x[i]
        point=center+np.array([0.,x[7],x[8]])
        return q,point,forward_kinematics(root,graph,q)
    def measurements(x,normals=False):
        _,point,poses=state(x);rows=[]
        for s in shapes:
            m=poses[s['body']];local=(point-m[:3,3])@m[:3,:3];gap=distance(local,s['surface'])-radius
            row={'path':s['path'],'side':s['side'],'gap_m':gap}
            if normals:
                eps=1e-5;gradient=np.array([(distance(local+np.eye(3)[i]*eps,s['surface'])-distance(local-np.eye(3)[i]*eps,s['surface']))/(2*eps) for i in range(3)])
                row['normal_world']=m[:3,:3]@gradient
            rows.append(row)
        return rows
    def residual(x):
        rows=measurements(x,True);values=[max(-r['gap_m']-.0002,0.)*1000 for r in rows]
        for side in ('left','right'):
            fingers=[r for r in rows if r['side']==side and ('index_1' in r['path'] or 'middle_1' in r['path'])]
            closest=min(fingers,key=lambda r:abs(r['gap_m'])+.02*max(.3-r['normal_world'][2],0.))
            values.extend([(closest['gap_m']+.0002)*1000,max(.3-closest['normal_world'][2],0.)*20])
        values.extend(.01*np.asarray(x[:7]));values.extend(np.asarray(x[7:])*2)
        return np.asarray(values)
    trials=[];best=None
    for start in ([.3,.3,.3,.3,0.,-.3,.2,0.,0.],[.2,.5,.2,.5,0.,0.,0.,0.,.03],[.5,.5,.5,.5,0.,-.3,.3,.03,.02]):
        x=np.clip(start,lower+1e-5,upper-1e-5);fit=least_squares(residual,x,bounds=(lower,upper),max_nfev=80,diff_step=1e-4,ftol=1e-7,xtol=1e-7,gtol=1e-7)
        rows=measurements(fit.x,True);penetration=max(0.,-min(r['gap_m'] for r in rows));contacts={side:[r for r in rows if r['side']==side and abs(r['gap_m'])<.001 and r['normal_world'][2]>.2] for side in ('left','right')}
        trial={'cost':float(fit.cost),'parameters':fit.x.tolist(),'maximum_initial_reference_penetration_m':penetration,'supporting_contacts_per_side':{s:len(r) for s,r in contacts.items()}}
        trials.append(trial)
        if penetration<=.001 and all(contacts.values()):best=(fit.x,rows);break
    if best is None:raise RuntimeError('No bounded static two-hand sphere support candidate: '+json.dumps(trials))
    q,point,poses=state(best[0]);rows=best[1]
    for name,value in q.items():
        if name not in joints:continue
        p=joints[name];UsdPhysics.DriveAPI.Get(p,'angular').CreateTargetPositionAttr(float(np.rad2deg(value)))
        p.CreateAttribute('state:angular:physics:position',Sdf.ValueTypeNames.Float).Set(float(np.rad2deg(value)))
    author_pose(stage,poses);ball=stage.GetPrimAtPath('/World/Objects/basketball')
    UsdGeom.Xformable(ball).MakeMatrixXform().Set(Gf.Matrix4d(1).SetTranslate(Gf.Vec3d(*map(float,point))))
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False);target=out/'initial.usdc';stage.Export(str(target));assert sha(scene)==report['output_scene_sha256']
    (out/'object_success.json').write_bytes((scene.parent/'object_success.json').read_bytes())
    report.update(status='STATIC_GRASP_CANDIDATE_NOT_PHYSICALLY_ACCEPTED',parent_scene=str(scene),parent_scene_sha256=sha(scene),output_scene_sha256=sha(target),
        initial_robot_joint_targets_rad=q,initial_ball_center_m=point.tolist(),grasp_geometry_trials=trials,
        grasp_geometry_contacts=[{**r,'normal_world':r['normal_world'].tolist()} for r in rows if r['gap_m']<.003],
        source_motion_modified=False,initial_pose_origin='Benchmark-authored static hand/ball collider fit; no source trajectory read or edited')
    (out/'build.json').write_text(json.dumps(report,indent=2)+'\n');return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scene',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=adapt(a.scene,a.output);print(json.dumps({'status':r['status'],'trials':r['grasp_geometry_trials'],'center':r['initial_ball_center_m']}))
